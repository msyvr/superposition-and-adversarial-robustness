"""No-GPU contract tests for the local scheduling candidate (stdlib only)."""
import argparse
import ast
import contextlib
import copy
import io
import math
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE / 'scripts' / 'set_a' / 'week3_c6' / 'set_a_measure.py'
TREE = ast.parse(SOURCE.read_text(encoding='utf-8'))
FUNCTIONS = {n.name: n for n in TREE.body if isinstance(n, ast.FunctionDef)}
CONSTANTS = {'EPSILONS': (0, 1, 3, 5), 'STAGES': ('layer4', 'layer3', 'layer2', 'layer1')}


def isolated(*names, extra=None):
    namespace = {**CONSTANTS, 'math': math, 'sys': sys, 'Hub': object, 'Path': Path,
                 'argparse': argparse, '__doc__': '', **(extra or {})}
    module = ast.Module(body=[copy.deepcopy(FUNCTIONS[n]) for n in names], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), 'exec'), namespace)  # noqa: S102 - execute only functions from the pinned local candidate
    return namespace


class FakeHub:
    def __init__(self, records=None, files=()):
        self.records = records or {}
        self.files = set(self.records) | set(files)
        self.reads = []

    def read_json(self, path):
        self.reads.append(path)
        return self.records[path]


class SchedulingContract(unittest.TestCase):
    def setUp(self):
        self.ns = isolated('result_dir', 'measurement_epsilons', 'reference_for_selection')

    def parse(self, *args):
        # Run the actual CLI construction/validation, stopping before credentials or any I/O.
        main = copy.deepcopy(FUNCTIONS['main'])
        stop = next(i for i, n in enumerate(main.body)
                    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'token' for t in n.targets))
        main.body = main.body[:stop] + [ast.Return(value=ast.Name(id='a', ctx=ast.Load()))]
        ns = {**CONSTANTS, 'argparse': argparse, 'Path': Path, '__doc__': ''}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[])), '<cli>', 'exec'), ns)  # noqa: S102 - isolate the pinned CLI before all I/O
        with patch.object(sys, 'argv', ['set_a_measure.py', *args]):
            return ns['main']()

    def test_default_still_visits_all_registered_models_and_preserves_fit_defaults(self):
        a = self.parse()
        self.assertEqual(self.ns['measurement_epsilons'](a.epsilons), (0, 1, 3, 5))
        self.assertEqual((a.arch, a.stage, a.topk_rows), ('resnet50', 'layer4', None))

    def test_one_model_cli_and_canonical_zero_first_order(self):
        a = self.parse('--epsilons', '3', '--stage', 'layer2', '--topk-rows', '490000')
        self.assertEqual(self.ns['measurement_epsilons'](a.epsilons), (3,))
        a = self.parse('--epsilons', '5', '0', '1', '5')
        self.assertEqual(self.ns['measurement_epsilons'](a.epsilons), (0, 1, 5))

    def test_unknown_or_empty_selector_is_rejected(self):
        for args in [('--epsilons', '2'), ('--epsilons',)]:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                self.parse(*args)
            self.assertEqual(err.exception.code, 2)

    def test_report_cannot_silently_become_a_one_model_report(self):
        self.assertTrue(self.parse('--report').report)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            self.parse('--report', '--epsilons', '1')
        self.assertEqual(err.exception.code, 2)

    def test_nonzero_job_uses_only_same_architecture_and_stage_reference(self):
        path = 'set_a_c6/resnet18/eps_0/layer2/stats.json'
        hub = FakeHub({path: {'clean': {'mean_norm': 12.75}},
                       'set_a_c6/resnet50/eps_0/layer2/stats.json': {'clean': {'mean_norm': 99}}})
        norm = self.ns['reference_for_selection']('resnet18', 'layer2', (3,), hub)
        self.assertEqual(norm, 12.75)
        self.assertEqual(hub.reads, [path])

    def test_zero_selected_needs_no_prior_saved_reference(self):
        hub = FakeHub()
        self.assertIsNone(self.ns['reference_for_selection']('resnet50', 'layer1', (0, 5), hub))
        self.assertEqual(hub.reads, [])

    def test_invalid_saved_norm_is_rejected(self):
        path = 'set_a_c6/resnet50/eps_0/layer1/stats.json'
        for norm in (0, -1, float('nan'), float('inf'), True, '12'):
            with self.subTest(norm=norm), self.assertRaisesRegex(SystemExit, 'invalid epsilon = 0 reference'):
                self.ns['reference_for_selection']('resnet50', 'layer1', (1,), FakeHub({path: {'clean': {'mean_norm': norm}}}))
        with self.assertRaisesRegex(SystemExit, 'invalid epsilon = 0 reference'):
            self.ns['reference_for_selection']('resnet50', 'layer1', (1,), FakeHub({path: {}}))

    def test_missing_reference_fails_before_even_importing_torch_or_loading_data(self):
        ns = isolated('result_dir', 'measurement_epsilons', 'reference_for_selection', 'measure')
        a = types.SimpleNamespace(arch='resnet50', stage='layer1', epsilons=[5])
        original_import = __import__
        def guarded_import(name, *args, **kwargs):
            if name == 'torch' or name.startswith('iuha'):
                raise AssertionError('GPU/data code must not be reached without a reference')
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=guarded_import), self.assertRaisesRegex(SystemExit, 'epsilon = 0 reference missing'):
            ns['measure'](a, FakeHub(), 'unused', (1001, 1002))

    def test_valid_single_model_job_reaches_only_its_requested_model(self):
        # Stub GPU interfaces and stop at the model loader: no GPU, images or models are loaded.
        reached = []
        class StopBeforeModel(Exception):
            pass
        def load_model(token, arch, eps, work):
            reached.append((arch, eps))
            raise StopBeforeModel
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: 'stub'),
            backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()), cudnn=types.SimpleNamespace()),
            device=lambda _: 'stub', __version__='stub')
        measures = types.ModuleType('iuha.measures')
        measures.count = types.SimpleNamespace(VERSION='stub')
        base = types.SimpleNamespace(load_subset_images=lambda *args: ([], [], []), load_model=load_model)
        ns = isolated('result_dir', 'measurement_epsilons', 'reference_for_selection', 'topk_file', 'files_for', 'measure',
                      extra={'base': base, 'load_topk': lambda: types.SimpleNamespace(VERSION='stub'),
                             'COUNT_CONDITIONS': ('raw', 'rescale', 'standardize'),
                             'TOPK_CONDITIONS': ('standardize', 'rescale'), 'time': __import__('time')})
        a = types.SimpleNamespace(arch='resnet18', stage='layer3', epsilons=[3], work=HERE, topk_rows=490000)
        path = 'set_a_c6/resnet18/eps_0/layer3/stats.json'
        hub = FakeHub({path: {'clean': {'mean_norm': 10}}})
        with patch.dict(sys.modules, {'torch': fake_torch, 'iuha.measures': measures}), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(StopBeforeModel):
            ns['measure'](a, hub, 'unused', (1001, 1002))
        self.assertEqual(reached, [('resnet18', 3)])
        self.assertEqual(hub.reads, [path])


if __name__ == '__main__':
    unittest.main(verbosity=2)
