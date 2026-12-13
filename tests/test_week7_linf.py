"""Week 7 Z3: the l-inf late-decline check and the sign calls reject malformed inputs instead of passing them."""
import importlib.util
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "set_a" / "week7_linf" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ld = _load("linf_late_decline")
sc = _load("sign_calls")


def curve(final, decline):
    """50 epochs whose epoch 41 to 50 relative decline is `decline`."""
    start = final / (1 - decline)
    return [2.0] * 40 + [start - (start - final) * j / 9 for j in range(10)]


def record(err, decline):
    return {"error": {"16": err},
            "fits": [{"k": 16, "seed": s, "fit": {"epochs_run": 50, "epoch_losses": curve(err, decline + 1e-4 * (s - 1001))}}
                     for s in (1001, 1002)]}


def hub(declines):
    files = {}
    for e, (err, dec) in zip(ld.EPSILONS, declines):
        d = f"set_a_c6/resnet18_linf/eps_{e}/layer4"
        files[f"{d}/stats.json"] = {"clean": {"mean_norm": 35.0 - e}}
        for c in ld.CONDITIONS:
            files[f"{d}/topk_{c}.json"] = record(err, dec)
    return files


FALLING = [(0.258, 0.008), (0.251, 0.008), (0.229, 0.009), (0.207, 0.010)]


class LateDecline(unittest.TestCase):
    def test_largest_eps_less_converged_on_a_falling_series_needs_no_refit(self):
        r = ld.run(hub(FALLING).__getitem__)
        self.assertFalse(r["refit_needed"])
        for c in r["checks"]:
            self.assertEqual(c["longer_training_moves_slope"], "down")
            self.assertFalse(c["direction_could_cross_zero"])
        self.assertIn("diagnostic judgment", r["verdict"])
        self.assertNotIn("could move the interval across zero", r["verdict"])
        self.assertEqual(r["verdict"].count("away from zero"), 2)

    def test_epsilon_zero_less_converged_on_a_falling_series_is_flagged(self):
        files = hub([(0.258, 0.012), (0.251, 0.008), (0.229, 0.006), (0.207, 0.004)])
        r = ld.run(files.__getitem__)
        self.assertTrue(r["refit_needed"])
        self.assertTrue(all(c["longer_training_moves_slope"] == "up" for c in r["checks"]))
        self.assertEqual(r["verdict"].count("could move the interval across zero"), 2)

    def test_nonfinite_loss_is_rejected(self):
        files = hub(FALLING)
        files["set_a_c6/resnet18_linf/eps_4/layer4/topk_rescale.json"]["fits"][0]["fit"]["epoch_losses"][45] = math.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            ld.run(files.__getitem__)

    def test_nonpositive_epoch_41_loss_is_rejected(self):
        files = hub(FALLING)
        files["set_a_c6/resnet18_linf/eps_0/layer4/topk_standardize.json"]["fits"][1]["fit"]["epoch_losses"][40] = 0.0
        with self.assertRaisesRegex(ValueError, "not positive"):
            ld.run(files.__getitem__)

    def test_short_curve_is_rejected(self):
        files = hub(FALLING)
        files["set_a_c6/resnet18_linf/eps_8/layer4/topk_standardize.json"]["fits"][0]["fit"]["epoch_losses"] = [1.0] * 30
        with self.assertRaisesRegex(ValueError, "epochs recorded"):
            ld.run(files.__getitem__)

    def test_rising_late_loss_is_reported(self):
        files = hub(FALLING)
        files["set_a_c6/resnet18_linf/eps_0/layer4/topk_standardize.json"] = record(0.258, -0.002)
        r = ld.run(files.__getitem__)
        std = next(c for c in r["checks"] if c["condition"] == "standardize")
        self.assertEqual(std["nonpositive_declines"], ["0/1001", "0/1002"])
        self.assertIn("did not fall", r["verdict"])


class SignCalls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        iv = {"estimate": -0.02, "low": -0.03, "high": -0.01}
        for _, rel, eps in sc.SERIES.values():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            outcomes = {m: {"p": p, "g": g, "r_p": dict(iv), "r_g": dict(iv)} for m, (p, g) in sc.MEASURES.items()}
            path.write_text(json.dumps({"epsilons": eps, "outcomes": outcomes}, indent=1), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _set(self, key, measure, which, iv):
        path = self.root / sc.SERIES[key][1]
        data = json.loads(path.read_text(encoding="utf-8"))
        data["outcomes"][measure][which] = iv
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_well_formed_inputs_pass(self):
        series, problems = sc.load(self.root)
        self.assertEqual(problems, [])
        self.assertTrue(all(c["call"] == "matching" for c in sc.calls(series)))

    def test_nonfinite_interval_is_rejected(self):
        self._set("resnet18_linf", "topk", "r_g", {"estimate": -0.02, "low": float("nan"), "high": -0.01})
        _, problems = sc.load(self.root)
        self.assertTrue(any("nonfinite" in p for p in problems))

    def test_reversed_interval_is_rejected(self):
        self._set("resnet50_l2", "count", "r_p", {"estimate": 0.04, "low": 0.1, "high": -0.01})
        _, problems = sc.load(self.root)
        self.assertTrue(any("malformed" in p for p in problems))

    def test_boolean_is_not_a_number(self):
        self._set("resnet18_l2", "count", "r_p", {"estimate": True, "low": -1, "high": 1})
        _, problems = sc.load(self.root)
        self.assertTrue(any("no interval" in p for p in problems))

    def test_hash_ignores_line_endings(self):
        # write each input with LF, then with CRLF, as bytes (text mode would translate newlines on Windows)
        lf = {rel: (self.root / rel).read_bytes().replace(b"\r\n", b"\n") for _, rel, _ in sc.SERIES.values()}
        for rel, data in lf.items():
            (self.root / rel).write_bytes(data)
        series_lf, _ = sc.load(self.root)
        for rel, data in lf.items():
            (self.root / rel).write_bytes(data.replace(b"\n", b"\r\n"))
        series_crlf, _ = sc.load(self.root)
        self.assertEqual({k: v["sha256"] for k, v in series_lf.items()},
                         {k: v["sha256"] for k, v in series_crlf.items()})

    def test_unresolved_is_not_matching(self):
        self.assertEqual(sc.call(sc.sign({"low": -0.1, "high": 0.2}), "negative"), "unresolved")
        self.assertEqual(sc.call("positive", "negative"), "opposite")


if __name__ == "__main__":
    unittest.main()