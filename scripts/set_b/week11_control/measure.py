"""Read the local control archive. Pilot mode never fits autoencoders."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import torch
from arm import planned_runs
from execute import EXTRA, FIRST, save, select, setup, wave
from readout import (
    final_audits,
    noise_accuracy,
    paired_screen,
    paired_summary,
    read_clean,
    recalibrated_copy,
)
from runtime import HERE, digest, require


@dataclass(frozen=True)
class Baseline:
    cohort: str
    seed: int

    def identity(self):
        return {"kind": self.cohort, "seed": self.seed, "level": 0.0}

    def result(self, reference, recalibrated):
        require(
            not recalibrated and self.cohort == reference, "baseline/reference mismatch"
        )
        return f"set_b_noise/baselines/{reference}/{self.seed}/layer4.1"


def bound_path(root, run, plan, plan_rev, selection_rev, followup_rev=None):
    if isinstance(run, Baseline):
        p = root / "baseline" / run.cohort / str(run.seed) / "model.pt"
        require(
            digest(p) == plan["baseline_sha256"][run.cohort][run.seed - 42],
            "baseline changed",
        )
    else:
        folder = root / run.prefix()
        p = folder / "model.pt"
        info = json.loads((folder / "complete.json").read_bytes())
        require(
            info["identity"] == run.identity()
            and info["model_sha256"] == digest(p)
            and info["history_sha256"] == digest(folder / "history.json")
            and info["runtime"] == plan["training_runtime"]
            and info["plan"] == plan_rev
            and info.get("followup") == (followup_rev if run in EXTRA else None)
            and info["selection"] == (None if run in FIRST else selection_rev),
            "model provenance",
        )
    return p


def run_batch(
    work, data, plan_rev, selection_rev, followup_rev=None, *, size_first=False
):
    require(
        not size_first or (selection_rev and not followup_rev),
        "size-first requires selection only",
    )
    plan, _, sel = wave(work, plan_rev, selection_rev, followup_rev)
    _, _, platform, _, train, test, order = setup(data)
    from training import load_model

    from iuha.measures import comparison, count, topk

    sys.path.insert(0, str(HERE.parent / "week5_c1"))
    import noise_robustness as week5
    from c1_measure import SetB

    class Data:
        images = test.data[order]
        labels = test.targets[order]
        device = torch.device("cuda")
        accuracy = SetB.accuracy

    images = Data()
    loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=False)
    out = work / "reports" / plan_rev / (selection_rev or "pilot")

    def fetch(run):
        p = bound_path(work, run, plan, plan_rev, selection_rev, followup_rev)
        model, _ = load_model(p, device=torch.device("cuda"))
        return count.load_for_measurement(model), digest(p)

    def record(path, identity, fn):
        if path.exists():
            item = json.loads(path.read_bytes())
            require(item["identity"] == identity, "stale data")
            return item["values"]
        values = fn()
        save(path, {"identity": identity, "values": values})
        return values

    def screen(run):
        model, h = fetch(run)
        key = run.identity()
        path = out / "screen" / key["kind"] / str(key["level"]) / f"{run.seed}.json"

        def compute():
            if isinstance(run, Baseline) and run.cohort == "t4":
                acts = count.extract_activations(model, images.images, "layer4.1")
                val = {
                    "stored": {
                        "mean_norm": count.mean_activation_norm(acts),
                        "clean_pct": images.accuracy(model, images.images),
                    }
                }
            else:
                val = paired_screen(model, images, loader, count, comparison)
            val.update(noise_accuracy(model, images, week5))
            return val

        ident = {"model": key, "sha256": h, "runtime": platform}
        return record(path, ident, compute), h

    refs = {
        name: [Baseline(name, s) for s in (42, 43, 44)]
        for name in (("ncsa", "t4") if sel and not size_first else ("ncsa",))
    }
    screened = {
        name: {r.seed: screen(r)[0] for r in group} for name, group in refs.items()
    }
    norms = {
        name: mean(row["stored"]["mean_norm"] for row in group.values())
        for name, group in screened.items()
    }
    reference = screened["ncsa"]
    if sel is None:
        rows = []
        diagnostics = []
        for r in sorted(FIRST, key=lambda x: x.prefix()):
            if r.kind == "bounded":
                continue
            result, h = screen(r)
            diagnostics.append(
                {
                    "kind": r.kind,
                    "level": r.level,
                    **paired_summary({42: result}, reference),
                }
            )
            rows.append(
                {
                    "seed": r.seed,
                    "kind": r.kind,
                    "level": r.level,
                    "model_sha256": h,
                    "clean_pct": result["stored"]["clean_pct"],
                    "norm_ratio": result["stored"]["mean_norm"] / norms["ncsa"],
                }
            )
        record(
            out / "pilot_screens.json",
            {"plan": plan_rev, "diagnostics": diagnostics},
            lambda: {
                "ncsa_baseline": paired_summary(reference, reference),
                "pilots": diagnostics,
            },
        )
        save(
            out / "selection_candidate.json",
            {"plan_commit": plan_rev, "pilots": rows, "choice": select(rows)},
        )
        return

    candidate = json.loads(
        (out.parent / "pilot" / "selection_candidate.json").read_bytes()
    )
    require(sel == candidate, "different pilot decision")
    _, final = planned_runs(select(sel["pilots"]))
    if size_first:
        final = {r for r in final if r.kind == "bounded"}
    else:
        from report import size_evidence

        size_evidence(out)
    if followup_rev:
        final |= EXTRA
    ordered = sorted(final, key=lambda r: r.prefix())
    selected = {(r["kind"], r["level"]): r["model_sha256"] for r in sel["pilots"]}
    by_level = {}
    for r in ordered:
        value, h = screen(r)
        if r in FIRST and r.kind != "bounded":
            require(h == selected[r.kind, r.level], "pilot weights changed")
        require(
            50 <= value["stored"]["clean_pct"] <= 100,
            "report exclusion before proceeding",
        )
        by_level.setdefault((r.kind, r.level), {})[r.seed] = value
    audit_record = final_audits(by_level, reference)
    audits = {(v["kind"], v["level"]): v for v in audit_record}
    record(
        out
        / (
            "audits_size.json"
            if size_first
            else "audits_extended.json"
            if followup_rev
            else "audits.json"
        ),
        audit_record,
        lambda: audit_record,
    )

    def measure(r, reference, recompute):
        model, h = fetch(r)
        path = out / r.result(reference, recompute) / "measure.json"

        def compute():
            net = recalibrated_copy(model, loader) if recompute else model
            acts = count.extract_activations(net, images.images, "layer4.1")
            return read_clean(
                r, acts, reference, norms[reference], count, topk, recompute
            )

        ident = {
            "model": r.identity(),
            "sha256": h,
            "runtime": platform,
            "reference": reference,
            "ref_norm": norms[reference],
            "bn_recomputed": recompute,
        }
        record(path, ident, compute)

    for ref, baselines in refs.items():
        for base in baselines:
            measure(base, ref, False)
        for run in ordered:
            measure(run, ref, False)
            if audits[run.kind, run.level]["repeat_count"]:
                measure(run, ref, True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--plan", required=True)
    cli.add_argument("--selection")
    cli.add_argument("--execute", action="store_true", required=True)
    cli.add_argument("--followup")
    cli.add_argument("--size-first", action="store_true")
    args = cli.parse_args()
    run_batch(
        args.work.resolve(),
        args.data.resolve(),
        args.plan,
        args.selection,
        args.followup,
        size_first=args.size_first,
    )
