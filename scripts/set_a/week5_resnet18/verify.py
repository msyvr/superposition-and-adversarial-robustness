"""Validate saved ResNet-18 records and apply the existing late-decline check first."""

import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATA = OUT / "records"
hub = json.loads((OUT / "hub_verification.json").read_text())
expected_hashes = {r["path"]: r["sha256"] for r in hub["records"]}
execution = json.loads((OUT / "execution_manifest.json").read_text())
source_endings = {}
for path, expected in execution["source_sha256"].items():
    raw = subprocess.check_output(
        [
            "git",
            "-C",
            str(OUT.parents[2]),
            "show",
            f"{execution['source_commit']}:{path}",
        ]
    )
    lf = raw.replace(b"\r\n", b"\n")
    variants = {"LF": lf, "CRLF": lf.replace(b"\n", b"\r\n")}
    matches = [
        name
        for name, content in variants.items()
        if hashlib.sha256(content).hexdigest() == expected
    ]
    assert matches, path
    source_endings[path] = matches[0]
epsilons = (0, 1, 3, 5)
records = {}
files = []
for e in epsilons:
    folder = DATA / f"eps_{e}/layer4"
    records[e] = {
        p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))
    }
    assert len(records[e]) == 6
    stat = records[e]["stats"]
    assert stat["clean"]["channels"] == 512 and stat["clean"]["rows"] == 490000
    for name, d in records[e].items():
        assert (
            d["images"] == 10000 and d["arch"] == "resnet18" and d["stage"] == "layer4"
        )
        assert d["l2_epsilon"] == e and d["allow_tf32"] is False
        assert d["models_revision"] == "3f04ac96136001cfe402022100728124cbe3fac5"
        assert d["checkpoint"] == stat["checkpoint"]
        if name.startswith("count_"):
            assert d["seeds"] == [1001, 1002] and len(d["fits"]) == 2
            assert math.isclose(
                d["count"], statistics.mean(d["fit_counts"]), rel_tol=1e-12
            )
            for fit in d["fits"]:
                assert (
                    fit["ae_config"]["l1_lambda"] == 0.1
                    and fit["ae_config"]["expansion"] == 4
                )
                assert fit["fit"]["fit_rows"] == 10000
        if name.startswith("topk_"):
            assert d["rows"] == 490000 and d["topk_config"]["stop_early"] is False
            assert {(f["k"], f["seed"]) for f in d["fits"]} == {
                (k, s) for k in (8, 16, 32) for s in (1001, 1002)
            }
            for fit in d["fits"]:
                assert fit["fit"]["epochs_run"] == 50
                losses = fit["fit"]["epoch_losses"]
                assert len(losses) == 50 and all(
                    math.isfinite(x) and x > 0 for x in losses
                )
            for k in (8, 16, 32):
                assert math.isclose(
                    d["error"][str(k)],
                    statistics.mean(f["error"] for f in d["fits"] if f["k"] == k),
                    rel_tol=1e-12,
                )
        p = folder / (name + ".json")
        canonical = p.read_bytes().replace(b"\r\n", b"\n")
        sha = hashlib.sha256(canonical).hexdigest()
        assert (
            sha
            == expected_hashes["set_a_c6/resnet18/" + p.relative_to(DATA).as_posix()]
        )
        files.append(
            {
                "path": p.relative_to(DATA).as_posix(),
                "sha256": sha,
                "gpu": d["gpu"],
            }
        )
late = {}
for cond, limit in [
    ("standardize", 16.955066168403714),
    ("rescale", 5.877652261425667),
]:
    declines = {}
    for e in epsilons:
        fits = records[e]["topk_" + cond]["fits"]
        declines[str(e)] = [
            (f["fit"]["epoch_losses"][40] - f["fit"]["epoch_losses"][49])
            / f["fit"]["epoch_losses"][40]
            for f in fits
            if f["k"] == 16
        ]
    means = [statistics.mean(v) for v in declines.values()]
    seed_spread = statistics.mean(abs(v[0] - v[1]) for v in declines.values())
    ratio = (max(means) - min(means)) / seed_spread
    late[cond] = {
        "decline_by_epsilon": declines,
        "mean_seed_spread": seed_spread,
        "epsilon_range_over_seed_spread": ratio,
        "set_b_trigger_reference": limit,
        "reaches_refit_reference": ratio >= limit,
        "epsilon0_minus_epsilon5": means[0] - means[-1],
    }
report = {
    "files": files,
    "validated_files": len(files),
    "hf_revision": hub["revision"],
    "all_hub_hashes_match": True,
    "source_matches_pinned_git_up_to_line_endings": True,
    "recorded_source_line_endings": source_endings,
    "late_decline": late,
    "diagnostic_reference_reached": any(v["reaches_refit_reference"] for v in late.values()),
    "limitations": [
        "One pretrained model per epsilon; SAE seeds are not independent network training runs.",
        "Files may record different compatible GPU types after job preemption; TF32 is off in every record.",
        "This validates saved records, not a fresh re-extraction or refit.",
    ],
}
(OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
