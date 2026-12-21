"""Verify the archived X6 records and report both models' values without refitting."""
import csv
import hashlib
import importlib.util
import io
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Other tasks also have readout.py. Avoid changing sys.path or sharing their module name.
_spec = importlib.util.spec_from_file_location("x6_saved_readout", HERE / "readout.py")
_reader = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reader)
readout, require = _reader.readout, _reader.require


def close(x, y):
    require(math.isfinite(x) and math.isclose(x, y, abs_tol=1e-12, rel_tol=1e-12))


def compare(actual, expected):
    require(type(actual) is type(expected))
    if isinstance(actual, dict):
        require(actual.keys() == expected.keys())
        for k in actual:
            compare(actual[k], expected[k])
    elif isinstance(actual, list):
        require(len(actual) == len(expected))
        for x, y in zip(actual, expected, strict=True):
            compare(x, y)
    elif type(actual) is float:
        close(actual, expected)
    else:
        require(actual == expected)


def verify_revision(folder, evidence):
    rev = json.loads((folder / "x6_revision.json").read_bytes())
    require(rev["pipeline_commit"] == "9a8d18e1c513e057928ce33830bb4ba312ad61eb")
    require(rev["parent"]["commit"] == "c05298ad5896d57aea52d0e2fd255973bc3d8dfb")
    delta = rev["revised_entries_sha256"]
    require(set(delta) == {"dataset_pins.json", "existing_artifact_pins.json"})
    original = rev["original_review_packet_sha256"]
    first = rev["original_manifest"]
    updates = rev["revised_manifest_entries"]
    prefix = "output/restart_20261217/empirical/x6_ready/"
    require(len(original) == 17 and len(first) == 51)
    require(set(updates) == {"decision.json", prefix + "readiness_latest.json",
                            *(prefix + name for name in delta)})
    require(sorted([*updates, "source.sha256"]) == rev["files_changed"])
    require(rev["revision"]["parent_packet"] == rev["parent"]["packet"] == evidence["original_packet"])
    require(rev["revision"]["packet"] == evidence["packet"])
    require(rev["source_manifest"] == evidence["source_manifest"])
    for packet, files, key, pin in (
        (original, first, "original_packet", rev["parent"]["source_manifest"]),
        (original | delta, dict(sorted((first | updates).items())), "packet", rev["source_manifest"]),
    ):
        require(all(files.get(prefix + name) == h for name, h in packet.items()))
        digest = hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()
        require(digest == evidence[key])
        manifest = "".join(f"{h}  {path}\n" for path, h in files.items())
        require(hashlib.sha256(manifest.encode()).hexdigest() == pin)
    ex = evidence["extraction"]
    require(delta["dataset_pins.json"] == ex["dataset_pins_sha256"])
    # The input checker rewrites checked_utc just before extraction.
    runtime = rev["runtime_check"]
    require(runtime["sha256"] == ex["readiness_sha256"] and runtime["packet"] == evidence["packet"])
    require(runtime["sample_order_sha256"] == ex["sample_order_sha256"])
    require(runtime["checked_utc"] < ex["started_utc"])
    require(original["extract_reviewed_features.py"] == ex["runner_sha256"])


def replay(folder=HERE):
    evidence = json.loads((folder / "evidence.json").read_bytes())
    verify_revision(folder, evidence)
    files = evidence["records"]
    require(len(files) == 19 and set(files) == {f.name for f in (folder / "records").glob("*.json")})
    docs = {}
    for name, pin in files.items():
        raw = (folder / "records" / name).read_bytes()
        require(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == pin)
        docs[Path(name).stem] = json.loads(raw)
    cfg = evidence["config"]
    ex = evidence["extraction"]
    require(ex["TF32"] is False and [ex["gpu"], ex["torch"]] == evidence["runtime"][:2])
    require(cfg["seeds"] == [1001, 1002] and cfg["primary_k"] == 16 and cfg["k_values"] == [8, 16, 32])
    require(cfg["sample_rows"] == 5000 and cfg["topk"]["batch_size"] == 4096)
    require(cfg["topk"]["max_epochs"] == 50 and cfg["topk"]["stop_early"] is False)
    report = readout(docs.__getitem__)
    compare(report, json.loads((folder / "summary.json").read_bytes()))
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(["condition", "metric", "CL_1001", "CL_1002", "NCL_1001", "NCL_1002",
                    "CL_mean", "NCL_mean", "delta_1001", "delta_1002", "mean_NCL_minus_CL"])
    for row in report["rows"]:
        mode, metric = row["mode"], row["metric"]
        groups = []
        for model in ("CL", "NCL"):
            require(ex["models"][model]["checkpoint_sha256"] == evidence["pair"][model]["sha256"])
            prefix = model + "_" + mode
            tk = docs[prefix + "_topk"]
            require(tk["config"] == cfg["topk"])
            norm = docs[model + "_raw_topk"]["transform"]["mean_activation_norm"]
            close(tk["transform"]["mean_activation_norm"], norm)
            if mode == "rescale":
                ref = evidence["CL_reference_mean_norm"]
                close(ref, docs["CL_raw_topk"]["transform"]["mean_activation_norm"])
                close(tk["transform"]["reference_norm"], ref)
                close(tk["transform"]["scale"], ref / norm)
            values = []
            for seed in cfg["seeds"]:
                c = docs[f"{prefix}_count_seed{seed}"]
                f = c["fit"]
                require(c["transform"] == tk["transform"] and c["ae_config"] == cfg["count"])
                require(f["seed"] == seed and f["fit_rows"] == cfg["sample_rows"])
                require(f["dictionary_size"] == cfg["count_dictionary_size"])
                require(f["loaded_state_checksum"] == f["best_state_checksum"])
                require(0 < f["best_epoch"] <= f["epochs_run"] <= cfg["count"]["max_epochs"])
                if metric == "count":
                    value = math.exp(c["entropy"])
                    close(value, c["count"])
                else:
                    value, = [v["error"] for v in tk["fits"] if (v["k"], v["seed"]) == (metric, seed)]
                values.append(value)
            groups.append(values)
        cl, ncl = groups
        means = list(map(statistics.mean, groups))
        delta = [y-x for x, y in zip(cl, ncl, strict=True)]
        compare(delta, row["NCL_minus_CL"])
        close(means[1]-means[0], row["mean_delta"])
        table.writerow([mode, metric, *(f"{x:.10f}" for x in (*cl, *ncl, *means, *delta, means[1]-means[0]))])
    return buf.getvalue()


if __name__ == "__main__":
    text = replay()
    if (HERE / "paired.csv").exists():
        require((HERE / "paired.csv").read_text(encoding="utf-8") == text)
    sys.stdout.write(text)
