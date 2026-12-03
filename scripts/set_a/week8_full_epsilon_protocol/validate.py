"""Validate this unregistered proposal offline; never load models or run measurements."""

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import re
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE_COMMIT = "9214f820005753f5d75a84bdee2cb63fcee39c01"
MODEL_REVISION = "3f04ac96136001cfe402022100728124cbe3fac5"
L2 = {Fraction(x) for x in ("0", "0.01", "0.03", "0.05", "0.1", "0.25", "0.5", "1", "3", "5")}
LINF_LABELS = {Fraction(x) for x in ("0", "0.5", "1", "2", "4", "8")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_sources(pins):
    """Read exact historical Git blobs, independent of checkout line endings and cwd."""
    blobs = {}
    for pin in pins:
        path = PurePosixPath(pin["path"])
        require(not path.is_absolute() and ".." not in path.parts, "source path must be repository-relative")
        require(pin["commit"] == SOURCE_COMMIT, "source commit differs from the proposal baseline")
        blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{SOURCE_COMMIT}:{path}"])
        require(hashlib.sha256(blob).hexdigest() == pin["sha256"], f"source SHA-256 mismatch: {path}")
        git_blob = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", f"{SOURCE_COMMIT}:{path}"], text=True,
        ).strip()
        require(git_blob == pin["git_blob"], f"Git blob mismatch: {path}")
        require(str(path) not in blobs, "duplicate source pin")
        blobs[str(path)] = blob
    return blobs


def config_defaults(blob, class_name):
    cls = next(n for n in ast.parse(blob).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return {n.target.id: ast.literal_eval(n.value) for n in cls.body if isinstance(n, ast.AnnAssign)}


def validate(manifest, pins):
    require(manifest["prepared_date"] == "2026-12-03", "preserve the actual December 3 preparation date")
    require("NOT_REGISTERED" in manifest["status"] and not manifest["execution_ready"], "proposal must remain unregistered")
    require(manifest["source_main_commit"] == SOURCE_COMMIT, "baseline commit changed")
    require(len(manifest["review_decisions"]) == 4, "four unresolved review decisions are expected")
    require(all(x["status"] == "UNAPPROVED_PROPOSAL" for x in manifest["review_decisions"]), "do not imply approval")
    models = manifest["checkpoints"]
    require(len(models) == 26 and len({m["file"] for m in models}) == 26, "expected 26 unique checkpoint paths")
    require(len({m["sha256"] for m in models}) == 26, "expected 26 distinct checkpoint hash pins")
    require(sum(m["new_measurement_in_extension"] for m in models) == 14, "expected exactly 14 additions")
    require(len({(m["series"], Fraction(m["epsilon_file_label"])) for m in models}) == 26, "duplicate series/radius")
    expected_series = {"resnet18_l2", "resnet50_l2", "resnet18_linf"}
    require({m["series"] for m in models} == expected_series, "unexpected model series")
    for model in models:
        label = Fraction(model["epsilon_file_label"])
        linf = model["norm"] == "linf"
        expected_radius = label / (255 if linf else 1)
        require(Fraction(model["epsilon_pixel_fraction"]) == expected_radius, "radius unit conversion mismatch")
        require(math.isclose(model["epsilon_pixel_value"], float(expected_radius), abs_tol=1e-15), "numeric radius mismatch")
        name = f"{model['architecture']}_{model['norm']}_eps{model['epsilon_file_label']}.ckpt"
        require(model["file"] == name, "checkpoint filename/radius mismatch")
        require(re.fullmatch(r"[0-9a-f]{64}", model["sha256"]) is not None, "invalid checkpoint SHA-256")
        require(model["hf_revision"] == MODEL_REVISION, "model repository revision changed")
        require(model["hf_repository"] == "madrylab/robust-imagenet-models", "model repository changed")
        require(model["size_bytes"] > 0 and model["network_training_replicates"] == 1, "invalid model metadata")
        added = label in ({Fraction("0.5"), Fraction("2")} if linf else L2 - {0, 1, 3, 5})
        require(model["new_measurement_in_extension"] == added, "addition versus anchor classification mismatch")
    for series in expected_series:
        grid = {Fraction(m["epsilon_file_label"]) for m in models if m["series"] == series}
        require(grid == (LINF_LABELS if series.endswith("linf") else L2), f"incomplete radius grid: {series}")
        # Zero contributes to the linear fit only, never to log epsilon.
        n = len(grid)
        kind = "linf" if series.endswith("linf") else "l2"
        sizes = manifest["analysis"]["sample_sizes"]
        require(sizes[f"{kind}_linear"] == {"n": n, "df": n - 2}, "linear sample size/df mismatch")
        positive = [x for x in grid if x > 0]
        require(sizes[f"{kind}_log"] == {"n": len(positive), "df": len(positive) - 2}, "log zero exclusion/df mismatch")
    zeros = {m["series"]: m for m in models if Fraction(m["epsilon_file_label"]) == 0}
    require(zeros["resnet18_linf"]["file"] != zeros["resnet18_l2"]["file"], "norm-specific zero files must stay separate")
    require(zeros["resnet18_linf"]["sha256"] != zeros["resnet18_l2"]["sha256"], "do not substitute zero checkpoint hashes")
    measurement = manifest["measurement"]
    preprocessing = manifest["preprocessing"]
    require(preprocessing["stage"] == "layer4 post-final-block output" and preprocessing["hook"] == "net.layer4 on the normalized wrapper", "stage/hook changed")
    require(preprocessing["activation_rows"] == 490000 and preprocessing["spatial_positions_per_image"] == 49, "activation shape changed")
    require(preprocessing["channels"] == {"resnet18": 512, "resnet50": 2048}, "architecture widths changed")
    require(preprocessing["clean_inputs_only"] and not preprocessing["new_attacks"] and not measurement["tf32"], "input/precision contract changed")
    require(measurement["sae_seeds"] == [1001, 1002], "SAE seed contract changed")
    require(measurement["topk"]["executed_k"] == [8, 16, 32] and measurement["topk"]["primary_k"] == 16, "preserve all-k defaults and primary k16")
    require(measurement["topk"]["fit_and_score_rows"] == 490000 and measurement["topk"]["row_subsample"] is None, "unexpected row sampling")
    blobs = checked_sources(pins)
    ae = config_defaults(blobs["src/iuha/measures/count.py"], "AEConfig")
    for key, source_key in (("lambda", "l1_lambda"), ("expansion", "expansion"), ("learning_rate", "learning_rate"),
                            ("batch_size", "batch_size"), ("max_epochs", "max_epochs"), ("patience", "patience"),
                            ("fit_rows", "n_fit_rows")):
        require(measurement["count"][key] == ae[source_key], f"count default mismatch: {key}")
    topk = config_defaults(blobs["src/iuha/measures/topk.py"], "TopKConfig")
    for key in ("expansion", "batch_size", "learning_rate", "stop_early", "aux_k", "aux_coefficient"):
        require(measurement["topk"][key] == topk[key], f"TopK default mismatch: {key}")
    require(measurement["topk"]["epochs"] == topk["max_epochs"] == 50, "TopK epoch contract changed")
    subset = manifest["image_subset"]
    blob = blobs[subset["csv_path"]]
    require(hashlib.sha256(blob).hexdigest() == subset["csv_sha256"], "subset CSV pin mismatch")
    rows = list(csv.DictReader(io.StringIO(blob.decode("utf-8"))))
    ids = [row["image_id"] for row in rows]
    require(len(ids) == len(set(ids)) == 10000, "subset must contain 10,000 unique images")
    counts = Counter(row["label"] for row in rows)
    require(len(counts) == 1000 and set(counts.values()) == {10}, "subset must have ten images per class")
    require(hashlib.sha256("\n".join(ids).encode()).hexdigest() == subset["ordered_ids_sha256"], "ordered subset IDs changed")
    metadata = json.loads(blobs["scripts/set_a/week3_c5/imagenet_val_subset.json"])
    require(subset["revision"] == metadata["revision"] and subset["seed"] == metadata["seed"], "subset metadata mismatch")
    for arch, path, norm_key in (
        ("resnet18", "scripts/set_a/week5_resnet18/outcome.json", "mean_norms"),
        ("resnet50", "scripts/set_a/week3_c6/set_a_c6_resnet50.json", "clean_mean_norms"),
    ):
        record = json.loads(blobs[path])
        require(manifest["reference"][f"{arch}_l2"]["value"] == record[norm_key][0], "inherited zero reference changed")
    card = json.loads((HERE / "model_card_source.json").read_text(encoding="utf-8"))
    require(hashlib.sha256(card["content_utf8"].encode()).hexdigest() == manifest["model_card_source"]["sha256"], "pinned model card changed")
    return {"status": "offline_proposal_validation_passed", "prepared_date": manifest["prepared_date"],
            "checkpoints": 26, "additions": 14, "series": 3, "source_blobs_verified": len(blobs),
            "checkpoint_contents_verified": False, "weights_or_images_loaded": False,
            "measurements_run": 0, "registration_or_execution_authorized": False}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=HERE / "proposal_manifest.json")
    ap.add_argument("--out", type=Path, help="optional small JSON validation record")
    args = ap.parse_args()
    result = validate(json.loads(args.manifest.read_text(encoding="utf-8")),
                      json.loads((HERE / "source_pins.json").read_text(encoding="utf-8")))
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
