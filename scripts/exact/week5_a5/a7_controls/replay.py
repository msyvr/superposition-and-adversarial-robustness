"""Replay the saved mean-energy control diagnostic offline, without Torch."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Arithmetic on the same serialized doubles differs by far less than this
# tolerance across ordinary summation/serialization implementations. This is
# not a tolerance for biological/model variation or the separate A5 GPU replay.
REPLAY_ATOL = 1e-12
GROUPS = ("t4", "ncsa", "adversarial")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def text_digest(path):
    """Hash UTF-8 text after CRLF/CR normalization to LF, including final LF."""
    text = Path(path).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def share(stats):
    means, stds = stats["per_channel_mean"], stats["per_channel_std"]
    if not means or len(means) != len(stds):
        raise ValueError("matching nonempty channel vectors required")
    if not all(math.isfinite(x) for x in means + stds) or min(stds) < 0:
        raise ValueError("finite means and nonnegative population deviations required")
    numerator = math.fsum(x*x for x in means)
    denominator = numerator + math.fsum(x*x for x in stds)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("positive finite total energy required")
    return numerator / denominator


def model_shares(data):
    clean = share(data["clean"])
    adversarial = share(data["adversarial"] or data["clean"])
    return {"clean": clean, "adversarial": adversarial,
            "mean": statistics.mean((clean, adversarial))}


def replay(root=HERE):
    root = Path(root)
    manifest = load(root / "manifest.json")
    for source in manifest["provenance_inputs"]:
        if text_digest(root / source["file"]) != source["normalized_lf_sha256"]:
            raise ValueError(f"provenance integrity mismatch: {source['file']}")
    metadata = load(root / "model_metadata.json")
    if metadata["revision"] != manifest["hf_revision"]:
        raise ValueError("model metadata revision mismatch")
    model_hashes = {x["path"]: x["lfs"]["oid"] for x in metadata["items"]}
    rows = []
    for record in manifest["records"]:
        path = root / record["file"]
        if text_digest(path) != record["normalized_lf_sha256"]:
            raise ValueError(f"saved input integrity mismatch: {record['file']}")
        data = load(path)
        flags = [v for k, v in data.items() if k.startswith("allow_tf32")]
        if data["images_fingerprint"] != manifest["images_fingerprint"]:
            raise ValueError("image set mismatch")
        if data["stage"] != "layer4.1" or not flags or any(flags):
            raise ValueError("layer or TF32 convention mismatch")
        if data["model"] != record["model"] or data["run"] != record["run"]:
            raise ValueError("model/run metadata mismatch")
        if model_hashes[data["model"]] != record["model_sha256"]:
            raise ValueError("pinned LFS model hash mismatch")
        for slot in (data["clean"], data["adversarial"] or data["clean"]):
            if (slot["channels"], slot["positions"], slot["rows"]) != (512, 16, 160000):
                raise ValueError("C1 row/channel dimensions mismatch")
        shares = model_shares(data)
        rows.append({"group": record["group"], "seed": data["training_seed"],
                     "epsilon": data["epsilon"], "share_clean": shares["clean"],
                     "share_adversarial": shares["adversarial"],
                     "share_mean": shares["mean"], "model_sha256": record["model_sha256"],
                     "stats_sha256": record["original_hub_bytes_sha256"],
                     "stats_hf_path": record["hf_path"]})
    if len(rows) != 15 or any(sum(x["group"] == g for x in rows) != 5 for g in GROUPS):
        raise ValueError("expected exactly five models in each of three groups")
    means = {g: statistics.mean(x["share_mean"] for x in rows if x["group"] == g)
             for g in GROUPS}
    return rows, {"hf_revision": manifest["hf_revision"], "group_mean_fraction": means,
                  "ncsa_minus_t4_fraction": means["ncsa"] - means["t4"],
                  "adversarial_minus_ncsa_fraction": means["adversarial"] - means["ncsa"],
                  "adversarial_minus_ncsa_percentage_points":
                      100 * (means["adversarial"] - means["ncsa"])}


def verify_published(rows, summary, root=HERE):
    """Check numerical table values, not platform-sensitive exact float objects."""
    with (Path(root) / "mean_energy_controls.csv").open(newline="", encoding="utf-8") as f:
        expected = list(csv.DictReader(f))
    if len(expected) != len(rows):
        raise ValueError("published table row count mismatch")
    for row, target in zip(rows, expected, strict=True):
        for key in ("group", "model_sha256", "stats_sha256", "stats_hf_path"):
            if row[key] != target[key]:
                raise ValueError(f"published identity mismatch: {key}")
        for key in ("seed", "epsilon", "share_clean", "share_adversarial", "share_mean"):
            if not math.isclose(row[key], float(target[key]), rel_tol=0, abs_tol=REPLAY_ATOL):
                raise ValueError(f"published number mismatch: {key}")
    target = load(Path(root) / "published_summary.json")
    for group, value in summary["group_mean_fraction"].items():
        if not math.isclose(value, target["group_mean_fraction"][group],
                            rel_tol=0, abs_tol=REPLAY_ATOL):
            raise ValueError(f"published group mean mismatch: {group}")


def compare_a5(rows, path):
    reference = {x["model_sha256"]: x for x in load(path)}
    differences = {g: [] for g in ("t4", "adversarial")}
    for row in rows:
        if row["group"] in differences:
            target = reference[row["model_sha256"]]["mean_energy_share"]
            differences[row["group"]].extend(
                abs(row[f"share_{key}"] - target[key])
                for key in ("clean", "adversarial", "mean"))
    return {g: max(values) for g, values in differences.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--a5-reference", type=Path)
    args = parser.parse_args()
    rows, summary = replay()
    verify_published(rows, summary)
    if args.a5_reference:
        summary["A5_max_absolute_share_difference"] = compare_a5(rows, args.a5_reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "mean_energy_controls.csv").open(
            "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
