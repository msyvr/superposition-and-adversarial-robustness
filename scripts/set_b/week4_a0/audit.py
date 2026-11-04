"""Build execution segments and compare naturally repeated epochs; never train."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

PIN = "485a9362e61b3ffc24b9f212a00f44df6d6eee6c"
EPOCH = re.compile(
    r"Epoch\s+(\d+)/200 \| train loss ([\d.e+-]+) \| val loss ([\d.e+-]+)"
    r" \| val acc\s+([\d.e+-]+)% \| lr ([\d.e+-]+)"
    r" \| clean acc \(1000\)\s+([\d.e+-]+)%"
    r" \| PGD acc \(1000\)\s+([\d.e+-]+)% \| ([\d.e+-]+) s"
)
FIELDS = ("train_loss", "val_loss", "val_accuracy_percent", "learning_rate",
          "clean_accuracy_percent", "pgd_accuracy_percent", "seconds")


def parse_segments(log):
    segments = []
    for line in log.splitlines():
        if line.startswith("run: "):
            segments.append({"info": json.loads(line[5:]), "resume_epoch": 0, "epochs": []})
        if not segments:
            continue
        resume = re.search(r"Resumed from .*?: (\d+)/200 epochs done", line)
        if resume:
            segments[-1]["resume_epoch"] = int(resume.group(1))
        match = EPOCH.search(line)
        if match:
            values = dict(zip(FIELDS, map(float, match.groups()[1:]), strict=True))
            segments[-1]["epochs"].append({"epoch": int(match.group(1)), **values})
    return segments


def build(logs, histories, jobs=None):
    parsed = {key: parse_segments(value) for key, value in logs.items()}
    segments, checks = [], []
    for key, attempts in parsed.items():
        epsilon, run = key.split(":")
        prior = {}
        for index, attempt in enumerate(attempts):
            info, epochs = attempt["info"], attempt["epochs"]
            path = f"set_b/cifar10_resnet18/batch128/eps_{epsilon}/run_{run}/run_info.json"
            matching = [h for h in histories if h["path"] == path and h["run_info"] == info]
            segments.append({
                "run": key, "job_id": (jobs or {}).get(key, {}).get("job_id"),
                "segment": index + 1, "resume_checkpoint_epoch": attempt["resume_epoch"],
                "first_logged_epoch": epochs[0]["epoch"] if epochs else None,
                "last_logged_epoch": epochs[-1]["epoch"] if epochs else None,
                "gpu": info["gpu"], "torch": info["torch"], "repo_commit": info["repo_commit"],
                "tf32": info["allow_tf32"], "training_seed": info["training_seed"],
                "hf_metadata_commits": ";".join(h["hf_commit"] for h in matching),
                "metadata_matches_launch": info["repo_commit"] == PIN and info["allow_tf32"] is False,
            })
            if attempt["resume_epoch"]:
                first = epochs[0] if epochs else None
                old = prior.get(first["epoch"]) if first else None
                check = {"run": key, "segment": index + 1,
                         "resume_checkpoint_epoch": attempt["resume_epoch"],
                         "first_repeated_epoch": first["epoch"] if old else None,
                         "status": "available" if old else "no_completed_repeated_epoch_available"}
                if old:
                    differences = {f: first[f] - old[f] for f in FIELDS}
                    peers = []
                    for other_key, other_attempts in parsed.items():
                        if other_key.split(":")[0] == epsilon:
                            values = [e for a in other_attempts for e in a["epochs"]
                                      if e["epoch"] == first["epoch"]]
                            if values:
                                peers.append(values[0])
                    ranges = {f: max(p[f] for p in peers) - min(p[f] for p in peers)
                              for f in FIELDS} if peers else {}
                    check.update(before=old, after=first, differences=differences,
                                 same_epsilon_first_observation_ranges=ranges,
                                 comparator_runs=len(peers),
                                 scientific_fields_equal_at_logged_precision=all(
                                     differences[f] == 0 for f in FIELDS if f != "seconds"),
                                 interpretation="Compare differences with seed ranges by mentor judgment; "
                                                "no new numerical acceptance threshold is imposed.")
                checks.append(check)
            for epoch in epochs:
                prior.setdefault(epoch["epoch"], epoch)
    return segments, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--metadata-history", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    args = parser.parse_args()
    logs = json.loads(args.logs.read_text(encoding="utf-8"))
    histories = json.loads(args.metadata_history.read_text(encoding="utf-8"))
    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    segments, checks = build(logs, histories, jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "segments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(segments[0]))
        writer.writeheader()
        writer.writerows(segments)
    report = {
        "source_hash_encoding": "SHA256 of UTF-8 text bytes with CRLF normalized to LF",
        "source_hashes": {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for p in (args.logs, args.metadata_history, args.jobs)},
        "segments": segments, "resume_checks": checks,
        "all_segments_match_launch_metadata": all(s["metadata_matches_launch"] for s in segments),
        "limits": "Epoch metrics are rounded log values, not bitwise parameter comparisons. "
                  "HF may deduplicate identical run_info uploads: log start markers identify "
                  "segments and HF revisions corroborate metadata, not necessarily unique starts. "
                  "No repeated completed epoch means no empirical resume comparison yet.",
    }
    (args.out / "resume_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"segments": len(segments), "resume_checks": len(checks),
                      "available_checks": sum(c["status"] == "available" for c in checks),
                      "all_segments_match_launch_metadata": report["all_segments_match_launch_metadata"]}))


if __name__ == "__main__":
    main()
