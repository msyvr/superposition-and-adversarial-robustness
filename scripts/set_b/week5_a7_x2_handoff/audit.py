"""Local segment and first-repeated-epoch audit of the completed baseline pair."""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
snapshot = json.loads((HERE / "final_verification.json").read_text())
revision = snapshot["hf_revision"]
logs = json.loads((HERE / "inputs/training_logs.json").read_text())
all_segments = {}


def metrics(line):
    result = {
        name: float(v)
        for name, v in re.findall(
            r"\|\s*(train loss|val loss|val acc|lr|clean acc \(1000\)|PGD acc \(1000\))\s+([-+0-9.e]+)",
            line,
        )
    }
    return result


for i in range(5):
    raw = logs[str(i)].encode("utf-8")
    segments = []
    for line in raw.decode(errors="replace").splitlines():
        if line.startswith("run: "):
            segments.append({"metadata": json.loads(line[5:]), "epochs": {}})
        match = re.search(r"Epoch\s+(\d+)/200", line)
        if match:
            assert segments
            segments[-1]["epochs"][int(match[1])] = metrics(line)
    all_segments[i] = segments
checks = []
for i in (3, 4):
    previous = {}
    for index, seg in enumerate(all_segments[i]):
        metadata = seg["metadata"]
        assert (
            metadata["repo_commit"] == "485a9362e61b3ffc24b9f212a00f44df6d6eee6c"
            and metadata["allow_tf32"] is False
        )
        common = sorted(set(previous) & set(seg["epochs"]))
        if common:
            epoch = common[0]
            before, prev_gpu = previous[epoch]
            after = seg["epochs"][epoch]
            peers = [
                s["epochs"][epoch]
                for j, segs in all_segments.items()
                if j != i
                for s in segs
                if epoch in s["epochs"]
            ]
            fields = {
                k: {
                    "before": before[k],
                    "after": after[k],
                    "difference": after[k] - before[k],
                    "descriptive_other_seed_range": max(p[k] for p in peers)
                    - min(p[k] for p in peers),
                }
                for k in before
            }
            checks.append(
                {
                    "run": i,
                    "segment": index + 1,
                    "first_repeated_epoch": epoch,
                    "before_gpu": prev_gpu,
                    "after_gpu": metadata["gpu"],
                    "fields": fields,
                }
            )
        for epoch, v in seg["epochs"].items():
            previous[epoch] = (v, metadata["gpu"])
summary = {
    str(i): [
        {
            "first_epoch": min(s["epochs"]) if s["epochs"] else None,
            "last_epoch": max(s["epochs"]) if s["epochs"] else None,
            "gpu": s["metadata"]["gpu"],
            "torch": s["metadata"].get("torch_version", s["metadata"].get("torch")),
            "commit": s["metadata"]["repo_commit"],
            "tf32": s["metadata"]["allow_tf32"],
        }
        for s in all_segments[i]
    ]
    for i in (3, 4)
}
report = {
    "source_verification_utc": snapshot["checked_utc"],
    "hf_revision": revision,
    "segments": summary,
    "first_repeated_epoch_checks": checks,
    "limitations": "Rounded logged metrics; peer ranges are descriptive and are not an equivalence threshold.",
}
(HERE / "resume_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
