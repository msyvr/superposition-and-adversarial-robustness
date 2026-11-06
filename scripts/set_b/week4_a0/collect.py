"""Collect bounded private-HF provenance; never train or expose the token."""

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import re
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", default="algoverse-iua/week2-c1-checkpoints")
    parser.add_argument("--since-utc", default="2026-11-03T12:00:00")
    parser.add_argument("--live-log-dir", type=Path)
    parser.add_argument("--jobs-json", type=Path, required=True)
    args = parser.parse_args()
    token = args.token_file.read_text(encoding="utf-8-sig").strip()
    jobs = json.loads(args.jobs_json.read_text(encoding="utf-8"))

    def get(url):
        request = urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read(), response.headers.get("Link")

    base = "https://huggingface.co"
    url = f"{base}/api/models/{args.repo}/commits/main?limit=100"
    commits = []
    for _ in range(12):
        content, link = get(url)
        page = json.loads(content)
        commits.extend(page)
        if not page or min(c["date"] for c in page) < args.since_utc or not link:
            break
        url = re.search(r"<([^>]+)>", link).group(1)
    else:
        raise RuntimeError("History bound exhausted: increase explicitly before claiming completeness")
    revision = commits[0]["id"]
    pattern = r"set_b/cifar10_resnet18/batch128/eps_0\.(?:01|02|03)/run_[012]/run_info.json"

    def metadata(commit):
        content, _ = get(f"{base}/{args.repo}/resolve/{commit['id']}/{commit['title']}")
        return {"hf_commit": commit["id"], "date": commit["date"], "path": commit["title"],
                "sha256": hashlib.sha256(content).hexdigest(), "run_info": json.loads(content)}

    selected = [c for c in commits if re.fullmatch(pattern, c["title"])]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        history = list(pool.map(metadata, selected))
    logs = {}
    for key in jobs:
        epsilon, run = key.split(":")
        name = f"eps_{epsilon}_run_{run}.log"
        if args.live_log_dir:
            logs[key] = (args.live_log_dir / name).read_text(encoding="utf-8", errors="replace")
        else:
            path = f"set_b/cifar10_resnet18/batch128/eps_{epsilon}/run_{run}/{name}"
            content, _ = get(f"{base}/{args.repo}/resolve/{revision}/{path}")
            logs[key] = content.decode("utf-8", errors="replace")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("training_logs.json", logs), ("run_info_history.json", history),
                        ("jobs.json", jobs)):
        (args.out / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "collected_utc": dt.datetime.now(dt.UTC).isoformat(), "hf_revision": revision,
        "repo": args.repo, "history_commits_scanned": len(commits),
        "oldest_scanned_date": min(c["date"] for c in commits),
        "log_source": "live filesystem" if args.live_log_dir else "pinned HF uploads, may lag training",
        "run_info_revision_count": len(history),
    }
    (args.out / "collection.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
