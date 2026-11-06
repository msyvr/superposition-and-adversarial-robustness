"""Verify portable LF-normalized companions to historical raw-byte A2 hashes."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = "dc46fdff93f70dee76779cb592bb37095e34cc92"
INPUTS = "922c85df79f3e34aa009caca6a861a45060ec01e"


def canonical_sha256(raw):
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def build():
    execution = json.loads((HERE / "execution_provenance.json").read_text())
    source_hashes = {key.replace("\\", "/"): value
                     for key, value in execution["standard"]["source_sha256"].items()}
    files = [(SOURCE, name) for name in ("config.toml", "scripts/exact/week3_a2/run.py",
                                       "scripts/exact/week3_a2/readout.py")]
    files += [(INPUTS, f"scripts/exact/week3_a2/inputs/{name}") for name in (
        "standard_manifest.json", "adversarial_manifest.json", "penalty_manifest.json", "inclusion.json")]
    rows = []
    for commit, name in files:
        raw = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)
        normalized = raw.replace(b"\r\n", b"\n")
        if commit == SOURCE:
            historical = source_hashes[name]
        else:
            basename = Path(name).name
            arm = basename.split("_manifest")[0] if "_manifest" in basename else "standard"
            result = json.loads((HERE / f"{arm}_readouts.json").read_text())
            historical = result["manifest_sha256" if "_manifest" in basename else "inclusion_sha256"]
        allowed = {hashlib.sha256(normalized).hexdigest(),
                   hashlib.sha256(normalized.replace(b"\n", b"\r\n")).hexdigest()}
        if historical not in allowed:
            raise ValueError(f"Historical bytes differ beyond line endings: {name}")
        rows.append({"commit": commit, "path": name,
                     "historical_execution_sha256": historical,
                     "sha256_lf": canonical_sha256(raw)})
    return {"encoding": "SHA256 of text with CRLF normalized to LF",
            "scope": "Pinned measurement sources and manifests, not a claim about current main config",
            "historical_raw_hashes": "Preserved unchanged in *_readouts.json and execution_provenance.json; "
                                     "those identify Windows execution bytes. Binary NPZ hashes stay byte-exact.",
            "artifacts": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = HERE / "portable_provenance.json"
    actual = build()
    if args.write:
        path.write_text(json.dumps(actual, indent=2) + "\n")
    elif json.loads(path.read_text()) != actual:
        raise ValueError("Pinned source/manifest canonical provenance differs")
    print(f"Verified {len(actual['artifacts'])} LF-normalized source/input hashes")


if __name__ == "__main__":
    main()
