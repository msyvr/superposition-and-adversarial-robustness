"""Draw set (a)'s ImageNet validation subset from the seed in config.toml (week 3, C5).

Lists the 50,000 validation images of the Hugging Face dataset ILSVRC/imagenet-1k from its 14 parquet shards
(data/validation-*.parquet): each image's file name (ILSVRC2012_val_<8 digits>...JPEG) and label, reading only
those two columns, never the image bytes. The label's synset comes from the dataset's classes.py. Then draws
the subset: [real_network] imagenet_subset images in all (10,000), the same number from each of the 1,000
classes (10), with the seed [seeds] imagenet_subset. Writes the list of image IDs, which is committed, and a
record of how it was drawn.

Needs the terms of ILSVRC/imagenet-1k accepted on Hugging Face, and HF_TOKEN set to a read token.

Usage, from the repository root:
  uv run --with huggingface_hub --with pyarrow python scripts/set_a/week3_c5/imagenet_subset.py
The listing of all 50,000 images is saved (default ~/.cache/iuha/imagenet_val_listing.csv) and reused on the
next run, with no network and no token.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "ILSVRC/imagenet-1k"
SHARDS = "data/validation-*.parquet"
CLASSES_FILE = "classes.py"
N_VAL, N_CLASSES = 50_000, 1_000
VERSION = "imagenet_subset.py 2026-10-28 v3 (parquet shards; a saved listing needs no network)"


def parse_name(name: str) -> tuple[str, str | None]:
    """An image's file name -> (image ID, synset if the name carries one).

    'ILSVRC2012_val_00000001_n01751748.JPEG' -> ('ILSVRC2012_val_00000001', 'n01751748');
    'ILSVRC2012_val_00000001.JPEG' -> ('ILSVRC2012_val_00000001', None). Any folder in front is ignored.
    """
    parts = Path(name.replace("\\", "/")).name.split(".")[0].split("_")
    if len(parts) < 3 or parts[:2] != ["ILSVRC2012", "val"] or not parts[2].isdigit():
        raise ValueError(f"unexpected file name: {name}")
    synset = parts[3] if len(parts) > 3 and re.fullmatch(r"n\d{8}", parts[3]) else None
    return "_".join(parts[:3]), synset


def read_synsets(token: str, revision: str) -> list[str]:
    """The 1,000 synsets in the order of the dataset's labels 0 to 999, from its classes.py."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, CLASSES_FILE, repo_type="dataset", revision=revision, token=token)
    synsets = re.findall(r'"(n\d{8})"\s*:', Path(path).read_text(encoding="utf-8"))
    if len(synsets) != N_CLASSES or len(set(synsets)) != N_CLASSES:
        sys.exit(f"{CLASSES_FILE} lists {len(synsets)} synsets, expected {N_CLASSES} distinct ones")
    return synsets


def _rows(pf, columns: list[str]):
    for batch in pf.iter_batches(columns=columns, batch_size=1024):
        yield from batch.to_pylist()


def list_val_images(token: str, revision: str) -> list[tuple[str, str]]:
    """(image ID, synset) for every validation image, from the shards' file-name and label columns."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem(token=token)
    shards = sorted(fs.glob(f"datasets/{REPO}@{revision}/{SHARDS}"))
    if not shards:
        sys.exit(f"no {SHARDS} in {REPO} at revision {revision}")
    synsets = read_synsets(token, revision)
    images = []
    for k, shard in enumerate(shards):
        with fs.open(shard, "rb") as f:
            pf = pq.ParquetFile(f)
            try:     # only the file name inside the image column; no image bytes
                rows = list(_rows(pf, ["image.path", "label"]))
            except (KeyError, ValueError):
                print("  (reading the whole image column: this shard's file names are not readable alone)")
                rows = [{"image": {"path": r["image"]["path"]}, "label": r["label"]}
                        for r in _rows(pf, ["image", "label"])]
        for r in rows:
            path = (r.get("image") or {}).get("path")
            if not path:
                sys.exit(f"{shard}: an image without a file name; columns: {pf.schema_arrow}")
            image_id, named_synset = parse_name(path)
            synset = synsets[r["label"]]
            if named_synset is not None and named_synset != synset:
                sys.exit(f"{path}: label {r['label']} is {synset} in {CLASSES_FILE}, the file name says {named_synset}")
            images.append((image_id, synset))
        if k == 0:
            print(f"  e.g. {rows[0]['image']['path']} -> {images[0]}", flush=True)
        print(f"  shard {k + 1}/{len(shards)}: {len(images):,} images so far", flush=True)
    return images


def check_listing(images: list[tuple[str, str]]) -> None:
    """The ImageNet validation set: 50,000 distinct images, 1,000 classes, 50 images each."""
    per_class = defaultdict(int)
    for _, synset in images:
        per_class[synset] += 1
    problems = []
    if len(images) != N_VAL:
        problems.append(f"{len(images)} images, expected {N_VAL}")
    if len({i for i, _ in images}) != len(images):
        problems.append("repeated image IDs")
    if len(per_class) != N_CLASSES:
        problems.append(f"{len(per_class)} classes, expected {N_CLASSES}")
    if set(per_class.values()) != {N_VAL // N_CLASSES}:
        problems.append("classes without exactly 50 images")
    if problems:
        sys.exit("the listing is not the ImageNet validation set: " + "; ".join(problems))


def draw_subset(images: list[tuple[str, str]], n_total: int, seed: int) -> list[tuple[str, str, int]]:
    """The same number of images from every class, drawn with one random.Random(seed).

    Classes are taken in sorted synset order, and each class's IDs in sorted order, so the draw depends only on
    the seed and the set of images. The label is the class's index in sorted synset order (0 to 999), the
    order of torchvision's ImageFolder and of the MadryLab robustness library. Rows are returned sorted by ID.
    """
    by_class = defaultdict(list)
    for image_id, synset in images:
        by_class[synset].append(image_id)
    synsets = sorted(by_class)
    if n_total % len(synsets):
        raise ValueError(f"{n_total} images do not split evenly over {len(synsets)} classes")
    per_class = n_total // len(synsets)
    rng = random.Random(seed)
    rows = []
    for label, synset in enumerate(synsets):
        ids = sorted(by_class[synset])
        if len(ids) < per_class:
            raise ValueError(f"{synset} has {len(ids)} images, fewer than {per_class}")
        rows += [(image_id, synset, label) for image_id in rng.sample(ids, per_class)]
    return sorted(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config.toml"))
    ap.add_argument("--listing", type=Path, default=Path.home() / ".cache" / "iuha" / "imagenet_val_listing.csv",
                    help="the 50,000-image listing: read if it exists, otherwise written here")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    a = ap.parse_args()

    import tomllib
    conf = tomllib.loads(a.config.read_text(encoding="utf-8"))
    seed = conf["seeds"]["imagenet_subset"]
    size = conf["real_network"]["imagenet_subset"]

    if a.listing.exists():   # no network: the listing records the dataset revision it was read at
        with a.listing.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        revision = rows[0]["revision"] if rows else None
        images = [(r["image_id"], r["synset"]) for r in rows]
        print(f"read {len(images):,} images from {a.listing} (dataset revision {revision})", flush=True)
    else:
        from huggingface_hub import HfApi
        token = os.environ.get("HF_TOKEN")
        if not token:
            sys.exit("set HF_TOKEN in the environment first (a read token; the dataset's terms accepted)")
        revision = HfApi(token=token).dataset_info(REPO).sha
        print(f"listing {REPO}/{SHARDS} at revision {revision} (file names and labels only) ...", flush=True)
        images = list_val_images(token, revision)
        a.listing.parent.mkdir(parents=True, exist_ok=True)
        with a.listing.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "synset", "revision"])
            w.writerows((i, s, revision) for i, s in sorted(images))
        print(f"saved the listing to {a.listing}", flush=True)
    check_listing(images)

    subset = draw_subset(images, size, seed)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = a.out_dir / "imagenet_val_subset.csv"
    with out_csv.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["image_id", "synset", "label"])
        w.writerows(subset)

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    info = {
        "script": VERSION,
        "dataset": REPO, "files": SHARDS, "synsets_from": CLASSES_FILE, "revision": revision,
        "validation_images": len(images), "classes": N_CLASSES,
        "seed": seed, "seed_source": "config.toml [seeds] imagenet_subset",
        "size": size, "size_source": "config.toml [real_network] imagenet_subset",
        "per_class": size // N_CLASSES,
        "method": "random.Random(seed).sample(sorted IDs of the class, per_class) for each class in sorted synset "
                  "order; label = index of the synset in sorted order",
        "python": sys.version.split()[0],
        "subset_csv_sha256": hashlib.sha256(out_csv.read_bytes()).hexdigest(),
        "repo_commit": head.stdout.strip() if head.returncode == 0 else None,
    }
    (a.out_dir / "imagenet_val_subset.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"drew {len(subset):,} images ({size // N_CLASSES} per class) with seed {seed} -> {out_csv}")


if __name__ == "__main__":
    main()
