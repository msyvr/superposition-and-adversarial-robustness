# Week 3 C5: the ImageNet validation subset for set (a)

Draws the 10,000 ImageNet validation images that set (a)'s measurements use: 10 from each of the 1,000 classes,
with the seed in `config.toml`. The list of image IDs is committed here, so every measurement uses the same
images without drawing them again.

## Files

| File | Description |
| --- | --- |
| `imagenet_subset.py` | lists the validation images, checks the listing, draws the subset, writes the two files below |
| `imagenet_val_subset.csv` | the subset: 10,000 rows of `image_id`, `synset`, `label`, sorted by `image_id` |
| `imagenet_val_subset.json` | how the subset was drawn: dataset revision, seed, size, method, Python version, the CSV's sha256, the repository commit |
| `../../../tests/test_imagenet_subset.py` | tests of the file-name parsing, the listing check and the draw, on made-up listings (no download) |

## Where the values come from

| Value | Source |
| --- | --- |
| Seed, 2001 | `config.toml` `[seeds] imagenet_subset` |
| Size, 10,000 | `config.toml` `[real_network] imagenet_subset` |
| Images | Hugging Face dataset `ILSVRC/imagenet-1k`, validation split, revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5` |

## What the script does

1. **Lists the 50,000 validation images.** From the dataset's 14 parquet files (`data/validation-*.parquet`), it
   reads only each image's file name and label, never the image bytes. The image ID is the first part of the
   file name (`ILSVRC2012_val_00027555` from `ILSVRC2012_val_00027555_n01824575.JPEG`). The synset comes from
   the label, through the dataset's `classes.py`. Where the file name also carries a synset, the two must agree,
   or the script stops.
2. **Checks the listing:** 50,000 distinct images, 1,000 classes, 50 images in each. Otherwise it stops.
3. **Draws the subset.** One `random.Random(seed)`; for each class, in sorted synset order, it draws 10 of the
   class's 50 IDs (sorted) with `sample`. The draw therefore depends only on the seed and the set of images, not
   on the order in which the files list them.
4. **Writes the CSV and the JSON.** `label` is the class's index in sorted synset order (0 to 999), the order of
   torchvision's `ImageFolder` and of the MadryLab robustness library.

The listing of all 50,000 images is saved outside the repository, in `~/.cache/iuha/imagenet_val_listing.csv`,
with the dataset revision it was read at. A later run reads it instead of the dataset: no network, no token.

## Running it

Once, on Hugging Face: accept the terms of `ILSVRC/imagenet-1k` on its dataset page. The token needs read access
(a read or write token, or a fine-grained one with "Read access to contents of all public gated repos you can
access").

From the repository root:

```bash
read -s HF_TOKEN && export HF_TOKEN       # paste the token, press Enter; it is not shown or saved
uv run --with huggingface_hub --with pyarrow python scripts/set_a/week3_c5/imagenet_subset.py
```

It prints one example file name, a line per parquet file (14), then
`drew 10,000 images (10 per class) with seed 2001`. A `WinError 10054` means the connection dropped: run it
again.

Options: `--config` (default `config.toml`), `--listing` (default `~/.cache/iuha/imagenet_val_listing.csv`),
`--out-dir` (default this folder).

## Checking it

Tests: `uv run pytest -q tests/test_imagenet_subset.py` (7 tests).

Reproducibility: with the listing saved, run `uv run python scripts/set_a/week3_c5/imagenet_subset.py` again; the
CSV's sha256 in the JSON stays `2b5064264686992617c6bfa4fd815e1aee0a5edcb2637195aa980c9195e75b76`. Two runs gave
that value. The JSON's `repo_commit` is the commit checked out when the script ran, the one before the commit that
added these files.

The CSV is a result. To change the subset, change the seed or the size in `config.toml`
by pull request and run the script again.
