"""Review wrapper for the unchanged 50-epoch source. Default is inspection only."""

import argparse
import math
import sys
from pathlib import Path

import refit as budget


def validate_selection(selection, manifest):
    check = budget.require
    keys = {"/".join(k) for k in budget.M["GRIDS"]}
    check(
        selection.get("manifest_sha256") == budget.M["digest"](manifest)
        and selection.get("reference", "").strip()
        and selection.get("decided_utc", "").strip(),
        "documented decision",
    )
    check(
        set(selection["series"]) == set(selection["zeros"]) == keys,
        "three zero receipts",
    )
    for k in keys:
        v = selection["zeros"][k]
        check(
            type(v["seconds"]) in (int, float)
            and math.isfinite(v["seconds"])
            and v["seconds"] > 0,
            "zero timing",
        )
        labels = selection["series"][k]
        arch, norm = k.split("/")
        if labels != ["0"]:
            budget.inventory(arch, norm, labels)
        first = budget.M["plan"](arch, norm, ["0"])[0]
        pins = v["records"]
        check(
            set(pins) == set(first["files"])
            and all(
                isinstance(s, str)
                and len(s) == 64
                and all(c in "0123456789abcdef" for c in s)
                for s in pins.values()
            ),
            "zero files",
        )


def validate_zeros(selection, manifest, lookup):
    validate_selection(selection, manifest)
    for k, meta in selection["zeros"].items():
        series = k.split("/")
        recipe = budget.M["recipe"](manifest, *series)
        first = budget.M["plan"](*series, ["0"])[0]
        ref = None
        for name in first["files"]:
            record = lookup(name)
            budget.require(
                budget.M["digest"](record) == meta["records"][name],
                "zero record changed",
            )
            if name == first["reference_path"]:
                ref = budget.M["fresh_reference"](
                    record, name, recipe, first["checkpoint"]
                )
            else:
                budget.require(ref is not None, "missing fresh reference")
                budget.M["validate_record"](
                    record, recipe, first["checkpoint"], ref, path=name
                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "work", "receipt"):
        cli.add_argument("--" + name, required=True, type=Path)
    for name in ("arch", "norm", "epsilon"):
        cli.add_argument("--" + name, required=True)
    cli.add_argument("--selection", type=Path)
    cli.add_argument("--snapshot", type=Path)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    manifest = budget.read(args.manifest)
    budget.validate(manifest)
    arch, norm, eps = args.arch, args.norm, args.epsilon
    budget.require(eps in budget.M["GRIDS"][arch, norm], "exact label")
    selection = None
    if eps != "0":
        budget.require(
            args.selection and args.snapshot,
            "nonzero requires selection and zero snapshot",
        )
        selection = budget.read(args.selection)
        validate_zeros(
            selection, manifest, lambda name: budget.read(args.snapshot / name)
        )
        budget.require(
            eps in selection["series"][arch + "/" + norm], "outside recorded subset"
        )
    work = args.work.resolve()
    budget.require(
        work.drive.upper() != "C:" and args.receipt.resolve().drive.upper() != "C:",
        "scratch",
    )
    budget.cache(work)
    items = budget.M["plan"](arch, norm, [eps])
    receipt = {
        "manifest_sha256": budget.M["digest"](manifest),
        "image_cache_sha256": budget.CACHE,
        "selection_sha256": budget.M["digest"](selection) if selection else None,
        "paths": items[0]["files"],
        "requested": [arch, norm, eps],
    }
    if not args.execute:
        print("Inspection only", receipt)
        return
    # A receipt describes intent. The six separately validated records establish completion.
    budget.write(args.receipt, receipt)
    sys.path.insert(0, str(budget.ROOT / "src"))
    budget.M["execute"](manifest, items, work)


if __name__ == "__main__":
    main()
