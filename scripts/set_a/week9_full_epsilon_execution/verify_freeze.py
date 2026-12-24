"""Check the Part 2 freeze using the saved preflight and local source files only."""

import hashlib
import json
from pathlib import Path

import measure

HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read(name):
    return json.loads((HERE / name).read_bytes())


def verify():
    packet = read("launch_manifest.json")
    require(packet["status"] == "FROZEN_FOR_REVIEW", "review status")
    for name, pin in packet["files_lf_sha256"].items():
        require(sha((HERE / name).read_bytes().replace(b"\r\n", b"\n")) == pin, name)
    proposal = read("execution_manifest_PROPOSAL.json")
    require(
        proposal["registration_commit"] is None
        and proposal["execution_source_commit"] is None,
        "unregistered",
    )
    require(set(proposal["source_pins"]) == set(measure.PINNED_SOURCE), "source files")
    for name, pin in proposal["source_pins"].items():
        require(
            sha((measure.ROOT / name).read_bytes().replace(b"\r\n", b"\n")) == pin, name
        )
    items = [row for arch, norm in measure.GRIDS for row in measure.plan(arch, norm)]
    require(
        len(items) == 26 and items == read("launch_plan_PROPOSAL.json")["models"],
        "grid",
    )
    aliases = [
        row["checkpoint"]
        for row in items
        if measure.published_accuracy(row["checkpoint"])[0] is None
    ]
    require([r["file"] for r in aliases] == ["resnet18_linf_eps0.ckpt"], "ungated")
    records = read("preflight_13371050.json")["records"]
    require(
        len(records) == 2
        and {r["architecture"] for r in records} == {"resnet18", "resnet50"},
        "anchors",
    )
    for rec in records:
        arch = rec["architecture"]
        zero = measure.plan(arch, "l2")[0]["checkpoint"]
        require(
            rec["source_commit"] == packet["source_commit"]
            and rec["runtime"] == proposal["runtime"]
            and rec["source_pins_checked"] == proposal["source_pins"]
            and rec["tf32_matmul"] is False
            and rec["tf32_cudnn"] is False,
            "source/runtime",
        )
        require(
            rec["image_subset"]["rows"] == 10000
            and rec["norm"] == "l2"
            and rec["epsilon_file_label"] == "0"
            and rec["checkpoint"]["sha256"] == zero["sha256"]
            and rec["accuracy_check"]["within"] is True
            and rec["zero_anchor_top1"] == {"resnet18": 70.24, "resnet50": 76.21}[arch],
            "zero check",
        )
        expected = [100, 512 if arch == "resnet18" else 2048, 49]
        require(
            rec["hook_check"]["images"] == 100
            and rec["hook_check"]["shape"] == expected
            and rec["hook_check"]["all_finite"] is True,
            "hook",
        )
        require(
            all(
                rec[key] == 0
                for key in (
                    "new_radius_models",
                    "count_fits",
                    "topk_fits",
                    "hub_writes",
                )
            ),
            "scope",
        )
    print(
        "SHA-256 (LF)",
        sha((HERE / "launch_manifest.json").read_bytes().replace(b"\r\n", b"\n")),
    )


if __name__ == "__main__":
    verify()
