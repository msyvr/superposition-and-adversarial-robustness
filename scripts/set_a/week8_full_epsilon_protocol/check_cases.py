"""Small offline negative checks for the proposal validator; no scientific fits."""

import copy
import json

from validate import HERE, validate


def main():
    original = json.loads((HERE / "proposal_manifest.json").read_text(encoding="utf-8"))
    original_pins = json.loads((HERE / "source_pins.json").read_text(encoding="utf-8"))
    cases = [
        ("duplicate checkpoint path", lambda m, p: m["checkpoints"][1].update(file=m["checkpoints"][0]["file"])),
        ("duplicate checkpoint hash", lambda m, p: m["checkpoints"][1].update(sha256=m["checkpoints"][0]["sha256"])),
        ("Linf numerator confused with pixel radius", lambda m, p: next(
            x for x in m["checkpoints"] if x["file"] == "resnet18_linf_eps0.5.ckpt"
        ).update(epsilon_pixel_fraction="1/2", epsilon_pixel_value=0.5)),
        ("anchor incorrectly counted as new model", lambda m, p: m["checkpoints"][0].update(new_measurement_in_extension=True)),
        ("zero included in L2 log-fit sample size", lambda m, p: m["analysis"]["sample_sizes"]["l2_log"].update(n=10, df=8)),
        ("unapproved switch to k16-only execution", lambda m, p: m["measurement"]["topk"].update(executed_k=[16])),
        ("proposal falsely made executable", lambda m, p: m.update(execution_ready=True)),
        ("pinned historical source hash changed", lambda m, p: p[0].update(sha256="0" * 64)),
    ]
    results = []
    for name, mutate in cases:
        manifest, pins = copy.deepcopy(original), copy.deepcopy(original_pins)
        mutate(manifest, pins)
        try:
            validate(manifest, pins)
        except ValueError as err:
            results.append({"case": name, "rejected": True, "reason": str(err)})
        else:
            raise AssertionError(f"invalid proposal accepted: {name}")
    result = {"checks": results, "invalid_cases_rejected": len(results), "scientific_fits": 0, "network_access": False}
    (HERE / "focused_checks.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Rejected all {len(results)} invalid manifest/source mutations; no GPU/network/model imports.")


if __name__ == "__main__":
    main()
