"""Validate the Part 2 handoff offline, without authorizing registration or fits."""
import csv
import hashlib
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.parent / "week8_full_epsilon_protocol"
IDENTITY_FIELDS = (
    "series", "architecture", "norm", "epsilon_file_label", "epsilon_display",
    "epsilon_pixel_fraction", "epsilon_pixel_value", "epsilon_units", "file", "sha256",
    "size_bytes", "hf_repository", "hf_revision", "network_training_replicates",
)


def main():
    manifest = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
    old = json.loads((HISTORICAL / "proposal_manifest.json").read_text(encoding="utf-8"))
    spec = importlib.util.spec_from_file_location("historical_protocol", HISTORICAL / "validate.py")
    historical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(historical)
    historical_result = historical.validate(
        old, json.loads((HISTORICAL / "source_pins.json").read_text(encoding="utf-8"))
    )
    assert "NOT_REGISTERED" in manifest["status"]
    assert manifest["execution_ready"] is False and manifest["scientific_fits_run"] == 0
    assert manifest["execution_source_commit"] is None
    assert manifest["execution_platform_runtime"] is None
    models = manifest["checkpoint_inventory"]
    assert len(models) == len({m["file"] for m in models}) == 26
    old_models = {m["file"]: m for m in old["checkpoints"]}
    for model in models:
        assert {k: model[k] for k in IDENTITY_FIELDS} == {
            k: old_models[model["file"]][k] for k in IDENTITY_FIELDS
        }
        assert model["new_measurement_in_extension"] is True
        assert model["role"] == "fresh_secondary_series_point"
        label = Fraction(model["epsilon_file_label"])
        anchors = {0, 1, 4, 8} if model["norm"] == "linf" else {0, 1, 3, 5}
        assert model["reported_four_point_reference_point"] == (label in anchors)
        expected_seen = "REPORTED_AND_INSPECTED" if label in anchors else "UNCONFIRMED_ACROSS_AUTHORS"
        assert model["values_seen_status"] == expected_seen
    assert sum(m["reported_four_point_reference_point"] for m in models) == 12
    with (HERE / "checkpoint_inventory.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 26
    for row, model in zip(rows, models, strict=True):
        assert all(str(model[k]) == value for k, value in row.items())
    for key in ("count", "topk", "sae_seeds", "tf32"):
        assert manifest["measurement"][key] == old["measurement"][key]
    assert manifest["image_subset"] == old["image_subset"]
    assert manifest["preprocessing"] == old["preprocessing"]
    historical.checked_sources(manifest["source_pins"])
    analysis = manifest["analysis"]
    assert all("secondary" in role.lower() for role in analysis["full_series_roles"].values())
    assert analysis["sample_sizes"] == old["analysis"]["sample_sizes"]
    timing = manifest["linf_registration_timing"]
    assert timing["known_reported_grid_numerators_over255"] == [0, 1, 4, 8]
    assert timing["remaining_grid_numerators_over255"] == [0.5, 2]
    assert timing["remaining_values_seen_status"] == "UNCONFIRMED"
    assert "secondary" in timing["six_point_role"].lower()
    assert timing["registration_date"] is None
    for series, reference in manifest["reference_sources"].items():
        zero = next(m for m in models if m["series"] == series and Fraction(m["epsilon_file_label"]) == 0)
        assert reference["zero_checkpoint_sha256"] == zero["sha256"]
        assert reference["activation_norm_reference"]["value"] is None
        assert reference["fitted_zero_normalizers"]["values"] is None
        assert reference["activation_norm_reference"]["proposed_source"] != reference["fitted_zero_normalizers"]["proposed_source"]
    result = {
        "status": "offline_handoff_validation_passed",
        "checkpoint_identities_verified_against_merged_pr88": 26,
        "fresh_measurements_in_preferred_design": 26,
        "added_radii_relative_to_four_point_grids": 14,
        "reported_original_radius_points": 12,
        "historical_proposal_validation": historical_result,
        "unchanged_settings_subset_source_pins": True,
        "old_sources_or_prereg_edited": False,
        "weights_or_images_loaded": False,
        "new_fits": 0,
        "registration_or_execution_authorized": False,
        "manifest_sha256": hashlib.sha256((HERE / "manifest.json").read_bytes()).hexdigest(),
        "inventory_sha256": hashlib.sha256((HERE / "checkpoint_inventory.csv").read_bytes()).hexdigest(),
    }
    (HERE / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
