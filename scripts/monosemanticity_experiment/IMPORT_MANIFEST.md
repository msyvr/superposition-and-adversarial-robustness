# Import manifest

Source: https://github.com/niluiuc/monosemanticity_experiment, branch `nil-research`, commit `ec7349b1924bd565f4728fb073199461dcf7ced7` (2026-10-08, Indranil Das). The `main` branch of that repository holds only its initial scaffold.

Rule: every file is copied with its path unchanged except (a) arrays and archives (`.npy`, `.npz`, `.pt`, `.zip`, `.tar`), (b) any file over 1 MB, and (c) the `tmp/` directory. Those stay in the source repository at the commit above, which is public, and are listed below so nothing is lost silently. The copy was made on 2026-10-11; a first version of this import included `tmp/` by mistake and was corrected in the following commit.

Kept and tracked: 2576 files, 68.6 MB. Left in the source: 898 files, 417 MB. Copied but not tracked, because this repository's `.gitignore` excludes them: 6 files (claude_agent/agent_reviews/numerics_results/logs/ww_s0.001_c0.log, claude_agent/agent_reviews/numerics_results/logs/ww_s0.01_c0.log, project1_toy/real_projected_ncl_20261008/outputs/logs/gate_diagnostic_11212585.log, project1_toy/real_projected_ncl_20261008/outputs/logs/prevalence_11212722.log, project1_toy/real_projected_ncl_20261008/outputs/logs/probe_replication_11212673.log, project1_toy/runs/protocol_v1_2026-10-05/run.log).

## Files over 1 MB, left in the source

- project1_toy/broader_toy_20261006/clean_run_v1/seed_0/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/repair_run_v1/seed_0/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/clean_run_v1/seed_4/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/clean_run_v1/seed_1/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/clean_run_v1/seed_2/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/repair_run_v1/seed_3/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/clean_run_v1/seed_3/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/repair_run_v1/seed_1/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/repair_run_v1/seed_4/clean_bias_profiles.json (9.4 MB)
- project1_toy/broader_toy_20261006/repair_run_v1/seed_2/clean_bias_profiles.json (9.4 MB)
- project1_toy/paper_assembly_20261006/notebook_source_archive/primary_article.html (7.9 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_angle_diagnostic_v1/p_0.05/bias_branches.json (7.0 MB)
- project1_toy/paper_assembly_20261006/notebook_source_archive/official.ipynb (4.2 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_angle_diagnostic_v1/p_0.20/bias_branches.json (3.8 MB)
- output/pdf/Superposition_Recursive_Training_Derivations.pdf (3.8 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.20_importance_1.00/landscape_bias_candidates.json (1.6 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.20_importance_0.50/landscape_bias_candidates.json (1.6 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.05_importance_1.00/landscape_bias_candidates.json (1.6 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.05_importance_0.50/landscape_bias_candidates.json (1.6 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.50_importance_1.00/landscape_bias_candidates.json (1.6 MB)
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.50_importance_0.50/landscape_bias_candidates.json (1.6 MB)
- project1_toy/head_transfer_20261007/evaluation_run_v1/clean_selection.json (1.1 MB)

## Arrays and archives, left in the source (341 files), by directory

- claude_agen_review_bygpt/controlled_image_completion_v1: 1
- claude_agen_review_bygpt/controlled_image_completion_v1/test_inference: 3
- output: 3
- project1_phase_boundary_n5_m2/project1_toy/detection_repair_20261008/run_v1: 45
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1: 1
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.10_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.10_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.10_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.20_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.20_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.20_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.35_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.35_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.35_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.50_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.50_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.50_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.70_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.70_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_five_concepts_20261008/run_v1/p0.70_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1: 1
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.10_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.10_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.10_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.20_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.20_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.20_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.35_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.35_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.35_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.50_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.50_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.50_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.70_seed0: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.70_seed1: 2
- project1_phase_boundary_n5_m2/project1_toy/learned_four_concepts_20261008/run_v1/p0.70_seed2: 2
- project1_phase_boundary_n5_m2/project1_toy/visual_detection_boundary_20261008/run_v1: 12
- project1_toy/broader_toy_20261006/clean_run_v1: 2
- project1_toy/broader_toy_20261006/clean_run_v1/seed_0: 2
- project1_toy/broader_toy_20261006/clean_run_v1/seed_1: 2
- project1_toy/broader_toy_20261006/clean_run_v1/seed_2: 2
- project1_toy/broader_toy_20261006/clean_run_v1/seed_3: 2
- project1_toy/broader_toy_20261006/clean_run_v1/seed_4: 2
- project1_toy/broader_toy_20261006/repair_run_v1/input_snapshot: 1
- project1_toy/broader_toy_20261006/repair_run_v1/input_snapshot/seed_0: 1
- project1_toy/broader_toy_20261006/repair_run_v1/input_snapshot/seed_1: 1
- project1_toy/broader_toy_20261006/repair_run_v1/input_snapshot/seed_2: 1
- project1_toy/broader_toy_20261006/repair_run_v1/input_snapshot/seed_3: 1
- project1_toy/broader_toy_20261006/repair_run_v1/input_snapshot/seed_4: 1
- project1_toy/broader_toy_20261006/repair_run_v1/seed_0: 2
- project1_toy/broader_toy_20261006/repair_run_v1/seed_1: 2
- project1_toy/broader_toy_20261006/repair_run_v1/seed_2: 2
- project1_toy/broader_toy_20261006/repair_run_v1/seed_3: 2
- project1_toy/broader_toy_20261006/repair_run_v1/seed_4: 2
- project1_toy/controlled_image_phase_20261007/learning_run_v1: 6
- project1_toy/focused_bridge_2026-10-06/toy/run_angle_diagnostic_v1/p_0.05: 1
- project1_toy/focused_bridge_2026-10-06/toy/run_angle_diagnostic_v1/p_0.20: 1
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.05_importance_0.50: 7
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.05_importance_1.00: 7
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.20_importance_0.50: 7
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.20_importance_1.00: 7
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.50_importance_0.50: 7
- project1_toy/focused_bridge_2026-10-06/toy/run_v1/p_0.50_importance_1.00: 7
- project1_toy/frequency_boundary_2026-10-06/toy/run_v1/p_0.050: 1
- project1_toy/frequency_boundary_2026-10-06/toy/run_v1/p_0.200: 1
- project1_toy/frequency_boundary_2026-10-06/toy/run_v1/p_0.350: 1
- project1_toy/frequency_boundary_2026-10-06/toy/run_v1/p_0.375: 1
- project1_toy/frequency_boundary_2026-10-06/toy/run_v1/p_0.400: 1
- project1_toy/head_transfer_20261007/evaluation_run_v1: 4
- project1_toy/head_transfer_20261007/extraction_run_v1: 4
- project1_toy/joint_phase_theory_2026-10-06/vision_adaptation_run_v1: 1
- project1_toy/paper_decision_2026-10-06/run_v1/mono_retain_0/sigma_0.00: 1
- project1_toy/paper_decision_2026-10-06/run_v1/mono_retain_0/sigma_0.30: 1
- project1_toy/paper_decision_2026-10-06/run_v1/mono_retain_0/sigma_0.60: 1
- project1_toy/paper_decision_2026-10-06/run_v1/shared_opposite_sign/sigma_0.00: 1
- project1_toy/paper_decision_2026-10-06/run_v1/shared_opposite_sign/sigma_0.30: 1
- project1_toy/paper_decision_2026-10-06/run_v1/shared_opposite_sign/sigma_0.60: 1
- project1_toy/paper_decision_2026-10-06/run_v1/shared_same_sign/sigma_0.00: 1
- project1_toy/paper_decision_2026-10-06/run_v1/shared_same_sign/sigma_0.30: 1
- project1_toy/paper_decision_2026-10-06/run_v1/shared_same_sign/sigma_0.60: 1
- project1_toy/real_network_ncl_20261008: 1
- project1_toy/real_network_ncl_20261008/outputs/clean_run_v1: 2
- project1_toy/real_network_ncl_20261008/outputs/clean_run_v1/CL: 2
- project1_toy/real_network_ncl_20261008/outputs/clean_run_v1/NCL: 2
- project1_toy/real_projected_ncl_20261008: 1
- project1_toy/real_projected_ncl_20261008/outputs/clean_run_v1: 2
- project1_toy/real_projected_ncl_20261008/outputs/clean_run_v1/CL: 2
- project1_toy/real_projected_ncl_20261008/outputs/clean_run_v1/NCL: 2
- project1_toy/real_projected_ncl_20261008/outputs/gate_diagnostic_v1: 2
- project1_toy/real_projected_ncl_20261008/outputs/prediction_run_v1: 3
- project1_toy/real_projected_ncl_20261008/outputs/prevalence_check_v1: 3
- project1_toy/real_projected_ncl_20261008/outputs/probe_replication_v1: 1
- project1_toy/real_projected_ncl_20261008/outputs/probe_replication_v1/20261018/CL: 3
- project1_toy/real_projected_ncl_20261008/outputs/probe_replication_v1/20261018/NCL: 3
- project1_toy/real_projected_ncl_20261008/outputs/probe_replication_v1/20261019/CL: 3
- project1_toy/real_projected_ncl_20261008/outputs/probe_replication_v1/20261019/NCL: 3
- project1_toy/real_projected_ncl_20261008/outputs/test_run_v1: 3
- project1_toy/runs/protocol_v1_2026-10-05/pair: 6
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.05_seed0: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.05_seed1: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.05_seed2: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.15_seed0: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.15_seed1: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.15_seed2: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.30_seed0: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.30_seed1: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.30_seed2: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.50_seed0: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.50_seed1: 5
- project1_toy/runs/protocol_v1_2026-10-05/trained/p0.50_seed2: 5
- project1_toy/vision_transfer_20261006/extraction_run_v1: 5
- project1_toy/vision_transfer_20261006/mechanism_audit_v1: 1
- project1_toy/vision_transfer_20261006/vision_run_v1: 4

## `tmp/`, left in the source: 535 files, 68 MB (scratch: a paper audit, PDFs, a source dump)


## Update on 19 October 2026 (A2)

The baseline above is preserved. Later local workspace code and small results are imported separately; see [the A2 update manifest](import_updates/20261019_a2/README.md), its SHA256 inventory and explicit exclusions. The source personal repository still ends at ec7349b1; this update is a local snapshot, not a later source commit.
