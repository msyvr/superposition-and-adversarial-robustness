# Verified pre-meeting results — 14 October 2026

## Boundary plan

1. Corrected the budget comparison. For p=.20, equal fitted dictionary energy2 yields ideal pentagon crossing .171085 vs CNN observed [.130,.135]; RMS-readout amplitude1 yields .426533 vs [.215,.220]. The unrescaled .32 vs .171 comparison was not budget matched. These new normalizations use a training-fitted approximate dictionary and are not exact per-column amplitude matching.
2. Measured training-only concept geometry at .10/.20/.40. Shared test residual fractions .004468/.034207/.005942; concept strengths differ. CNN learns geometry, not an exact prescribed pentagon. No additional representation training for this analysis.
3. Added two CNN initialization pairs at p=.20, keeping the first pair as an explicitly reused reference. Allthree calibration predictions pass: .321642 vs [.320,.325], .300217 vs [.300,.305], .309281 vs [.305,.310]. Allthree full-curve tolerances pass. Training uses the existing weighted BCE surrogate, not exact Gaussian detection loss. Same data, no new dataset replication.
4. Pixel noise tested separately, clipped Gaussian on[0,1] images, four draws at each fixed severity. Only1/3seeds crosses, between .30and.40;2/3still favor sharing at .40. No common pixel-noise boundary or theory prediction established. No severity extension or seed replacement.

## Dispute plan

5. Known-data scale pilot, five orthogonal concepts with unequal rates, fixed latent data/dictionary, published tied L1 SAE implementation,20atoms,3seeds. Baseline reconstruction/count gate passes. Latent usage count3.413856, not the literal5concepts. Mean SAE effective count grows from3.4372 at scale1 to4.2555 at scale4 (+23.81%), while geometry/latent usage are fixed. A measurement sensitivity result, not yet an explanation of adversarial training.
6. Objective homogeneity verifies, but scaled-input vs matching-penalty trained counts miss5% correspondence for2/3seeds at scale4. All results retained. TopK prototype reconstruction is not exactly scale-invariant in finite training; not a reproduction of Gorton's full recipe.

## Reproduce and verify

PROTOCOL.md and CNN_REPLICATION_PROTOCOL.md state settings, known prior results and stopping rules. Scripts: boundary.py/verify_boundary.py; scale_pilot.py/verify_scale.py; cnn_replication.py/verify_cnn.py. Use run_with_workspace_storage.ps1 and D:/iaifi_env/Scripts/python.exe. Runners refuse to overwrite output folders. Every model, score array, noise seed/hash, snapshot, prediction and audit is saved in boundary_v1,scale_v1,cnn_replication_v1. All independent verifiers passed; CNN pixel inference audit samples first128images at3levels for all6models and replays all saved-code risks/hash records. It does not claim full inference replay for every pixel-corrupted image.

Existing experimental records and claude_agent are untouched. Full derivations and results appended to research_notes/volume2.tex and output/overleaf/monosemanticity_notes/main.tex; compiled PDFs and Overleaf package updated. See TEACHER_REVIEW.md for scientific limits and stopping decision. No NCSA access was needed for this bounded batch.
