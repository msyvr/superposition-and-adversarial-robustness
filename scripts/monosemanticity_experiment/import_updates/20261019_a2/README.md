# A2: import of work after the 8 October baseline

Imported on 19 October 2026 from the local research workspace, compared against personal-repository commit `ec7349b1924bd565f4728fb073199461dcf7ced7`. The personal remote still ends at that commit. These updates are a working-directory snapshot, NOT a claim that a newer personal-repository commit existed. The CSV lists exact imported bytes by SHA256 and distinguishes new files from updates. No file was deleted, no team edit overwritten and no A1 file replaced.

## Where to start

Paths below are relative to `scripts/monosemanticity_experiment/`:

- `project1_toy/task_learned_visual_20261009/README.md`: the CNN trained on concept labels without prescribed code coordinates, its protocol, scripts and saved small summaries.
- `project1_toy/task_training_frequency_20261009/README.md`: separately trained frequency conditions and saved outcomes.
- `project1_toy/mentor_meeting_20261014/README.md`: later budget checks, three-initialization CNN study and preliminary SAE scale pilot. Read each limitation and failed criterion in the source documentation.
- `project1_toy/learned_frequency_boundary_20261009/RECOVERY_RESULTS.md`: learned toy calculations, including the original failure and subsequent bounded recovery.
- `project1_toy/plan.md`: chronological research record, not the team's frozen dispute-plan preregistration.

Other eligible post-baseline folders, code and summaries are included as listed in `included_files.csv`. Dates in historical folder names and seeds are preserved; they are not newly assigned experiment dates.

## Scope and exclusions

The original `IMPORT_MANIFEST.md` remains the historical baseline record. This directory records only A2's update. The import preserves the historical scripts and settings; it does not migrate them into the new dispute pipeline, alter shared config, or re-register already observed results. New dispute experiments must follow the mentor's current proposal and config conventions.

No weights, activations, datasets, arrays, archives, private/chat files, cache/temp folders, LaTeX (including `.tex.before` backups), PDFs or files larger than 1,000,000 bytes are added. `excluded_files.csv` lists excluded source paths and reasons; existing baseline exclusions remain in the original manifest. A1's separately committed files are deliberately left untouched.

Some historical replay/training commands require excluded `.pt`/`.npz` inputs and PyTorch/torchvision or the original cluster environment. The team lock currently covers the repository's existing checks, not every historical training environment. Those commands have not been claimed to run in a bare team checkout. Large artifacts remain in the local/previous storage locations described by each run's documentation; this import does not create or claim a new shared Kaggle dataset. Missing shared access to an artifact must be reported rather than substituting fabricated inputs.

## Verification

All imported working-tree files match the source SHA256 manifest. All 104 imported Python files parse. No historical experiment was rerun and the import is not a fresh scientific validation. Repository lint and tests are run before the PR update. Review `verification.json` and the root PR description for the final check outcomes.

## Future edits

Use the team checkout as the source for subsequent changes to these imported files. Keep small summaries beside their producing scripts; preserve original outcomes and add documented corrections. Submit changes through a PR. Do not copy the entire old workspace over the team tree, since that could overwrite later team edits.
