# Independently checked claims

| Claim | Committed result | Replay script | Checker | Status |
| --- | --- | --- | --- | --- |
| B9's FPD and squared-dot interference each satisfy the registered toy scale-artifact rule. | `scripts/toy/week3_b9/outcome_fpd.json` and `outcome_interference.json` at b8ad1a8 | `scripts/exact/week5_a4/replay_toy.py` | Indranil, assisted by a coding agent | Scientific fields reproduce within 3.47e-18. |
| B9's raw and rescaled count gaps are about -0.72, versus -4.69 for stored count. | `scripts/toy/week3_b9/outcome_count.json` at b8ad1a8 | `scripts/exact/week5_a4/replay_toy.py` | Indranil, assisted by a coding agent | Scientific fields reproduce within 2.22e-16. |
| B9's eleven figures regenerate pixel for pixel from the saved readouts with the committed code. | `scripts/toy/week3_b9/figures/` at b8ad1a8 | `scripts/exact/week5_a4/replay_toy.py` | Indranil, assisted by a coding agent | All eleven replayed images match pixel for pixel in the checked plotting environment. |

These three rows report a replay of B9's code from its committed inputs. They check that the saved outputs follow from that code and those inputs; they do not independently validate the measure definitions or plotting logic.

The saved replay report is `scripts/exact/week5_a4/verification.json`. These checks reuse saved readouts and run no new fits. Set (c)'s measurement-result check follows its owner's committed results.

## Set (c): arithmetic and saved-source check

| Claim | Source | Check | Checker | Scope |
| --- | --- | --- | --- | --- |
| PR75's model-level contrasts, Welch intervals, norm ratio and readout summaries recompute from its saved values. | PR75 at d4d7bbe, `scripts/set_c/week5_b3/` | `scripts/exact/week5_a4_set_c/verify.py` and `verification.json` | Indranil, assisted by a coding agent | Independent interval arithmetic; 72 fields agree within 5.684e-14. Thirty pinned Hub count/TopK records match the CSV. This does not establish convergence of the unstable non-robust k=16 fits. |
