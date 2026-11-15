# Week 5 A4 second check of the toy outcomes

The toy replay uses main commit b8ad1a8 and the original Git blobs of B8's
readouts, B7's inclusion file and P4's superposition range. This avoids the
line-ending conversion that changes recorded file hashes in a Windows checkout.
The script extracts the pinned code into the chosen work directory, runs it and
compares its outputs with the committed outcome files and figure pixels.

    python scripts/exact/week5_a4/replay_toy.py --repo . --work PATH_TO_WORK

The three outcome files agree to within 2.22e-16. All eleven figures match
pixel for pixel in the checked plotting environment. Both weight measures
retain their registered scale-artifact classifications. The fitted raw and
rescaled count gaps remain about -0.72, versus -4.69 for stored count.

The scientific fields, input hashes and per-restart values are compared.
Execution commit metadata differs because the replay runs later.
The verifier reports a failure if figure pixels differ, which requires
inspection of the rendering environment. The numerical comparison is separate.

The saved verification report records the outcome errors and image comparisons.
The check of set (c)'s training records was reported separately. Its activation
measurement results are still pending, so the full A4 set (c) check remains open.
