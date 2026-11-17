# Week 5 A7: verified NCSA baseline seeds 45 and 46

Both controls are independently verified at epoch 200. Their final model tensors equal their epoch 200 checkpoint tensors; histories and uploaded logs cover all 200 epochs; checkpoint, final model, history and metadata hashes match the pinned Hub revision in `final_verification.json`.

Finals in `algoverse-iua/week2-c1-checkpoints`:

- `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_3/model.pt` — seed 45, job 12338668.
- `set_b_ncsa_controls/cifar10_resnet18/batch128/eps_0.0/run_4/model.pt` — seed 46, job 12338669.

The original jobs 12312476/12312479 failed during imports before any training epoch. Failure logs were preserved on scratch. Isolated-runtime repairs to typing-extensions 4.15.0 and NumPy 2.1.3 resolved those imports; the training kit remained at 485a936 with Torch 2.6.0+cu124, batch 128, TF32 off and the approved recipe. The replacement IDs above refer to the same assigned controls, not extra models.

Seed 45 ran on H100. Seed 46 ran epochs 1–199 on H200, was preempted, and resumed the epoch 190 checkpoint on Quadro RTX 6000, repeating 191–199 before finishing 200. The first repeated completed epoch is 191. Its logged losses, learning rate and accuracies agree at printed precision. This is not bitwise-equivalence evidence. The peer ranges are descriptive, not a pass threshold.

`python scripts/set_b/week5_a7_x2_handoff/audit.py` replays `resume_audit.json` from the committed logs. `verify_remote_finals.sh` is the actual independent remote tensor/hash/history/configuration/scheduler verifier used for the finals. It requires access to the assigned scratch directory and reads the existing private token file without printing it. The offline replay does not reload weights or independently establish final-model hashes; that evidence is the dated remote-verification record.

All five baseline logs are inputs for the descriptive peer ranges. Model weights remain on the Hub. Ashlesha's five-run matched-baseline measurements are the next task; this handoff does not claim they are complete.
