# X2 final checkpoint handoff

All six additional set (b) runs, for seeds 45 and 46 at each of ε = 0.01,
0.02 and 0.03, finished at epoch 200. The final Slurm attempts completed
with exit 0:0 under the original IDs. Earlier preemptions are in
x2_final_scheduler.txt.

Find the models in algoverse-iua/week2-c1-checkpoints under
set_b/cifar10_resnet18/batch128/eps_{0.01,0.02,0.03}/run_{3,4}/model.pt.
The three verification records pin the Hub revisions and show that all
six finals match the epoch-200 checkpoint tensors, the saved histories
and full logs cover 200 epochs, and the model hashes match Hub LFS.
The later two verification batches used local downloads because the
cluster verifier runtime could not import Torch. The scheduler evidence
covers all six separately.

The A0 audit uses appended NCSA log start markers and retains 21 starts
with the pinned checkout and TF32 off. Thirteen first repeated epochs
have both logged copies. Three absolute training-loss differences exceed
the descriptive range of the two X2 seeds at the same epsilon and epoch:
0.01 run 3 at epoch 41 (+0.0081 versus 0.0068), 0.02 run 3 at epoch 31
(−0.0059 versus 0.0027), and 0.02 run 4 at epoch 31 (−0.0040 versus
0.0027). Each of these compares different GPU models. These are rounded
metrics and two-seed ranges. Historical Hub metadata revisions were
unavailable to this audit, so those cells are blank. The pinned Hub logs
and scheduler records provide independent evidence of final completion.

This handoff covers training. C1 measurement and the registered five-run
primary analysis are separate.

To regenerate the audit from the repository root, run:

```sh
python scripts/set_b/week4_a0/audit.py --logs scripts/set_b/week4_x2/x2_training_logs.json --metadata-history scripts/set_b/week4_x2/x2_metadata_history.json --jobs scripts/set_b/week4_x2/x2_jobs.json --out <output-directory>
```
