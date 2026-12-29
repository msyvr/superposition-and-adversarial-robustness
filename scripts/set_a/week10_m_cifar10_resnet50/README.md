# Week 10 M: the CIFAR-10 ResNet-50s

The measurement that the December 22 section of `docs/prereg.md` registers (week 9 B0, part 1, #113). It covers MadryLab's four CIFAR-10 ResNet-50s (ℓ2 ε 0, 0.25, 0.5, 1.0), at layer4, on the 10,000 CIFAR-10 test images, with set (a)'s settings. These are the CIFAR-10 half of the task-complexity comparison.

- `measure.py` measures the four models and writes each result to Hugging Face under `set_a_c6/cifar10_resnet50/eps_<ε>/layer4/` as it finishes. A rerun skips finished files. It reuses `set_a_measure.py`'s statistics, accuracy and TopK loading (week 3 C6) and #101's pinned loader, and adds no measurement code of its own.
- `late_decline.py` is the TopK late-decline check on ε = 0 against ε = 1.0, run before the TopK reading. It reuses week 7 Z3's functions.
- `refit.py` runs only if `late_decline.py` calls for refits. It refits ε = 0 and ε = 1.0 for 150 epochs (both conditions, seeds 1001 and 1002, k = 16), with each fit's error at epochs 50 and 150, and checks every epoch-50 error against the original run. It writes `refit.{json,md}` to `--out-dir` after each fit, so it resumes after a disconnect.
- `measure.py --report` writes `cifar10_resnet50_layer4.{json,md,csv}`: the values, and each measure's R_P, R_G and Δ with their 95% t intervals and sides. The sign calls against set (a)'s ImageNet series follow the December 5 rule and are made separately.

What the code enforces:
- **The platform:** the GPU must be `NVIDIA A100-SXM4-40GB` and PyTorch must be `2.11.0+cu130`, with TF32 off. Otherwise the run stops before loading anything.
- **The checkpoints:** each one's size and SHA-256 must match `scripts/set_a/week9_cifar10_resnet50/checkpoints.json` before it is unpickled.
- **The loader check:** all four models' clean top-1 must lie within 1 point of the published value before any model is measured. Otherwise nothing is written.
- **The stage:** layer4 must give 10,000 × 2,048 × 16 activations, which is 160,000 rows. Both measures use all of them.
- **The report:** it refuses records from any other platform.

## On Colab

Use an A100 runtime and check that the GPU is the 40 GB card. Put the four `.pt` files (`cifar_nat.pt`, `cifar_l2_0_25.pt`, `cifar_l2_0_5.pt`, `cifar_l2_1_0.pt`) in one Drive folder. Set `HF_TOKEN` as a Colab secret: a token that can write to algoverse-iua.

```python
!pip install -q "torch==2.11.0" torchvision --index-url https://download.pytorch.org/whl/cu130
# Runtime > Restart session, then:
!git clone -q -b <branch> https://github.com/msyvr/superposition-and-adversarial-robustness.git /content/sar
!pip install -q huggingface_hub
import os
from google.colab import userdata, drive
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
drive.mount("/content/drive")
!cd /content/sar && python scripts/set_a/week10_m_cifar10_resnet50/measure.py --model-dir /content/drive/MyDrive/<folder>
!cd /content/sar && python scripts/set_a/week10_m_cifar10_resnet50/late_decline.py
# only if late_decline.md says to refit:
!cd /content/sar && python scripts/set_a/week10_m_cifar10_resnet50/refit.py --model-dir /content/drive/MyDrive/<folder> --out-dir /content/drive/MyDrive/<results folder> --commit <commit>
!cd /content/sar && python scripts/set_a/week10_m_cifar10_resnet50/measure.py --report
```

Commit `late_decline.{json,md}`, `refit.{json,md}` (if run) and `cifar10_resnet50_layer4.{json,md,csv}`.
