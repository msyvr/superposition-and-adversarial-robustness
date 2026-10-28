# C3: effective feature count at layer4.1, three epsilon = 0 models

Autoencoder seeds (1001, 1002, 1003, 1004); reference norm 5.0065; 10,000 test images (seed 42, fingerprint a903dedb0eb5cfd3).

| Run | Training seed | Raw | Global rescale | Standardized |
| --- | --- | --- | --- | --- |
| 0 | 42 | 54.2 (52.6–56.0) | 54.0 (52.8–55.2) | 199.4 (192.4–206.7) |
| 1 | 43 | 54.9 (53.8–55.6) | 55.2 (54.2–55.9) | 199.8 (197.4–201.6) |
| 2 | 44 | 53.8 (53.1–55.6) | 53.6 (52.9–54.2) | 190.6 (187.6–193.5) |

Each cell: model count (lowest–highest of its four fits).
