# Week 9 B1: second check of the known-geometry numbers

235 of 235 checks pass. Each value is recomputed with this script's own code and compared with the committed one.

Trained toy checkpoint: s29_r01.npz (SHA-256 65293342321b…, as registered).

| what is checked | checks | pass | largest difference |
| --- | --- | --- | --- |
| pentagon readouts | 24 | 24 | 1.67e-16 |
| pentagon risk | 17 | 17 | 2.22e-16 |
| pentagon features | 12 | 12 | 0 |
| figure 1 exact rows | 27 | 27 | 1.67e-16 |
| pentagon code | 2 | 2 | 1.78e-15 |
| risk scale identity | 6 | 6 | 0 |
| figure 1 fits | 48 | 48 | 1.42e-14 |
| fit facts | 8 | 8 | 0 |
| toy readouts | 27 | 27 | 1.21e-12 |
| toy noise level | 1 | 1 | 0.000394 |
| toy features | 12 | 12 | 1.14e-09 |
| toy figure 1 exact rows | 27 | 27 | 2.08e-17 |
| toy risk (the registered draws) | 12 | 12 | 0 |
| toy risk (independent Monte Carlo) | 12 | 12 | 0.0354 |

Not checked:

- The rotated toy code's weights are not committed, so its readouts are checked against the values a tight frame with the base's column norms must have, and its risk row is not checked.
- The trained toy's risks are replayed on the registered draws, and run again with another seed. The second run agrees within sampling error only (5 combined standard errors); its twelve comparisons share one set of draws, so they are close to one comparison. Both runs set the noise from the registered base mean code norm, which is checked by an estimate, not recomputed from week 2 B1's inputs.
- The 80 autoencoder fits are not refitted: figure 1's fitted rows are recomputed from the fit records.
