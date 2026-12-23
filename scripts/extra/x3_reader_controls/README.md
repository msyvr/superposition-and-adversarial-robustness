# EXTRA X3 | Count after reducing dictionary overlap

**Exploratory review, December 22, 2026.** This is a separate extension. It changes neither the team's registered X3 result nor its analysis. The question is whether a count increase survives two controls on other dictionaries, and whether it transfers to a different representation.

The count rose relative to a matched rotation on average for each of five CIFAR-10 networks. Equalizing mean row norms preserved that result. A simple explanation in terms of the input alone failed the fixed-reader check. On the single ImageNet dictionary, both readers gave a large change **in the opposite direction**.

## What changed

We kept the source codes and decoder column lengths fixed. B denotes the original reconstruction. F replaces the decoder by a minimum-frame-potential construction with the prescribed column lengths. R rotates the original decoder, matching the displacement while preserving its pairwise angles. We checked that the realized mean squared cosine fell under F. Minimizing frame potential with unequal lengths does not imply that unweighted mean squared cosine is minimized.

The original exact tight-frame panel could not be completed. Network 0 was for development and is excluded. Network 1 had finished before the December 20 amendment. Networks 2–5 had stopped on their first source before fitting readers. When a long column precluded a tight solution, the revised construction assigned it a separate direction and made the remaining columns tight in the orthogonal complement. The table also reports networks 2–5 separately. We had seen the raw CIFAR results before designing the December 21 scale and reader checks. These were local plans outside the shared preregistration.

## How to read the contrasts

- A reader is the autoencoder fitted to measure effective count. Let c be the mean row norm of R divided by that of F. M fits on cF with penalty 0.1. P fits on F with penalty 0.1/c. The original and repeated R counts agree exactly. For each arm A, the count contrast is 100 × (count(A) − count(R)) / count(B). These are percentage points relative to B, not percentage changes relative to R.
- Each CIFAR-10 ResNet-18 (clean layer4.1 features, 512 channels, 16 positions per image) has three source seeds (1003–1005) and two reader seeds (1001–1002). Average the six paired contrasts within each network, then weight networks equally. The 30 pairs share five backbones. The two standard models use training seeds 43 and 44, and the three adversarial models (ε = 0.03) use 42–44. Reader fits used 10,000 rows and evaluation used 160,000.
- The last three CIFAR columns give changes in the share of activation mass carried by the five highest-mass atoms, in percentage points. In the record, the first letter identifies the fitted reader and the second its input. Native uses MM − RR, fixed M uses MM − MR and fixed R uses RM − RR. Each evaluation ranks its atoms separately. Input orientation and reader adaptation can both matter.
- The ImageNet test used one clean ResNet-50, one source seed (1003), and two reader seeds. The top-five comparison there is F minus R on native fits. The predictions were positive raw and norm-matched count contrasts and a lower raw top-five share. All three directions failed. The active columns fit in mutually orthogonal directions. Dataset, architecture, width, sampling and source all changed together, so this case cannot isolate the reason for the reversal.

### Earlier raw checks and the penalty sensitivity

For the original raw comparison, D is the mean log count ratio F/R. U is the remaining gap after replacing the relative shares in the leading ranks of F with the corresponding R profile, preserving F’s total mass in those ranks. The main cutoff was 16. The local plan also specified 5, 10 and 32. Trim is the mean absolute change in the gap after truncating both profiles to the smaller positive support, padding with zeros and renormalizing. These are accounting checks on sorted shares. They do not align latent identities.

The three raw checks require (1) positive D with U16 below half of D, (2) lower raw top-five share and (3) positive D with Trim below 1% of D. Each required all five networks. The first failed on network 2. M/P reports 100 × (mean count M / mean count P − 1) for each network. The original 5% tolerance is descriptive and does not establish equivalence. Raw share and profile diagnostics come from saved scalar summaries.

## Saved results

|CIFAR-10 network|Raw|Matched|Penalty|Native top five|Fixed M|Fixed R|
|---|---:|---:|---:|---:|---:|---:|
|1 (standard)|+1.690|+3.427|+3.036|-2.534|+24.633|-28.397|
|2 (standard)|+4.630|+5.715|+5.617|-2.119|+24.771|-28.756|
|3 (adversarial)|+2.915|+4.800|+4.835|-1.385|+10.477|-10.800|
|4 (adversarial)|+0.827|+2.755|+2.881|-1.258|+10.794|-11.576|
|5 (adversarial)|+2.895|+5.742|+5.579|-1.690|+9.915|-11.029|
|Standard|+3.160|+4.571|+4.327|-2.327|+24.702|-28.576|
|Adversarial|+2.213|+4.432|+4.432|-1.445|+10.395|-11.135|
|All five|+2.591|+4.488|+4.390|-1.797|+16.118|-18.112|
|Networks 2–5|+2.817|+4.753|+4.728|-1.613|+13.989|-15.540|

Positive CIFAR-10 pairs out of 30 were 28 raw, 30 matched and 30 with the penalty control. 9/15 dictionaries required isolated columns. Both fixed readers showed a lower top-five share on 0/5 networks.

|Network|D|U5|U10|U16|U32|Raw top five|Trim|M/P (%)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|1|+0.016331|-0.001723|-0.015790|+0.005815|+0.010634|-2.3493|0.0000096|+0.388|
|2|+0.045058|+0.034606|+0.027821|+0.023242|+0.016720|-1.9934|0.0000157|+0.098|
|3|+0.028924|+0.017579|+0.008654|+0.004938|-0.000122|-1.1774|0.0000015|-0.034|
|4|+0.008209|-0.002282|-0.009952|-0.015947|-0.021125|-1.0205|0.0000029|-0.122|
|5|+0.028783|+0.013500|+0.003110|-0.002389|-0.006629|-1.3667|0.0000039|+0.154|

Networks meeting the three raw checks in order were 4/5, 5/5 and 5/5.

|ImageNet reader|Raw|Matched|Raw top five|
|---|---:|---:|---:|
|1001|-52.006|-52.025|+1.262|
|1002|-51.260|-51.652|+1.135|
|Mean|-51.633|-51.839|+1.198|

ImageNet had 1,803 active columns in 2,048 dimensions. Mean squared cosine changed from 0.000484 to 0.000000.

## Offline replay

Run `python scripts/extra/x3_reader_controls/replay.py` from the repository root. Python's standard library suffices. The script checks the pinned scalar file, identities and grids, then recomputes the tables and checks them against this document. The two control comparisons and transfer test do not establish a causal effect of overlap, and the network sample does not support a population-level estimate.

`readings.json` holds the per-pair counts, top-five shares, geometry summaries and provenance hashes. Counts and shares for the control and transfer readers were checked against archived atom totals before export. The replay starts from the scalar readouts. It does not repeat GPU training, recover the underlying atom totals, verify the private archives independently, or reproduce the geometry from weights. This review packet omits model weights, activations, cluster files and the original team's X3 data.
