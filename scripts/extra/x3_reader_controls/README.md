# EXTRA X3 | Reader response to reduced dictionary overlap

**Exploratory extension, revised December 26, 2026.** On five CIFAR-10 networks, the norm-matched input M raised effective count by **4.49 percentage points** of the original reconstruction count relative to rotation R. The descriptive 95% t interval over five network means was **[2.81, 6.17]**. All 30 paired comparisons were positive. The raw contrast was +2.59 points with 28/30 positive pairs. Rotation alone had a pair SD of 1.90 points. These observations concern five specific backbones with shared training seed labels across strata.

## What was planned when

This entire extension was designed after the team's registered X3 result merged on December 14. It uses different comparisons and leaves that result intact. The [December 17 plan](plans/dec17_panel.md) included F versus reconstruction B and the additional displacement-matched rotation contrast F versus R. The [December 19 rank plan](plans/dec19_ranks.md) used the rotation comparison after pilot inspection. The [December 20 amendment](plans/dec20_amendment.md) explicitly designated 100(F − R)/B as primary for the amended panel. Letters in that expression denote counts. The team's original comparator was B. These dated local records document chronology. They have no independent prospective timestamp.

The [December 21 reader checks](plans/dec21_controls.md) were chosen after reading the raw panel. We emphasize the matched result here after seeing the controls. This is a reporting choice. The [ImageNet expectations](plans/dec21_imagenet.md) were also written locally after the earlier work, before the transfer fits.

## How to interpret the reader check

We split the input effect and reader interaction on December 23, after inspecting the fixed-reader results. Rows of the two-by-two comparison identify the fitted reader M or R. Columns identify its test input M or R. For example, MR measures the share of mass in the five largest atoms when the reader fitted on M sees R. Average MM − MR and RM − RR to estimate the input effect. Half their difference measures how strongly the input contrast changes with the reader.

Averaging over readers, the top-five share fell on all five networks (−1.99 to −0.16 points). The reader interaction was much larger (+10.47 to +26.76 points). Each reader concentrated more mass on its own fit input. The local requirement that both fixed readers show a decrease was unmet. The average input effect agrees with the proposed concentration direction, while the interaction prevents attributing the shift to input alone. These data leave the mechanism unresolved.

By the P5 scale–penalty identity, fitting F at penalty 0.1/c and cF at 0.1 targets the same reading. The +4.39-point penalty result checks that relationship. The two fitted counts agree within 0.4% at the level of network means. They supply one line of evidence.

## A separate case of complete orthogonalization

On one ImageNet ResNet-50 dictionary, all 1,803 active columns fit into 2,048 dimensions. F removes angular overlap entirely. The matched contrast was −51.84 points across two readers. On CIFAR-10 mean squared cosine fell by about 39% and overlap remained. The manipulation, representation, dataset, architecture and sampling all changed together. We cannot infer a dataset effect or a reversal under the same manipulation.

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

|Network|MM|MR|RM|RR|Input effect|Half interaction|
|---|---:|---:|---:|---:|---:|---:|
|1|40.424|15.792|14.562|42.959|-1.882|26.515|
|2|40.600|15.829|13.963|42.719|-1.992|26.764|
|3|20.365|9.888|10.950|21.750|-0.162|10.639|
|4|20.317|9.523|9.999|21.575|-0.391|11.185|
|5|18.771|8.856|9.432|20.462|-0.557|10.472|
|Mean|28.095|11.978|11.781|29.893|-0.997|17.115|

|Comparison|Network mean (pp)|95% t interval (5 networks)|Positive pairs|Minimum pair (pp)|
|---|---:|---:|---:|---:|
|Raw|+2.59|[+0.81, +4.38]|28/30|-0.9306|
|Norm matched|+4.49|[+2.81, +6.17]|30/30|+1.2449|

Rotation alone averaged +0.11 pp relative to B (pair SD 1.90 pp). Mean squared cosine fell by 39.2% on average across the CIFAR dictionaries.

## Active atoms and entropy in the CIFAR-10 readers

On December 28 we recovered the December 17 diagnostic from saved atom totals, with no new fits. Each row averages six fits within each network and then the five networks equally. An active reader atom has positive total activation. Entropy uses natural logarithms and the count pipeline's smoothing. Effective count is the exponential of entropy for each fit, so entropy is another expression of the same measurement.

| Input | Mean active reader atoms out of 2,048 | Mean entropy (nats) |
|---|---:|---:|
| Reconstruction B | 1576.10 | 4.81261 |
| Reduced overlap F | 1591.47 | 4.83897 |
| Rotation R | 1570.53 | 4.81351 |
| Norm matched M | 1607.50 | 4.85732 |
| Penalty control P | 1602.00 | 4.85634 |

The original rotation R0 and its refit R had identical effective counts in all 30 pairs. Replacing R with R0 leaves every count contrast unchanged. Counts recomputed from the archived totals agreed with all 150 saved counts to within 6e-13. The public counts recover entropy by taking logs. Verifying active support requires the private per-atom totals.

## Diagnostics recovered from the original archives

The December 20 and 21 runs recorded these checks. We omitted them from the first public report and recovered them from the pinned archives during review. Network 0 is a development check only. No new fits enter these summaries.

|Network|F vs B (pp)|R vs B (pp)|PR change (%)|Fixed log F/R|Refitted log F/R|Δ frequency|Δ amplitude|MB (%)|RB (%)|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|+3.205|+1.515|-0.80|+0.0974|+0.0163|-0.0555|-0.0490|26.438|25.333|
|2|+5.526|+0.897|-1.58|+0.1952|+0.0451|-0.1103|+0.0230|25.762|24.351|
|3|+2.313|-0.602|+2.60|-0.0600|+0.0289|+0.0045|-0.0878|12.135|14.171|
|4|+0.371|-0.457|+4.17|-0.0514|+0.0082|+0.0300|-0.1060|11.944|13.809|
|5|+2.077|-0.818|+6.98|+0.0287|+0.0288|+0.0183|-0.1256|10.415|13.809|
|Mean|+2.698|+0.107|+2.27|+0.0420|+0.0255|-0.0226|-0.0691|17.339|18.295|

F vs B averaged +2.70 pp (95% t interval over five networks [+0.36, +5.04]). 27/30 pairs were positive. The largest relative error after rotating the encoder was 1.07e-08 across all 18 sources.

PR rose on 9/15 sources. The fixed log contrast was positive on 9/15. At least one top-five member changed between M and R in 46/60 fixed-reader comparisons.

|Stratum|Contrast|Network mean (pp)|Network range (pp)|Positive networks|Positive pairs|
|---|---|---:|---:|---:|---:|
|Standard|F − B|+4.366|[+3.205, +5.526]|2/2|11/12|
|Standard|R − B|+1.206|[+0.897, +1.515]|2/2|8/12|
|Standard|F − R|+3.160|[+1.690, +4.630]|2/2|11/12|
|Adversarial|F − B|+1.587|[+0.371, +2.313]|3/3|16/18|
|Adversarial|R − B|-0.626|[-0.818, -0.457]|0/3|5/18|
|Adversarial|F − R|+2.213|[+0.827, +2.915]|3/3|17/18|

[All 30 paired changes](paired_changes.csv) use the same reconstruction denominator B. The F versus B column addresses the December 17 plan using the amended frame. The F versus R contrast remains the December 20 primary comparison. Network ranges summarize the six-pair mean for each backbone.

**Covariance and orientation.** PR is the participation ratio of the centered covariance C across 160,000 activation rows, tr(C)² / tr(C²). We average 100 × (PR(F)/PR(B) − 1) within a network. A larger PR means the variance is spread more evenly across directions. PR fell on all six standard sources and rose on all nine adversarial sources. Mean count rose in every network. This pattern is inconsistent with an increase in PR being necessary for the mean count rise in this panel. Rotation preserves PR, and scalar matching does too. F changes the spectrum along with angular overlap, so the comparison cannot isolate either effect.

The fixed column compares the same source encoder, including bias, on F and R using the natural log ratio of effective counts. The refitted column averages the two raw reader log ratios for each source. Networks 3 and 4 switch sign. Rotating the encoder along with R recovered the count on B within the planned relative tolerance of 0.0001. This checks the orientation operation. Replacing the encoder also changes the fit and initialization, so this contrast cannot identify the cause.

**Mass in the top five.** On each native fit we rank atoms by mass. Within the top five and the remaining atoms, mass equals the number of positive events times the mean amplitude per event. The two Δ columns compare MM minus RR on natural log head-to-rest ratios. Their sum gives the change in the log mass ratio. Frequency fell relative to the rest on both standard networks. On all three adversarial networks the frequency term rose, but the amplitude term fell by more. Different fits do not identify corresponding atoms. MB and RB are the two readers’ top-five shares on B scaled to the mean row norm of R. Membership changes above compare the same reader on M and R.

[diagnostics.json](diagnostics.json) includes each source’s mean row norms, centered PRs, fixed counts and rotation check, plus the M and R reader cells on M, R and norm-matched B. Each cell gives count, share and the two log terms. Run `python scripts/extra/x3_reader_controls/diagnostics.py` to check the pinned summaries and tables. With the private archives, append `--archives verified.tgz records.tgz` to regenerate the JSON on stdout. This checks all 180 M/R reader cells from atom totals and event counts. The source summaries are saved measurements and cannot be independently reconstructed from the public scalars alone.

## Construction and reader code

[reader.py](reader.py) contains the source fit, matched rotation and reader implementations. [minfp.py](minfp.py) implements F, including a certificate for the prescribed column lengths, residual tightness and frame potential. The existing repository modules `iuha.x3` and `iuha.measures.count` match the study copies. [origin.sha256](origin.sha256) lists the original local file hashes. The public scripts consolidate the mathematical and training operations into a single entry point. They omit cluster paths, job scheduling and private model and activation files. They are a portable adaptation, not byte-for-byte copies of the launch environment.

For a pinned activation tensor, run from the repo root with its src on PYTHONPATH and the recorded GPU runtime. For example, `python scripts/extra/x3_reader_controls/reader.py clean.pt result.json --network 1 --source 1003 --state source_1003.pt`. Omitting the state fits the source. Networks 1–5 use CIFAR-10 layer4.1 tensors with 16 positions. Index 6 uses the single ImageNet layer4 case with 16 of 49 positions drawn without replacement per image using Torch CPU seed 20261221. Both have 10,000 images. Only the latter uses 8,192 reader atoms. The column-length certificate applies to F before the global rescale. The offline tests exercise the geometry and reader arithmetic on CPU fixtures. For the network 1, source 1003 example, run `python scripts/extra/x3_reader_controls/compare_reader.py result.json` afterward. The comparator reports exact equality and absolute differences separately for five counts and four top-five shares for each seed. The planned absolute tolerances are 1e−7 in count units and 1e−9 in share fractions. A table replay alone cannot test these fits.

The new [geometry summaries](geometry.json) export per-source certificate values from the existing archive. CIFAR displacement differences were below 1e−10 and the rotation preserved the Gram matrix within 1e−10. The ImageNet run enforced those checks in code without saving separate residuals. The public replay checks saved summaries against the scalar identities and tolerances. Independent reconstruction from weights requires the original tensors.

## GPU reproduction on one saved source

On December 24, 2026, NCSA job 13431880 ran the public `reader.py` and `minfp.py` from commit `2393461` on CIFAR-10 network 1 with the saved source 1003, using the command above. The runtime checks required an A100 80GB PCIe, Torch 2.6.0+cu124 and torchvision 0.21.0+cu124 with TF32 off. Both readers were trained again. **All 18 values matched exactly** against `readings.json`. Maximum absolute differences were zero for both the ten counts and the eight top-five fractions.

| Reader seed | B | F | R | M | P | MM | MR | RM | RR |
|---|---|---|---|---|---|---|---|---|---|
| 1001 | 38.299337 | 40.462515 | 38.929533 | 40.411168 | 40.811703 | 0.414985 | 0.175389 | 0.154719 | 0.434010 |
| 1002 | 39.574853 | 40.256961 | 40.101509 | 40.883959 | 40.219019 | 0.414380 | 0.165660 | 0.152770 | 0.430212 |

The last four columns are fractions. [Full-precision comparisons](gpu_check.json) include the source file digests, the two sets of values, the pre-run comparison plan and the digest of the private GPU output. The comparator was added after the original reader release. This check covers one network and dictionary. It reuses the saved input and source state and does not verify a new source fit, the other dictionaries or transfer to ImageNet. The public record excludes input tensors, model states and per-atom arrays.

## Offline replay


Run `python scripts/extra/x3_reader_controls/replay.py` from the repository root. Python's standard library suffices. The script checks the pinned scalar file, identities and grids, then recomputes the tables and checks them against this document. The two control comparisons and transfer test do not establish a causal effect of overlap, and the network sample does not support a population-level estimate.

`readings.json` holds the per-pair counts, top-five shares, geometry summaries and provenance hashes. Counts and shares for the control and transfer readers were checked against archived atom totals before export. The replay starts from the scalar readouts. It does not repeat GPU training, recover the underlying atom totals, verify the private archives independently, or reproduce the geometry from weights. This review packet omits model weights, activations, cluster files and the original team's X3 data.
