# Week 4 A6: focused literature check

Indranil · 2 November 2026 · for mentor review, before related-work drafting.
Scope: full reads of Elimadi v1 and Stevinson v1, including appendices; checks of
Stevinson's revised v2 methods, publication details and code release. This is not
a claim to have exhausted the literature or rerun either paper.

## Elimadi (2026): what the feature-dropping result establishes

[Why Does Robustness Reduce Superposition?, v1](https://arxiv.org/html/2608.22155v1)
studies a 100-input, 20-hidden tied ReLU reconstruction toy. It reports weight
energy, FPD, column-threshold storage and interference across four sparsities.
The stored threshold is 0.01, unlike our 0.5. Its labelled synthetic split uses
amplitudes 6.0 versus 0.2; it is not Ilyas's image dataset. The appendix includes
data-generation code, not a full training implementation.

**Assessment of the flagged claim:** feature dropping is an observed explanation
in this toy, not an established real-network causal mechanism. Our inference:
amplitude and assigned robustness differ together, so the experiment does not
isolate them. FPD and total energy are proportional at fixed width, not independent
confirmations. Section 3.5 also prints a hidden-by-hidden Gram matrix while
discussing input-feature interference; implementation verification is needed.
The paper does not perform our two-measure scale-control comparison. Retain the
dropping hypothesis and the stored-count readout; avoid claiming a universal
mechanism has already been proved. Locators: §§3.2–3.7, 5.1–5.3, Appendix A.

## Stevinson et al.: overlap and corrections to the proposal

[The 2025 v1](https://arxiv.org/html/2510.11709v1) studies sparse argmax
classification, interference-predicted attacks and transfer, bottlenecked CIFAR-10
ViTs/ResNet-18s, modular addition, and exploratory CLIP SAE readouts. Its proof
maximizes a linear pairwise margin under a norm bound; it is not a universal
multiclass robustness certificate. Orthogonal modular-addition features can
remain vulnerable, so superposition is not claimed necessary. The SAEs compare
clean/attacked/noisy inputs; these are not measurements of the effect of
adversarial training under matched activation scale.

**Corrections:** the proposal's interference claim is supported, but “code not
released” is outdated. The [public repository](https://github.com/Stevinson/adversarial-mechinterp)
exists. [v2, June 2026](https://arxiv.org/html/2510.11709v2) is titled
*Adversarial Vulnerability from Interference Between Features in Superposition*;
the [authors' project page](https://circle-group.github.io/research/AdversarialSuperposition/)
identifies ICML 2026. v2 expands the image experiments and refines the analysis.
Describe it as independent evidence, not a like-for-like replication of Gorton
and Lewis's reconstruction and adversarial-training experiments.
We should cite this version and label which results came from v1. The proposed
measurement dispute remains a different question; this distinction is not a
blanket novelty guarantee. Locators: v1 §§3–5 and Appendices B–F; v2 §§3–5.

## Constructed-dataset search and decision

Target: published **superposition measurements on models trained on Ilyas's
released robust_CIFAR/non_robust_CIFAR**, not papers that merely cite Ilyas or
use the word “superposition” for image blending. Exact-name and descriptive
searches, plus the two full reads and the originating
[dataset repository](https://github.com/MadryLab/constructed-datasets), did not
identify a direct match in the sources inspected. This is a bounded negative
search result, not proof that no such publication exists. Query/provenance log:
`scripts/exact/week4_a6/search_log.json`.

Keep set (c) as the registered secondary with its existing cut order. Do not call
it the first such measurement without further evidence. Neither these papers nor
the search establishes our eventual empirical result: the raw-versus-controlled
responses still have to be measured. The proposal's two flagged passages can be
resolved with the qualifications above; the shared Google document was not edited.
