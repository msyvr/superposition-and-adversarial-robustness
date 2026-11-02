# Teacher review: relevance, proof and stopping

Paper-critical gap addressed: prior CNNs were taught code coordinates. This test uses task labels and learns the code/head parameters. The code and protocol agree on two models, one initialization,80epochs, frozen calibration prediction and held-out evaluation. No restarts or checkpoint selection.

Proof: conditional Gaussian error identity is exact for an arbitrary frozen deterministic encoder and linear head with Gaussian noise added afterwards. It does not require additive feature coding. An empirical calibration average estimates test risk; it is not a theorem of calibration/test equality. Actual head norms are retained by independent verification, with float32 discrepancy explicitly recorded.

Controls: matching centered training signal energy makes this comparison interpretable but differs from toy dictionary energy. Shared/mono have five/two trained tasks and different detector families. This is a declared constrained-code comparison, not isolation of monosemanticity as a single cause. The mono encoder itself may encode additional concepts; its readout has the omission constraint. Unit heads alone do not certify semantic monosemanticity.

Results: calibration crossing and full curve pass. Training affine approximation crossing passes but full curve fails. No universal or exact-black-contour claim. Only one trained pair. High-noise asymptotics favor the mono constant outputs, so a reversal is partially structural and does not alone establish a novel general mechanism. Finite-noise prediction is the relevant test.

Stop: record this controlled result and its mixed additive transfer. Do not spend another round searching seeds, geometries or architectures to erase failure. This strengthens the controlled visual section but is not an ICML acceptance assessment or a completed natural-model transfer.
