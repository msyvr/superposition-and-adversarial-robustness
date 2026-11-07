# A8 three-run paper-form sensitivity

Use the committed dated protocol and the existing C1 dependencies on one GPU platform. Set HF_TOKEN privately or pass a token file. Choose a dedicated work directory and place caches and temporary files on the research disk.

    uv run --with torchvision --with nnsight --with huggingface_hub python scripts/exact/week4_a8_full/run.py --work PATH_TO_WORK

The runner reuses C1 model loading, attack generation, row sampling and count code. It pins the model and C1 metadata revision and reads C1's committed T4 rescale references. Model-level files allow completed work to resume with the same provenance. The output records 96 fits across 12 models and C4's count decision at the alternate penalty. Report it beside the registered C4 count row.
