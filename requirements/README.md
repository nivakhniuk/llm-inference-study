# Environment records

Each inference engine should have its own environment. Record the Python version, PyTorch/CUDA build, and pinned package versions used for the experiments. Keep environment folders and package caches outside the repository. When restoring the Transformers baseline, install its CUDA-compatible PyTorch wheel using the appropriate index before reinstalling the remaining pinned dependencies.
