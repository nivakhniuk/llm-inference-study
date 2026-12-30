# LLM Inference Study

A learning project investigating inference on a single NVIDIA RTX A4500 (20 GB VRAM), using Qwen3.5-4B as the reference model. The study aims to compare serving engines, quantization and runtime settings against latency, throughput, memory usage and output quality.

## Repository structure

| Path | Purpose |
| --- | --- |
| `scripts/smoke_tests/` | Small tests to verify that each engine and GPU environment works. |
| `scripts/benchmarks/` | Reproducible experiments, starting with memory budget validation. |
| `scripts/analysis/` | Analysis and plotting of benchmark results. |
| `configs/` | Model and experimental configurations. |
| `requirements/` | Dependency versions and environment snapshots for each engine. |
| `results/summary/` | Reviewed, reasonably small result tables and plots. |
| `docs/` | Experiment notes, hypotheses and methodological decisions. |
| `tests/` | Tests of analysis and benchmark utilities. |

## Reference model

- Model: `Qwen/Qwen3.5-4B`
- Checkpoint revision: `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Baseline: Hugging Face Transformers, BF16, text-only inference on one GPU.

Check the GPU process list before running a benchmark on the shared university server. Record the actual versions and settings for every experiment rather than assuming the infrastructure is unchanged.

## Development workflow

1. Pull the latest commits before modifying scripts.
2. Write or revise code on the personal computer (or GitHub), review the diff, and commit and push changes.
3. Pull the latest code on the university server and run the experiment in the appropriate engine environment.
4. Commit reviewed small results and experiment notes, then pull them on the personal computer.

Use `git pull --ff-only` when the working tree is clean to avoid accidental merge commits. Do not commit credentials, model checkpoints, virtual environments, caches or large raw outputs.

This repository is intentionally a scaffold: benchmark implementations and conclusions will be developed as part of the learning project.
