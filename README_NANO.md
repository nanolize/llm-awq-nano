<p>
  <img src="figures/overview.png" alt="AWQ overview" width="520" />
</p>

# llm-awq-nano

[![nanolized by nanolize](https://img.shields.io/badge/nanolized_by-nanolize-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/)
[![Upstream](https://img.shields.io/badge/upstream-mit--han--lab%2Fllm--awq%40d6e797a4-050607?style=flat&labelColor=16181B)](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61)
[![Source Tokens](https://img.shields.io/badge/source_tokens-%E2%88%9250.1%25-76B900?style=flat&labelColor=050607)](#2-size--scope-breakdown)
[![Behavior Checks](https://img.shields.io/badge/behavior_checks-35%2F35_pass-76B900?style=flat&labelColor=050607)](#3-verification--benchmarks)
[![License](https://img.shields.io/badge/license-MIT-4C7614?style=flat&labelColor=050607)](LICENSE)
[![Verification Demo](https://img.shields.io/badge/demo-verification_report-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/results/llm-awq/)

A [*nanolize*](https://nvlabs.github.io/nanolize/) rewrite of [`mit-han-lab/llm-awq`](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61) at commit `d6e797a4` — **50.1% fewer source tokens** (**−49.8%** across rewritten source & config; Python lines cut **−59.1%** from `16,857 → 6,890`), keeping all **9 / 9 capabilities** (with all `41` CUDA extension files preserved verbatim), passing all **35 / 35 frozen behavior checks**, **2 / 2 GPU delivery checks**, **3 / 3 installation checks**, and all **12 / 12 RTX 5090 performance criteria**.

> Size and verification results refer to the evaluated snapshot (`82e6f023`). The public copy now accepts local model paths for the InternVL and NVILA benchmarks and the NVILA media tests.

> The original upstream README is preserved in [`README.md`](README.md). To inspect the exact rewrite diff against the upstream snapshot, run `git diff b1e06aee 82e6f023` (the upstream snapshot and the rewrite, the first two commits of this repository).

---

## 1. Nanolization Summary

| Field | Value |
|---|---|
| **Upstream Repository** | [`mit-han-lab/llm-awq`](https://github.com/mit-han-lab/llm-awq) |
| **Base Commit** | [`d6e797a42b9ef7778de8ee2352116e0f48a78d61`](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61) (`d6e797a4`) |
| **License** | MIT License ([`LICENSE`](LICENSE)) |
| **Domain / Language** | Activation-aware Weight Quantization (INT3/INT4) & TinyChat · Python + CUDA/C++ |
| **Scope** | `all` — **9 / 9** capabilities retained (`8` rewritten & verified, `1` `cuda` extension kept verbatim; `0` dropped) |
| **Rewritten Code Size** | `136,902 → 68,728` tokens (**−49.8%**, 50.20% retained; **−50.1%** pure source tokens) · Python `16,857 → 6,890` lines (**−59.1%**) |
| **Kept Verbatim** | `93` files · `391,757` tokens (`41` CUDA extension/build files `106,085` tokens + `52` assets/configs/benchmarks) |
| **Whole Repository Size** | `528,659 → 460,485` tokens (**−12.9%**, 87.10% retained; all code lines `26,816 → 16,600`, **−38.1%**) |
| **Behavior Checks** | **35 / 35 passed** (`9` original + `15` designed tests + `5` scenario files with `13` cases; `28` test files under `tests/`) + **2 / 2 GPU delivery checks** |
| **Installation Checks** | **3 / 3 passed** (standalone build, install, import) |
| **Performance Criteria** | **12 / 12 passed** on RTX 5090 (within 20% tolerance across Llama-2-7B W4A16 & NVILA-Lite-2B image/video workloads) |
| **Rewrite cost and wall time** | `$67.15` · `3h 19min` |
| **Interactive Demo** | [nvlabs.github.io/nanolize/results/llm-awq/](https://nvlabs.github.io/nanolize/results/llm-awq/) |

---

## 2. Size & Scope Breakdown

Measured across source, configuration, and preserved repository files (excluding tests; tiktoken `cl100k_base`):

| Category | Files | Lines (Orig → Nano) | Tokens (Orig → Nano) | Token Change |
|---|---:|---:|---:|---:|
| **Rewritten source & config** (`awq/`, `tinychat/`, scripts) | — | Python 16,857 → 6,890 | 136,902 → 68,728 | **−49.8%** *(−50.1% source-only)* |
| **Kept verbatim** (`41` CUDA files + `52` assets/configs) | 93 | — | 391,757 → 391,757 | 0.0% |
| **Total measured repository** | — | All code 26,816 → 16,600 | 528,659 → 460,485 | **−12.9%** |

**What was kept verbatim (`93` files, `391,757` tokens):**
- **CUDA extension (`41` files, `106,085` tokens)**: `awq/kernels/csrc/` (4-bit GEMM/GEMV, attention, LayerNorm, RoPE, 8-bit kernels, pybind bindings, and CUDA build setup), kept byte-identical under `carry=auto` / `untested=keep` because fault-injection checks could not distinguish CUDA kernel changes with the extension switched off.
- **Original assets, documentation, and benchmark entries (`52` files, `285,672` tokens)**.

---

## 3. Verification & Benchmarks

### 3.1 Run Verification Summary (RTX 5090)

| Verification Track | Result | Notes |
|---|---|---|
| **Frozen behavior checks** | **35 / 35 pass** | The published version passed all 35 groups (`9/9` original + `15` designed test files + `5` scenario files with `13` cases) |
| **GPU delivery checks** | **2 / 2 pass** | NVILA interactive image Q&A and peak GPU memory delivery checks |
| **Installation checks** | **3 / 3 pass** | Builds, installs, and imports cleanly in an isolated environment |
| **Performance criteria** | **12 / 12 pass** | All 12 RTX 5090 latency/throughput/memory metrics within 20% tolerance |

### 3.2 Post-Delivery Equivalence (NVIDIA H100)

- **Bit-identical quantization (`15 / 15` runs across 6 models)**: Running `--run_awq`, `--load_awq`, `--dump_quant`, and `--load_quant` produces identical WikiText-2 perplexities to the last printed digit and **identical SHA-256 4-bit checkpoints** across `DeepSeek-R1-Distill-Llama-8B` (`739 / 739` tensors, `5,541 MiB`), `OPT-1.3B` (`677 / 677` tensors), `Qwen2.5-1.5B-Instruct` (`731 / 731` tensors), `VILA-1.5-3B`, `NVILA-Lite-2B`, and `NVILA-8B` across 3-bit/4-bit and group sizes 32/64/128.
- **Word-for-word TinyChat outputs (`12 / 12` variants)**: Identical greedy generation across Llama-2/3 8B, Qwen2.5-1.5B, NVILA-Lite-2B, and NVILA-8B image/video tasks.

### 3.3 RTX 5090 Speed & Memory Benchmarks

Measured on a single RTX 5090 (`Python 3.10`, `PyTorch 2.7.1+cu128`, `CUDA 12.8`, `Transformers 4.46.0`, `sm_120`; median of 3 runs per command; `Llama-2-7B` W4A16 with FlashAttention and `NVILA-Lite-2B`):

| Workload | Metric | Original | Nano (Cand. 5) | Delta |
|---|---|---:|---:|---:|
| Short text (128-tok ctx) | Time to first token (ms) | 11.84 | 11.71 | **−1.1%** |
| Short text (128-tok ctx) | Decode throughput (tok/s) | 242.25 | 242.56 | **+0.1%** |
| Short text (128-tok ctx) | Peak allocated memory (bytes) | 6,683,238,400 | 6,684,286,976 | +0.02% |
| Cached prefill (512+16 tok) | Time to first token (ms) | 7.05 | 7.11 | +0.9% |
| NVILA image Q&A | End-to-end time (s) | 12.672 | 12.533 | **−1.1%** |
| NVILA image Q&A | Vision encoder (ms) | 46.33 | 45.72 | **−1.3%** |
| NVILA image Q&A | Time to first token (ms) | 18.797 | 18.675 | **−0.6%** |
| NVILA image Q&A | Decode throughput (tok/s) | 270.22 | 270.15 | −0.03% |
| NVILA video caption | End-to-end time (s) | 12.799 | 12.506 | **−2.3%** |
| NVILA video caption | Vision encoder (ms) | 34.50 | 34.21 | **−0.8%** |
| NVILA video caption | Time to first token (ms) | 15.224 | 15.200 | **−0.2%** |
| NVILA video caption | Decode throughput (tok/s) | 309.19 | 281.42 | −9.0% |

---

## 4. Verification Scope & Known Gaps

*nanolize* reports verification outcomes and boundaries explicitly rather than claiming complete equivalence:

- **Verification environment**: Single NVIDIA RTX 5090 (`sm_120`), `Python 3.10`, `PyTorch 2.7.1+cu128`, `CUDA 12.8`, `Transformers 4.46.0` (plus post-delivery quantization & chat verification on NVIDIA H100). Model weights are stored locally and not bundled in this repository; `tests/nanolize_contracts/local_chat_8fcd58e7/test_nvila_media_tasks.py` points its `MODEL` constant to a local `NVILA-Lite-2B` path.
- **Kept CUDA extension**: The `cuda` capability (`41` files) was preserved byte-for-byte without rewrite.
- **Static path / symbol differences**: Static inventory noted `8` selected files and `7` internal module paths consolidated/relocated and `10` unused public names omitted; all declared contract names are present.
- **Advisory size target**: Rewritten tokens (`68,728`) finished within `277` tokens of the 50% advisory target (`68,451`; `−49.80%` rewritten source & config, `−50.1%` source-only).

---

## 5. Quick Start

### Installation

Requires Python 3.10+, PyTorch with CUDA, and NVCC (for building `awq/kernels`).

```bash
git clone https://github.com/nanolize/llm-awq-nano.git
cd llm-awq-nano

# Install Python package
python -m pip install -e .

# Build the preserved CUDA kernels
(cd awq/kernels && python setup.py install)
```

### Basic Usage

```bash
# Run AWQ search and dump 4-bit quantized weights
python -m awq.entry --model_path /path/to/model   --w_bit 4 --q_group_size 128   --run_awq --dump_awq awq_cache/model-w4-g128.pt

# Evaluate quantized model on WikiText-2
python -m awq.entry --model_path /path/to/model   --tasks wikitext --w_bit 4 --q_group_size 128   --load_awq awq_cache/model-w4-g128.pt --q_backend fake
```

The TinyChat InternVL and NVILA benchmarks take a model directory via `--model-path`.

### Running Tests

For the NVILA media tests, place the NVILA-Lite-2B checkpoint in `assets/NVILA-Lite-2B/`
at the repository root or point `NVILA_MODEL_PATH` to its local directory.

```bash
# Run frozen nanolize contract tests (CPU/GPU tests depending on hardware)
python -m pytest tests/nanolize_contracts
```

---

## 6. Repository Layout & Differences from Upstream

### Layout

- `awq/` — Rewritten AWQ quantizer, entrypoints, evaluation, and utilities (`awq/evaluation.py`, `awq/utils/int4.py`, `awq/quantize/`, `awq/utils/`) plus verbatim `awq/kernels/` CUDA extension
- `tinychat/` — Rewritten TinyChat inference runtime, fused modules, model definitions, serving controller/worker/web UI, benchmarks, and shared helpers (`tinychat/chat_runtime.py`, `tinychat/models/attention.py`, `tinychat/models/vision_inputs.py`, `tinychat/serve/worker_options.py`)
- `scripts/` & `examples/` — Quantization & demo scripts (incl. `scripts/checkpoint_recipe.sh`)
- `figures/` — Architecture diagrams and demo media
- `tests/` — `28` frozen contract, scenario, and regression test files (`tests/nanolize_contracts/`, etc.)

### Key Differences from Upstream (`d6e797a4`)

- **Shared helpers & deduplication**: Repeated boilerplate across the five TinyChat demo programs, vision inputs, attention modules, INT4 packing, and worker options was factored into clean shared modules (`awq/evaluation.py`, `awq/utils/int4.py`, `tinychat/chat_runtime.py`, `tinychat/models/attention.py`, `tinychat/models/vision_inputs.py`, `tinychat/serve/worker_options.py`), cutting Python source lines by **59.1%** (`16,857 → 6,890`).
- **CUDA kernels untouched**: All `41` files in `awq/kernels/csrc/` remain byte-identical to upstream `d6e797a4`.
- **Preserved documentation**: Upstream [`README.md`](README.md) is kept at the repository root with a top notice linking here, and [`LICENSE`](LICENSE) is preserved verbatim.
- **Inspecting exact changes**: Commit 1 (`b1e06aee`) is the unmodified upstream snapshot at `d6e797a4`; Commit 2 (`82e6f023`) applies the nanolized rewrite and documentation.

---

## 7. About *nanolize*, License & Citation

[*nanolize*](https://nvlabs.github.io/nanolize/) rewrites a repository from scratch into a nano one — cutting code tokens while preserving selected behaviors under frozen verification.

- **Project Page**: [nvlabs.github.io/nanolize/](https://nvlabs.github.io/nanolize/)
- **Documentation**: [ggeeyyi.github.io/nanolize-docs/](https://ggeeyyi.github.io/nanolize-docs/)
- **Organization**: [github.com/nanolize](https://github.com/nanolize)

### License & Attribution

This repository is a derivative work of [AWQ (`mit-han-lab/llm-awq`)](https://github.com/mit-han-lab/llm-awq) and remains licensed under the **MIT License** (see [`LICENSE`](LICENSE)). All original copyrights belong to MIT HAN Lab and the AWQ authors.

### Citation

If you use this codebase, please cite the original **AWQ** paper (and optionally ***nanolize***):

```bibtex
@inproceedings{lin2023awq,
  title     = {AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration},
  author    = {Lin, Ji and Tang, Jiaming and Tang, Haotian and Yang, Shang and Chen, Wei-Ming and Wang, Wei-Chen and Xiao, Guangxuan and Dang, Xingyu and Gan, Chuang and Han, Song},
  booktitle = {MLSys},
  year      = {2024}
}

@techreport{nanolize2026,
  title  = {nanolize Code with Agents},
  author = {{nanolize Contributors}},
  year   = {2026}
}
```
