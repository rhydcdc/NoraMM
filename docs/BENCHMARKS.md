# NoraMM — Detailed Benchmarks, Static Audit & Verification Report

> **Hardware**: AMD Ryzen 7 7435HS (8 physical cores / 16 logical threads, 16 MB L3, DDR5 `47.96 GB/s` STREAM read ceiling), Windows 11 (`MSYS2 GCC 15.2.0`, `Python 3.13.3`, non-elevated session → `hugepages_active = false`).  
> **Baseline**: Official **`ggml-org/llama.cpp b13810`** (`ggml-cpu-haswell.dll`, `AVX2=1 | FMA=1 | F16C=1 | BMI2=1 | REPACK=1 | OPENMP=1 | LLAMAFILE=1`), swept across `t ∈ {6, 8, 9, 10, 12}` per GGUF to its fastest configuration.  
> **Raw Evidence**: All tables below are backed by machine-readable JSON outputs under [`results/`](../results/).

---

## 1. Dual-ABI Non-Restoring Static Audit & Verification (`results/verification_report.json`)

Every emitted assembly kernel is statically audited to enforce the non-restoring contract:
- `0 B` decompression buffer, `0` `.incbin`, `0` dynamic allocation or `memcpy` calls inside kernels
- Mandatory `vzeroupper` before `ret` whenever `ymm` registers are used
- Stack frame `<= 504 B` across all production kernels
- Shared GEMV (10 kernels) and Hybrid GEMM (6 kernels, including zero-duplicate fused SwiGLU GEMM) suites each fit inside **`32 KiB L1i`**

| Target ABI | Core Kernels | Algebraic Kernels | GEMV Suite `.text` (≤ 32 KiB L1i) | GEMM Suite `.text` (≤ 32 KiB L1i) | Max Core Stack | Max Algebraic Stack | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Win64` (`x86-64 AVX2+FMA3`)** | 19/19 CLEAN | 8/8 CLEAN | **`27,552 B`** (`84.1%`) | **`30,288 B`** (`92.4%`) | `488 B` | `320 B` | **PASS** |
| **`Linux SysV` (`x86-64 AVX2+FMA3`)** | 19/19 CLEAN | 8/8 CLEAN | **`25,760 B`** (`78.6%`) | **`29,120 B`** (`88.9%`) | `328 B` | `192 B` | **PASS** |

### End-to-End Verification Checks (`python tests/test_all.py` — 8/8 PASS)
1. **Zero External Dependencies**: AST + regex scan across all source files confirms zero external engine imports.
2. **Dual-ABI Audit & L1i Residency**: All 19 core + 8 algebraic kernels audited CLEAN on both `Win64` and `Linux SysV`.
3. **Zero-Warning C11/AVX2 Build**: `libnr_compiler.{dll,so}` and `nr_llm_runner` compile cleanly under `-std=c11 -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror`.
4. **Arbitrary Shapes & Batch Modes**: Non-128/non-4 shapes `(37, 513)`, `(1000, 768)`, 3D `(2, 5, 513)`, `batch = 1/3/8/16`, optional bias/calibration, and zero-duplicate fused SwiGLU (`batch=1` vs `batch=16` exact `0.0`).
5. **All 8 Algebraic Kernels**: Low-rank, block-sparse, bidirectional SSM, shift-ring Toeplitz, BF16 alias, Korobov lattice, G4 closure, and Kronecker core execute with verified parity (lossless operators `<= 3e-7`).
6. **Multi-Core Bitwise Determinism**: Outputs are bit-identical (`0` bit diffs) across `1, 2, 4, 8, 12, 16` threads for DLL calls, LLM decode, and multi-token prefill.
7. **Dense & MoE Full E2E**: Synthetic Dense + MoE (`q_dim != hidden`, QK-Norm, shared expert) match PyTorch BF16 within `<= 1.34e-5` (`Top-1 = 100%`). Overwriting inactive MoE experts with `0xFF` produces **0 bit differences** (confirming `0 B` inactive-expert DRAM reads), while corrupting an active expert triggers 721 bit differences.
8. **PyTorch Drop-In Parity**: `compile_torch_model()` replaces all `nn.Linear` layers and fuses SwiGLU pairs (`0` raw `nn.Linear` remaining).

---

## 2. Heterogeneous Matrix Portfolio (`results/bench_matrices.json`)

14 unlabeled matrices spanning all 6 compiler branches (including unaligned `(37, 513)` and `(1000, 768)`) benchmarked on 8 pinned physical cores against NumPy/OpenBLAS FP32 and AVX2 FP32/Q4_0 baselines:
- **Auto-Classification**: 14/14 (100%) | **Static Audit**: 14/14 CLEAN (`max_stack <= 488 B`) | **Multi-Core Bitwise Determinism**: `0` bit diffs.

| Matrix (`M × N`) | Selected Branch | Compression | `b=1` Rel L2 | Regime | `b=1` Latency (vs NumPy / FP32) | `b=16` Latency (vs NumPy / FP32) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `low_rank` (`512×512`) | Algebraic Low-Rank | **`31.42×`** | **`3.30e-7`** | Warm | `8.4 µs` (**`2.68×` / `4.12×`**) | `23.6 µs` (**`14.40×` / `13.93×`**) |
| `block_sparse` (`512×512`) | Algebraic Block-Sparse | **`13.86×`** | `2.08e-4` | Warm | `9.3 µs` (**`2.41×` / `3.91×`**) | `46.8 µs` (**`6.88×` / `6.92×`**) |
| `banded_ssm` (`512×512`) | Algebraic Bi-SSM | **`18.06×`** | **`2.10e-7`** | Warm | `9.1 µs` (**`2.38×` / `4.11×`**) | `47.8 µs` (**`6.86×` / `7.04×`**) |
| `toeplitz_ring` (`512×512`) | Algebraic Shift-Ring | **`86.34×`** | **`1.30e-7`** | Warm | `9.4 µs` (**`2.35×` / `3.68×`**) | `40.2 µs` (**`8.96×` / `8.37×`**) |
| `kronecker` (`128×128`) | Algebraic Kronecker | **`26.60×`** | **`3.40e-7`** | Warm | `7.4 µs` (`0.42×` / `1.74×`) | `18.4 µs` (**`1.19×` / `2.10×`**) |
| `g4_sparse` (`256×256`) | Algebraic G4 Sparse | `3.96×` | **`1.40e-7`** | Warm | `8.6 µs` (`0.81×` / `2.00×`) | `30.9 µs` (**`2.65×` / `2.63×`**) |
| `small_sens` (`128×896`) | Small Sensitive INT8 | `3.96×` | `1.48e-2` | Warm | `19.0 µs` (`0.55×` / `1.21×`) | `394.4 µs` (`0.51×` / `0.35×`) |
| `non128` (`37×513`) | Small Sensitive INT8 | `2.93×` | `1.27e-2` | Warm | `17.4 µs` (`0.24×` / `0.90×`) | `496.8 µs` (`0.07×` / `0.11×`) |
| `sink_heavy` (`896×896`) | Outlier-Protected NF4 | `7.71×` | `8.36e-2` | Warm | `325.7 µs` (`0.29×` / `0.96×`) | `520.0 µs` (**`1.53×` / `8.91×`**) |
| `classifier` (`1000×768`) | Static Dense NF4 | `7.84×` | `8.91e-2` | Warm | `202.2 µs` (`0.46×` / `0.98×`) | `366.3 µs` (**`1.73×` / `12.14×`**) |
| `ffn_dense` (`4864×896`) | Static Dense NF4 | **`7.84×`** | `8.64e-2` | **Cold** | `731.9 µs` (`0.84×` / **`1.78×`**) | `1.36 ms` (**`3.35×` / `5.65×`**) |
| `ffn_swiglu` (`2×4864×896`) | Fused SwiGLU NF4 | **`7.84×`** | `1.30e-1` | **Cold** | `527.1 µs` (**`2.37×` / `3.36×`**) | `1.98 ms` (**`4.71×` / `8.91×`**) |
| `ffn_wdown` (`896×4864`) | Column-Major NF4 | **`7.84×`** | `8.85e-2` | **Cold** | `561.2 µs` (`1.02×` / **`1.49×`**) | `2.07 ms` (**`2.20×` / `4.09×`**) |
| `giant_vocab` (`32768×896`) | 2-Stage 1-Bit + BF16 | **`31.44×`** | **`8.11e-4`** | **Cold** | `1.12 ms` (**`2.54×` / `3.16×`**) | `12.99 ms` (**`2.31×` / `3.18×`**) |

---

## 3. End-to-End LLM Benchmark vs Official `llama.cpp b13810` (`results/bench_llms.json`, `results/bench_llms_prefill_smt.json`)

Both `Qwen/Qwen2.5-0.5B` (24L, `H=896`) and the unseen validation model `Qwen/Qwen2.5-1.5B` (28L, `H=1536`, exact multiple of 256 so `llama.cpp Q4_K_M` runs with **0 fallback tensors at `5.08 bpw`**) were compiled automatically with zero manual tuning and zero calibration/evaluation corpus overlap (`0` exact overlaps, `0` shared word 8-grams).

### 3.1 `Qwen/Qwen2.5-0.5B`

| Engine / Config | Eff. DRAM (`tg128`) | `tg128` Med (Mean) | `d64_tg32` Med | `pp64` Med | `pp512` Med | Unseen 633-tok PPL | KL / Top-1 vs FP32 | `4×48` Loops / vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HF FP32` (Ref) | `1976 MB` | — | — | — | — | `12.9944` | `0.0000` / `100.00%` | `0/4` (`192/192`) |
| `llama.cpp BF16` | `988.2 MB` | `42.58` (`42.54`) | `42.49` | `394.7` | `419.1` | `12.9964` | `0.0001` / `99.68%` | — |
| NoraMM `BF16` | `987.9 MB` | `45.80` (`45.48`) | `44.90` | — | — | `12.9944` | `0.0000` / `100.00%` | — |
| `llama.cpp Q4_K_M` *(132 Q5_0 fb)* | `391.9 MB` | `85.58` (`85.86`) | `86.88` | `317.2` | `322.4` | `14.2088` | `0.0752` / `88.78%` | `0/4` (`77/192`) |
| `llama.cpp Q4_0` *(official)* | `346.2 MB` | `103.18` (`103.30`) | `103.49` | `515.0` | `521.9` | `15.5087` | `0.1714` / `84.99%` | `0/4` (`47/192`) |
| `llama.cpp Q4_0` *(embd=Q4_0)* | `278.1 MB` | `119.56` (`119.87`) | `123.06` | `513.1` | `511.4` | `16.1321` | `0.2144` / `82.15%` | `1/4` (`37/192`) |
| **NoraMM Balanced 4-bit** | **`187.9 MB`** | **`192.41`** (`188.66`) | **`192.09`** | **`772.0`** | **`675.3`** | **`15.2481`**† | **`0.1496` / `85.31%`** | **`0/4` (`83/192`)** |
| **NoraMM Auto Mixed-Precision** | **`182.4 MB`** | **`202.40`** (`197.34`) | **`200.82`** | **`759.8`** | **`672.3`** | **`15.4229`**† | **`0.1586` / `84.36%`** | **`0/4`** |
| **NoraMM Fast Skip** | **`169.4 MB`** | **`197.23`** (`193.15`) | **`197.64`** | — | — | `15.9986`† | `0.1997` / `81.67%` | **`0/4`** |

### 3.2 Unseen Validation: `Qwen/Qwen2.5-1.5B` (True 0-Fallback `Q4_K_M`)

| Engine / Config | Eff. DRAM (`tg128`) | `tg128` Med (Mean) | `d64_tg32` Med | `pp64` Med | `pp512` Med | Unseen 633-tok PPL | KL / Top-1 vs FP32 | `4×48` Loops / vs FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `HF FP32` (Ref) | `6175 MB` | — | — | — | — | `9.8238` | `0.0000` / `100.00%` | `0/4` (`192/192`) |
| `llama.cpp BF16` | `3087.7 MB` | `14.39` (`14.40`) | `14.40` | `115.7` | `123.0` | `9.8229` | `0.0000` / `99.68%` | — |
| NoraMM `BF16` | `3087.1 MB` | `14.13` (`14.05`) | `14.49` | — | — | `9.8238` | `0.0000` / `100.00%` | — |
| `llama.cpp Q4_K_M` *(0-fb, `5.08b`)* | `980.1 MB` | `39.62` (`39.25`) | `38.01` | `183.4` | **`190.4`** | `10.3003` | `0.0521` / `89.26%` | `0/4` (`66/192`) |
| `llama.cpp Q4_0` *(official)* | `929.0 MB` | `42.84` (`42.48`) | `41.28` | `154.2` | `152.3` | `11.1073` | `0.1463` / `85.47%` | `0/4` (`20/192`) |
| `llama.cpp Q4_0` *(embd=Q4_0)* | `868.8 MB` | `44.86` (`44.67`) | `45.15` | `142.2` | `148.4` | `11.6055` | `0.1831` / `81.99%` | `0/4` (`19/192`) |
| **NoraMM Balanced 4-bit** | **`652.6 MB`** | **`59.44`** (`58.98`) | **`58.55`** | **`192.1`** | **`183.2`** | **`10.7731`**† | **`0.0856` / `89.42%`** *(full `89.89%`)* | **`0/4` (`77/192`)** |
| **NoraMM Auto Mixed-Precision** | **`638.5 MB`** | **`60.59`** (`60.08`) | **`59.06`** | **`192.5`** | **`181.4`** | **`11.0287`**† | **`0.0943` / `88.31%`** *(full `89.10%`)* | **`0/4` (`94/192`)** |
| **NoraMM Fast Skip** | **`607.5 MB`** | **`60.68`** (`60.34`) | **`60.01`** | — | — | **`10.8014`**† | **`0.0966` / `89.10%`** *(full `89.26%`)* | **`0/4` (`87/192`)** |

*†Full-vocab PPL & KL measured on same-body exact BF16 output head ceiling (`99.53%–99.84%` Top-1 match for the 2-stage vocabulary head; `192/192` exact greedy token match on `1.5B`). Decode uses 8 pinned physical cores; prefill uses full symmetric SMT (`16` logical threads, bit-exact with 1 thread).*

---

## 4. Non-LLM PyTorch Drop-In Benchmarks (`results/bench_nonllm.json`)

| Model (`compile_torch_model`) | Linears | FP32 → Compiled | `b=1` / `b=16` Cos | `b=1` Latency (vs PyTorch 8C) | `b=16` Latency (vs PyTorch 8C) | Determinism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deep MLP** (`768→3072→3072→768→1000`) | 4/4 | `56.9 → 7.24 MB` (`7.86×`) | `0.9937` / `0.9933` | `2.95 → 2.30 ms` (**`1.28×`**) | `13.74 → 4.61 ms` (**`2.98×`**) | `0` bit diffs |
| **ViT-Base 6L** (`dim=768, 12h, seq=16`) | 24/24 | `162.0 → 20.65 MB` (`7.85×`) | `0.9977` / `0.9977` | `33.01 → 20.23 ms` (**`1.63×`**) | `166.14 → 168.08 ms` (`0.99×`) | `0` bit diffs |
| **Banded SSM 4L** (`dim=512`, lossless Toeplitz+5-diag) | 20/20 | `44.0 → 5.24 MB` (`8.40×`) | `0.9983` / `0.9983` | `4.25 → 5.65 ms` (`0.75×`) | `10.78 → 11.43 ms` (`0.94×`) | `0` bit diffs |
| **`faster-whisper-large-v3` Enc 4L** *(real weights, 109 auto sinks)* | 24/24 | **`300.0 → 38.62 MB` (`7.77×`)** | **`0.9994` / `0.9994`** | **`48.40 → 32.11 ms` (`1.51×`)** *(1-frame: `1.16×`)* | `304.87 → 334.65 ms` (`0.91×`) | `0` bit diffs |

---

## 5. Architecture Ablation Summary (Adopted vs Rejected Techniques)

Every candidate optimization was benchmarked individually before integration; candidates that regressed accuracy or failed to accelerate real silicon were discarded:
- **Adopted**: Hybrid `K=8/K=4` zero-duplicate micro-tile GEMM; single-pass fused `W_gate+W_up+SwiGLU` paired with `prefetchnta` (`45.4–45.9 GB/s` = `95–96%` of DDR5 ceiling); global non-temporal prefetch (`all-nta`, protecting L3 KV cache); global orthogonal transform (`S1 → B×H_128 → Householder P_B`, `0 B` extra storage, arbitrary `B >= 1`); 2-fold out-of-sample CV positive-clamped MCKP per-layer mixed precision; balanced cyclic AVX2 causal GQA prefill + full symmetric SMT threading.
- **Rejected**: Offline SwiGLU co-activation clustering (real activations near-IID → `0.96×–1.00×`); dynamic Stage-1 margin shrinking on the vocabulary head (spurious 1-bit peaks increased misses `4–5×`); 2D 16-centroid vector quantization on AVX2 (high throughput `44.9 GB/s` but failed accuracy gate — deferred to 4D VQ / AVX-512); 1b+3b `W_gate` pre-filtering (safe skip rate `<` `52.6%` break-even on SwiGLU/ReLU).

---

## 6. Reproducing Results

```bash
python tests/test_all.py
python tests/bench_matrices.py
python tests/bench_nonllm.py
python tests/bench_llms.py --llamacpp-dir /path/to/llamacpp --models 0.5b,1.5b --runs 5
```
