# NoraMM — Non-Restoring Assembly Matrix-Multiplication Compiler for CPU

> **English** | [한국어 (Korean) ↓](#korean-readme)

**NoraMM** (*Non-Restoring Assembly MatMul*) is a standalone CPU compiler that compiles fixed weight matrices, PyTorch neural networks, and HuggingFace Dense/MoE LLMs directly into `x86-64 AVX2 + FMA3` non-restoring assembly with zero external inference engine dependencies.

Instead of unpacking quantized weights back into memory buffers, NoraMM executes multiplications directly inside CPU vector registers (`YMM`) with a **0 B decompression buffer**, while skipping inactive neurons and columns at runtime to reduce DRAM bandwidth traffic.

- **Self-Contained**: Builds and runs with only Python + `GCC` (not a wrapper around an existing runtime)
- **Strict Non-Restoring & Cache Design**: `0 B` unpack buffer, `0 B` duplicate weight storage, shared kernels resident in `≤ 32 KiB L1i`, statically audited stack `≤ 504 B`
- **General-Purpose**: Automatic padding for arbitrary `(M, N)` shapes, automatic dispatch across `batch = 1` (GEMV) and `batch > 1` (GEMM), Dense + MoE support (`0 B` DRAM reads for inactive experts), and bit-exact deterministic outputs regardless of thread count

---

## How It Works

![NoraMM Architecture Overview](docs/architecture_en.svg)

1. **Offline Automatic Classification & Compilation (once per model)**: Analyzes each weight matrix's structure, distribution, and sensitivity without manual tuning, routing it to one of six non-restoring kernel families (small high-precision INT8, outlier row protection, dense 4/3-bit & fused SwiGLU, dynamic neuron/column skip, 2-stage vocabulary head, or lossless algebraic contraction).
2. **Runtime Input Filtering (every call)**: Applies a global orthogonal transform and distribution/outlier guards (protecting unseen or extreme inputs) while skipping inactive rows, columns, and vocabulary candidates before touching DRAM.
3. **Direct CPU Execution**: Shared AVX2 assembly kernels stay inside the `32 KiB L1i` cache and accumulate directly from packed weights, using fixed reduction chunks so outputs remain bit-identical across thread counts.

---

## Benchmarks

> **Environment**: AMD Ryzen 7 7435HS (8 physical cores / 16 threads, 16 MB L3, DDR5 `48 GB/s`), Windows 11 (`GCC 15.2`, no `HugePages`). Baseline: official **`llama.cpp b13810`** (`AVX2+FMA+F16C+REPACK=1`, swept to each model's fastest thread count). All models compiled in one command with **0% manual tuning**.

### 1. End-to-End LLM Comparison vs Official `llama.cpp b13810`

| Model | Engine / Config | Eff. DRAM | Decode `tg128` | Prefill `pp64` | Prefill `pp512` | Unseen PPL *(633 tok)* | Top-1 *(vs FP32)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | `llama.cpp Q4_0` *(official)* | `346 MB` | `103.2 tok/s` | `515.0 tok/s` | `521.9 tok/s` | `15.51` | `84.99%` |
| | `llama.cpp Q4_K_M` *(fallback `6.35b`)* | `392 MB` | `85.6 tok/s` | `317.2 tok/s` | `322.4 tok/s` | `14.21` | `88.78%` |
| | **NoraMM (Balanced 4-bit)** | **`188 MB`** | **`192.4 tok/s`** (`1.87×`) | **`772.0 tok/s`** (`1.50×`) | **`675.3 tok/s`** (`1.29×`) | **`15.25`** | **`85.31%`** |
| | **NoraMM (Auto Mixed-Precision)** | **`182 MB`** | **`202.4 tok/s`** (`1.96×`) | **`759.8 tok/s`** (`1.48×`) | **`672.3 tok/s`** (`1.29×`) | **`15.42`** | `84.36%` |
| **`Qwen2.5-1.5B`** *(unseen validation, 0-fallback `Q4_K_M`)* | `llama.cpp Q4_0` *(official)* | `929 MB` | `42.8 tok/s` | `154.2 tok/s` | `152.3 tok/s` | `11.11` | `85.47%` |
| | `llama.cpp Q4_K_M` *(true `5.08b`)* | `980 MB` | `39.6 tok/s` | `183.4 tok/s` | **`190.4 tok/s`** | `10.30` | `89.26%` |
| | **NoraMM (Balanced 4-bit)** | **`653 MB`** | **`59.4 tok/s`** (`1.50×` Q4KM) | **`192.1 tok/s`** (`1.05×` Q4KM) | **`183.2 tok/s`** (`1.20×` Q4_0) | **`10.77`** | **`89.42%`** *(full `89.89%`)* |
| | **NoraMM (Auto Mixed-Precision)** | **`639 MB`** | **`60.6 tok/s`** (`1.53×` Q4KM) | **`192.5 tok/s`** (`1.05×` Q4KM) | **`181.4 tok/s`** (`1.19×` Q4_0) | **`11.03`** | `88.31%` *(full `89.10%`)* |

- Both models passed 4 unseen greedy generation prompts (`4×48` tokens) with `0/4` repetition loops and verified bit-identical outputs across varying thread counts.

### 2. Arbitrary Matrices & Non-LLM Neural Networks (vs 8-Thread PyTorch / NumPy)

- **14 Heterogeneous Matrices** (including unaligned `37×513` shapes): **14/14 (100%)** auto-classification accuracy, 14/14 static audit clean. Low-rank, Toeplitz, banded SSM, and Kronecker matrices compile **losslessly (`≤ 3.4e-7`) up to `86.3×` compression / `14.4×` speedup**; Cold-DRAM Fused SwiGLU achieves **`4.71×`**; 32K vocabulary head achieves **`31.4×` compression and `3.37×` speedup** over NumPy.
- **4 Non-LLM Neural Networks (`72/72` `nn.Linear` layers auto-compiled)**:
  - **`faster-whisper-large-v3` Encoder (4L)**: `300 → 38.6 MB` (`7.77×`), 109 outlier rows auto-protected data-free, output cosine `0.99935`, **`1.51×`** (`batch=1, seq=16`).
  - **ViT-Base (6L)**: `162 → 20.6 MB` (`7.85×`), `cos 0.9977`, **`1.63×`** (`batch=1, seq=16`).
  - **Deep MLP** (unaligned output `1000`): `56.9 → 7.2 MB` (`7.86×`), **`1.28×`** (`b=1`) / **`2.98×`** (`b=16`).
  - **Banded SSM (4L)**: `44.0 → 5.2 MB` (`8.40×`), Toeplitz and 5-diagonal layers auto-routed to lossless algebraic kernels (`cos 0.9983`).

---

## Where NoraMM Excels & Current Boundaries

| Well-Suited Environments | Current Boundaries |
| :--- | :--- |
| **CPU-Only Execution**: Laptops, mini-PCs, edge devices, and CPU servers without discrete GPUs (`1.4×–2.4×` faster decode and `35–47%` less DRAM than `llama.cpp`) | **4-bit Models Fitting Entirely in GPU VRAM**: GPU HBM/GDDR6 bandwidth (`256–3,350 GB/s`) physically exceeds CPU DRAM (`48 GB/s`) |
| **Large Dense & MoE Models Exceeding VRAM**: Runs directly from CPU RAM without PCIe offloading overhead (`0 B` inactive-expert reads + inner dynamic skipping on MoE) | **Very Large Batches & Long-Context Prefill**: Compute-bound `batch = 256+` dense GEMMs or `2K–4K+` long prefill (Flash-Attention tiling not yet implemented) |
| **General Matrices & Non-LLM Models**: Lossless compression (`~86×`) on structured matrices and one-line PyTorch `nn.Linear` compilation (`Whisper`, `ViT`, `MLP`) | **Supported ISA**: Currently native `x86-64 AVX2 + FMA3 + F16C` (`Win64` & `Linux SysV` dual-ABI). `AVX-512` and `ARM64` are planned backend plugin slots |

---

## Quickstart

### Requirements & Installation
- **CPU**: `x86-64` with `AVX2 + FMA3 + F16C` (checked automatically via CPUID at startup)
- **Tools**: `GCC` (Windows MSYS2 MinGW-w64 or Linux GCC), `Python 3.10+`, `NumPy` *(optional: `torch`, `transformers` for PyTorch and HuggingFace models)*

```bash
git clone https://github.com/rhydcdc/NoraMM.git
cd NoraMM
pip install -e .
```

### 1. Compile Any 2D Matrix (NumPy / PyTorch)
```python
import numpy as np
from noramm import compile_matrix

W = np.random.randn(37, 513).astype(np.float32) * 0.05   # Arbitrary unaligned shape auto-padded
cm = compile_matrix(W)                                    # Auto-classifies, audits, and compiles

y_1  = cm(np.random.randn(513).astype(np.float32))        # batch=1  -> non-restoring GEMV
y_16 = cm(np.random.randn(16, 513).astype(np.float32))    # batch=16 -> non-restoring GEMM
print(cm.info, f"{cm.compression_ratio:.2f}x")
```

### 2. PyTorch Drop-In Model Compilation (`nn.Linear` Replacement + SwiGLU Fusion)
```python
from noramm import compile_torch_model

compiled = compile_torch_model(model, fuse_swiglu=True)
out = compiled(x)
print(compiled.nr_compile_report)
```

### 3. One-Command HuggingFace LLM Compilation & Execution
```bash
python -m noramm.cli.compile_hf_llm compile Qwen/Qwen2.5-1.5B ./packs/qwen15b --mixed-precision auto
python -m noramm.cli.compile_hf_llm generate ./packs/qwen15b --prompt "Explain how CPU caches work:" --max-new 48
python -m noramm.cli.compile_hf_llm bench ./packs/qwen15b --mode auto --lmhead 1bit_skip
```

### 4. Standalone Verification Suite
```bash
python tests/test_all.py
```

---

## Documentation & License
- Full benchmark tables, dual-ABI static audit metrics, and design details: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- License: Apache License 2.0 ([`LICENSE`](LICENSE))

---

<a id="korean-readme"></a>
<details>
<summary><strong>🇰🇷 한국어 문서 보기 (Korean README)</strong></summary>

<br>

# NoraMM — CPU용 비복원 어셈블리 행렬곱 컴파일러

**NoraMM** (*Non-Restoring Assembly MatMul*)은 고정 가중치 행렬, PyTorch 신경망, HuggingFace Dense/MoE LLM을 외부 추론 프레임워크 의존성 없이 `x86-64 AVX2 + FMA3` 비복원 어셈블리로 직접 컴파일·실행하는 단독 CPU 컴파일러입니다.

가중치를 메모리에 펼쳐(복원) 곱하는 대신 **복원 버퍼 `0 B`**로 CPU 레지스터(`YMM`) 안에서 즉시 곱셈을 수행하며, 실행 시점에 비활성 뉴런·열을 건너뛰어 DRAM 읽기량을 줄입니다.

- **단독 실행**: Python + `GCC`만으로 빌드·실행 (외부 추론 엔진 미사용)
- **비복원·캐시 설계**: 복원 버퍼 `0 B`, 중복 가중치 `0 B`, 공용 커널 `≤ 32 KiB L1i` 상주, 스택 `≤ 504 B` 정적 감사
- **범용 지원**: 임의 `(M, N)` 치수 자동 패딩, `batch = 1`(GEMV) / `batch > 1`(GEMM) 자동 분기, Dense·MoE 지원(비활성 전문가 `0 B` 미읽기), 스레드 수와 무관한 비트 단위 결정적 실행

---

## 핵심 원리

![NoraMM 아키텍처 개요](docs/architecture_kr.svg)

1. **오프라인 자동 분류 및 컴파일 (모델당 1회)**: 가중치 행렬의 구조·분포·민감도를 수동 설정 없이 분석해 6갈래(소형 고정밀 · 이상치 행 보호 · 고밀도 4/3비트 및 Fused SwiGLU · 동적 스킵 · 2단계 거대 어휘 · 무손실 대수 축약) 중 적합한 비복원 어셈블리 커널로 컴파일합니다.
2. **런타임 입력 필터링 (매 호출)**: 입력 벡터에 전역 직교 회전과 이상치·분포 가드(미지·극단 입력 보호)를 적용하고, 비활성 뉴런·열·어휘 후보는 DRAM에서 읽지 않습니다.
3. **CPU 직접 실행**: `32 KiB L1i` 캐시에 상주하는 공용 AVX2 커널이 압축 비트에서 바로 누산하며, 고정 리덕션 구조로 스레드 수와 무관하게 동일한 비트 결과를 출력합니다.

---

## 주요 벤치마크

> **측정 환경**: AMD Ryzen 7 7435HS (물리 8코어 / 16스레드, 16 MB L3, DDR5 `48 GB/s`), Windows 11 (`GCC 15.2`, `HugePages` 미사용) · 비교 대상: 공식 **`llama.cpp b13810`** (`AVX2+FMA+F16C+REPACK=1`, 각 모델별 최적 스레드 스윕) · 모든 모델 **수동 튜닝 없이** 원클릭 자동 컴파일.

### 1. End-to-End LLM 비교 (`llama.cpp b13810` 대비)

| 모델 | 엔진 / 구성 | 실효 DRAM | 디코드 `tg128` | 프리필 `pp64` | 프리필 `pp512` | 미지 PPL *(633토큰)* | Top-1 일치 *(vs FP32)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-0.5B`** | `llama.cpp Q4_0` *(공식)* | `346 MB` | `103.2 tok/s` | `515.0 tok/s` | `521.9 tok/s` | `15.51` | `84.99%` |
| | `llama.cpp Q4_K_M` *(폴백 `6.35b`)* | `392 MB` | `85.6 tok/s` | `317.2 tok/s` | `322.4 tok/s` | `14.21` | `88.78%` |
| | **NoraMM (균형 4비트)** | **`188 MB`** | **`192.4 tok/s`** (`1.87×`) | **`772.0 tok/s`** (`1.50×`) | **`675.3 tok/s`** (`1.29×`) | **`15.25`** | **`85.31%`** |
| | **NoraMM (자동 혼합 정밀도)** | **`182 MB`** | **`202.4 tok/s`** (`1.96×`) | **`759.8 tok/s`** (`1.48×`) | **`672.3 tok/s`** (`1.29×`) | **`15.42`** | `84.36%` |
| **`Qwen2.5-1.5B`** *(미지 검증, `Q4_K_M` 폴백 0건)* | `llama.cpp Q4_0` *(공식)* | `929 MB` | `42.8 tok/s` | `154.2 tok/s` | `152.3 tok/s` | `11.11` | `85.47%` |
| | `llama.cpp Q4_K_M` *(진성 `5.08b`)* | `980 MB` | `39.6 tok/s` | `183.4 tok/s` | **`190.4 tok/s`** | `10.30` | `89.26%` |
| | **NoraMM (균형 4비트)** | **`653 MB`** | **`59.4 tok/s`** (`1.50×` Q4KM) | **`192.1 tok/s`** (`1.05×` Q4KM) | **`183.2 tok/s`** (`1.20×` Q4_0) | **`10.77`** | **`89.42%`** *(풀 `89.89%`)* |
| | **NoraMM (자동 혼합 정밀도)** | **`639 MB`** | **`60.6 tok/s`** (`1.53×` Q4KM) | **`192.5 tok/s`** (`1.05×` Q4KM) | **`181.4 tok/s`** (`1.19×` Q4_0) | **`11.03`** | `88.31%` *(풀 `89.10%`)* |

- 두 모델 모두 미지 프롬프트 4종(`4×48` 토큰) 생성에서 반복 루프 `0/4`를 확인했으며, 스레드 수를 바꿔도 비트 단위로 동일한 출력을 생성합니다.

### 2. 임의 행렬 및 비-LLM 신경망 (PyTorch 8스레드 / NumPy 대비)

- **이종 행렬 14종** (`37×513` 비정렬 치수 포함): 자동 분류 적중률 **14/14 (100%)**, 전 커널 정적 감사 통과. 저랭크·Toeplitz·SSM·크로네커 행렬은 **무손실(`≤ 3.4e-7`)로 최대 `86.3×` 압축 / `14.4×` 가속**, Cold-DRAM Fused SwiGLU **`4.71×`**, 32K 어휘 행렬 **`31.4×` 압축 · `3.37×` 가속** (vs NumPy).
- **비-LLM 신경망 4종 (`72/72` `nn.Linear` 자동 교체)**:
  - **`faster-whisper-large-v3` 인코더 (4층)**: `300 → 38.6 MB` (`7.77×`), 이상치 행 109개 데이터프리 자동 보호, 출력 코사인 `0.99935`, **`1.51×`** (`batch=1, seq=16`).
  - **ViT-Base (6층)**: `162 → 20.6 MB` (`7.85×`), `cos 0.9977`, **`1.63×`** (`batch=1, seq=16`).
  - **Deep MLP** (비정렬 출력 `1000`): `56.9 → 7.2 MB` (`7.86×`), `b=1` **`1.28×`** / `b=16` **`2.98×`**.
  - **Banded SSM (4층)**: `44.0 → 5.2 MB` (`8.40×`), Toeplitz/5-대각 계층 무손실 대수 커널 자동 라우팅 (`cos 0.9983`).

---

## 적합한 환경 및 한계

| 적합한 환경 | 현재 한계 |
| :--- | :--- |
| **CPU 단독 실행**: 외장 GPU가 없는 노트북·미니PC·엣지·CPU 서버 환경 (`llama.cpp` 대비 `1.4×~2.4×` 디코드 속도, `35~47%` 메모리 절감) | **4-bit 모델 전체가 GPU VRAM에 들어가는 환경**: GPU HBM/GDDR6 대역폭(`256~3,350 GB/s`)이 CPU DRAM(`48 GB/s`)보다 물리적으로 높음 |
| **VRAM 초과 대형 Dense · MoE**: PCIe 오프로딩 없이 CPU RAM에서 직접 실행 (MoE 비활성 전문가 `0 B` 미읽기 + 내부 동적 스킵) | **초대형 배치 및 초장문 프리필**: `batch = 256+` 연산 바운드 밀집 GEMM이나 `2K~4K+` 초장문 프리필 (Flash-Attention 미구현) |
| **범용 행렬 · 비-LLM 신경망**: 규칙 구조 행렬의 무손실 압축(`~86×`) 및 PyTorch `nn.Linear` 1줄 교체 | **지원 ISA**: 현재 `x86-64 AVX2 + FMA3 + F16C` (`Win64` & `Linux SysV` 이중 ABI) 지원. `AVX-512` / `ARM64`는 백엔드 확장 슬롯으로 예정 |

---

## 빠른 시작 (Quickstart)

### 요구 환경 및 설치
- **CPU**: `x86-64` (`AVX2 + FMA3 + F16C`, 런타임 CPUID 자동 확인)
- **도구**: `GCC` (Windows MSYS2 MinGW-w64 또는 Linux GCC), `Python 3.10+`, `NumPy` *(PyTorch / HuggingFace 모델 사용 시 `torch`, `transformers` 선택 설치)*

```bash
git clone https://github.com/rhydcdc/NoraMM.git
cd NoraMM
pip install -e .
```

### 1. 임의 2D 행렬 자동 컴파일 (NumPy / PyTorch)
```python
import numpy as np
from noramm import compile_matrix

W = np.random.randn(37, 513).astype(np.float32) * 0.05   # 임의 비정렬 치수 자동 패딩
cm = compile_matrix(W)                                    # 자동 분류 · 감사 · 컴파일

y_1  = cm(np.random.randn(513).astype(np.float32))        # batch=1  -> 비복원 GEMV
y_16 = cm(np.random.randn(16, 513).astype(np.float32))    # batch=16 -> 비복원 GEMM
print(cm.info, f"{cm.compression_ratio:.2f}x")
```

### 2. PyTorch 모델 드롭인 가속 (`nn.Linear` 자동 교체 + SwiGLU 융합)
```python
from noramm import compile_torch_model

compiled = compile_torch_model(model, fuse_swiglu=True)
out = compiled(x)
print(compiled.nr_compile_report)
```

### 3. HuggingFace LLM 원클릭 컴파일 및 실행
```bash
python -m noramm.cli.compile_hf_llm compile Qwen/Qwen2.5-1.5B ./packs/qwen15b --mixed-precision auto
python -m noramm.cli.compile_hf_llm generate ./packs/qwen15b --prompt "Explain how CPU caches work:" --max-new 48
python -m noramm.cli.compile_hf_llm bench ./packs/qwen15b --mode auto --lmhead 1bit_skip
```

### 4. 자립 검증 테스트
```bash
python tests/test_all.py
```

---

## 상세 문서 및 라이선스
- 전체 실측 결과, 이중 ABI 감사 내역, 아키텍처 세부 검증: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- 라이선스: Apache License 2.0 ([`LICENSE`](LICENSE))

</details>
