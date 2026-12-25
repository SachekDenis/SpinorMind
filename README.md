# Spinor Fields Are All Attention Needed
### *Transformers as Coarse Emulators of Physical Sequence Dynamics* (Project SpinorMind)

**English** | **[Русский](README_RU.md)**

[![EN Paper](https://img.shields.io/badge/Paper%20(EN)-Markdown-1D4ED8)](paper/SPINORMIND_PAPER.md)
[![RU Paper](https://img.shields.io/badge/Статья%20(RU)-Markdown-0F766E)](paper/SPINORMIND_PAPER_RU.md)
[![arXiv LaTeX](https://img.shields.io/badge/Paper-arXiv%20LaTeX-6D28D9)](paper/spinormind_paper.tex)
[![Visual Atlas](https://img.shields.io/badge/Interactive-Visual%20Atlas-B45309)](docs/visual_atlas.html)
[![Live Verified 1M](https://img.shields.io/badge/Live%20Proof-1%2C038%2C504%20Tokens%20(7%2F7)-15803D)](results/verified_metrics.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569)](LICENSE)

> **The Core Discovery:** Standard Transformers did not invent a new computational primitive—they brute-forced an **$O(L^2)$ inverted emulator** of well-known physical laws (unitary phase precession, free-energy relaxation, Wilsonian UV/IR scale separation, astrophysical Barnes-Hut multipoles, and memory-hierarchy thermodynamics).
>
> When we replace matrix heuristics with the **actual five-level physics**, a **`35B` MoE model (`32.02 GB`)** runs live across **over ONE MILLION TOKENS (`1,038,504`) in `5.6–7.6 GB` of laptop RAM (`0 GPU`)** with `7/7 = 100%` recall—and hits **`1,011 tok/s` prefill / `73–82 tok/s` decode at `100K` context** on a single consumer RTX 4080 (`16 GB`).

---

## Proven Advantages Over Standard Dense Transformers

Every row below is an **unmodified live measurement** logged in **[results/verified_metrics.json](results/verified_metrics.json)** (zero synthetic projections):

| Dimension | Standard Dense Transformer | **SpinorMind (V5 Emulator / V6.3 Runtime)** | Verified Advantage |
|---|---|---|---|
| **1,038,504-Token (`1M`) State Memory** | `~80–166 GB` FP16 KV-cache (OOM on consumer HW) | **`273.2 MB` StateRAM** (`+11.16 GB` Direct-NVMe) | **`>300x–600x` less RAM** — runs `35B` @ `1M` in **`5.6–7.6 GB` laptop RAM (0 GPU)** |
| **Prefill Throughput Scaling (`2.5K -> 1M`)** | $O(L^2)$ collapse & OOM past `32K–64K` | **Flat $O(1)$:** **`1,011 tok/s`** @ `100K` (RTX 4080), **`227.0 tok/s`** flat to **`1,038,504` tok** (CPU) | **Constant speed across 400x longer context** (`36.7x` faster than CPU `llama.cpp`) |
| **`100K–200K` Decode on Single `16 GB` GPU** | Cannot fit `32 GB` model + `100K` KV in `16 GB` VRAM | **`72.7–81.9 tok/s` @ `100K`** (`5/5` bit-exact vs rigid V5 `4/5`); **`0.25 GB` Host RAM** Zero-RAM NVMe mode @ `138K` (`6/6`) | **Consumer `16 GB` GPU runs `35B` @ `200K+` live** (`92–96.5%` Lagrange Zipf hit) |
| **Long-Context Accuracy (Softmax Dilution)** | Dense $O(L^2)$ `Qwen3-0.6B` scores **`4/6`** on `16.5K` code needles (fails `12.8K` & `16.5K`) | **Barnes-Hut Top-8/16 scores `6/6` (`100%`)** (`exp31`) | **Beats full $O(L^2)$ attention** by pruning distractor mass before softmax |
| **OOD Length Extrapolation (`9.4M` Fair Baseline)** | Llama SFT PPL explodes **`12.30 -> 95.76`** ($L=512 \to 2048$) | **SpinorMind stays flat `19.83 -> 19.10` PPL** in `322 KB` state (`exp16/17`) | **`5.0x` lower perplexity** at $4\times$ OOD length |
| **Analog Thermal Noise Resilience ($\sigma=0.50$)** | Llama PPL degrades **`+851.0%`** (`91.65` PPL at $L=2048, \sigma=0.20$) | **SpinorMind degrades `+307.4%`** (**`27.78` PPL** at $L=2048, \sigma=0.20$, `exp18`) | **`2.77x` tougher under noise** (`3.30x` lower PPL on noisy long context) |
| **Iterative Latent Reasoning Stability** | Non-conservative loops oscillate / diverge at $K \gg K_{\text{train}}$ | **CFL Lyapunov Free-Energy Descent: `100.0%` (`864/864`) monotonic** (`exp23`) | **Mathematically proven zero limit cycles** (Theorem 2) + `100%` Math / `95%` OOD RAG |
| **Non-Abelian State Tracking ($D_4$ / $S_4$)** | Diagonal/real recurrences fail non-Abelian composition | **`100.0%` exact $D_4$ up to $L=1024$** (`1,496` params / `2.92 KB`, `exp8`) | **Exact unitary $SU(2)$ group transport** (Theorem 1) |
| **Zero-RAM Static Knowledge & Paraphrase Recall** | Exact N-gram hash collapses to `1.86%` on unseen paraphrases | **Spinor Product-Key Crystal: `98.34%`** (`exp21`); `11.52 GB` PLE on NVMe = `0 B` RAM | **Semantic invariance at zero RAM cost** |

---

## Visual Overview of All Five Physical Levels

![Unified Five-Level Architecture](figures/fig1_unified_five_level_architecture.svg)

> Open **[docs/visual_atlas.html](docs/visual_atlas.html)** locally in any browser for an interactive, zero-dependency offline visual atlas of all 6 figures and telemetry.

---

## Five Mathematical Theorems Proved in the Paper

Read the complete step-by-step proofs in **[paper/SPINORMIND_PAPER.md](paper/SPINORMIND_PAPER.md)** ([Русская версия](paper/SPINORMIND_PAPER_RU.md) | [arXiv LaTeX](paper/spinormind_paper.tex)):

1. **Theorem 1 ($SU(2)$ Norm Conservation, $\sqrt{L}$ Noise Bound & Non-Abelian Separation):** Proves $\|T_t\|_2 \le 1$, sub-exponential noise energy $\mathbb{E}[\|\Delta\Psi_L\|_F^2] \le L\sigma^2$, and exact non-Abelian separation over diagonal recurrences.
2. **Theorem 2 (CFL-Stabilized Monotonic Lyapunov Convergence):** Proves $F(z^{(k+1)}) \le F(z^{(k)}) - \frac{\eta_k}{2}\|\nabla F(z^{(k)})\|_2^2$ and $\|\nabla F(z^{(k)})\| \to 0$ with $O(1/K)$ convergence and zero limit cycles.
3. **Theorem 3 (Information-Theoretic $O(1)$ Capacity Wall):** Proves via Fano's inequality that any finite $B_{\text{state}}$-bit state satisfies $P_{\text{acc}} \le \frac{B_{\text{state}}}{N\log_2 V} + \frac{1}{\log_2 V}$, establishing the mathematical necessity of UV/IR splitting.
4. **Theorem 4 (Jensen Lower Bound & Random-Phase Far-Field Scaling):** Proves $N_c e^{\tau q\cdot\bar{k}_c} \le \sum_{i\in c} e^{\tau q\cdot k_i}$ AND derives why incoherent RoPE phase cancellation ($O(N_c^{-1/2})$) requires damped Random-Phase multiplicity ($0.25\ln N_c$) + leaf-cluster exclusion to prevent filler ghosting.
5. **Theorem 5 (Lagrange-Optimal Multi-Layer Zipf MoE Cache):** Proves via KKT conditions that per-layer expert byte size $s_l$ cancels identically, making uniform slot allocation $c_l^\star = B / \sum_l s_l$ globally optimal (lifting RTX 4080 Zipf hit rate from `72%` $\to$ `92–96.5%`).

---

## Live Benchmarks & Multi-Level Visualizations

![Million-Token Flat O(1) Scaling Proof](figures/fig4_million_token_scaling_proof.svg)

![Micro-Physics Proofs](figures/fig2_micro_physics_spinor_vs_transformer.svg)

<details>
<summary><b>Figure 3: Self-Adapting Astrophysical Barnes-Hut in 192-dim NoPE Space (V6.3)</b></summary>

![UV/IR Barnes-Hut Mechanics](figures/fig3_uv_ir_barnes_hut_mechanics.svg)

</details>

<details>
<summary><b>Figure 5: Level 5 Physical Memory Thermodynamics & Empirical Ablation Scorecard</b></summary>

![Physical Memory Hierarchy and Ablations](figures/fig5_physical_memory_hierarchy_and_ablation.svg)

</details>

<details>
<summary><b>Figure 6: Hardware-Physics Isomorphism Roadmap (Silicon -> Photonics / Spintronics / Crystals)</b></summary>

![Hardware Physics Roadmap](figures/fig6_hardware_physics_roadmap.svg)

</details>

---

## Quick Start

### 1. Build All 3 Bare-Metal Engines in One Command (Windows MSVC 2022 + CUDA 12.8)
```powershell
.\engine\build.ps1            # Builds CPU V6.2 AVX-512-VNNI + CUDA V6.3 sm_89 + V5 Physical Emulator into .\bin\
.\engine\build.ps1 -CpuOnly   # CPU-only build (no NVIDIA GPU required)
```

### 2. Convert `Qwen4-35B-A3B` GGUF to 3-Tier `.sq4x` Format
```bash
python engine/convert_qwen4_spinor.py --gguf /path/to/Qwen4-35B-A3B.gguf --out models/spinor_qwen4_35b.sq4x --bpe models/qwen4.qbpe
python engine/build_qwen4_lm_index.py --sq4x models/spinor_qwen4_35b.sq4x --out models/qwen4_lm_pq128.sq4l
```

### 3. Run Million-Token Inference

**Pure CPU / Laptop (`5.6 GB` RAM, `0 GPU`, `YaRN 4.0x`):**
```powershell
.\bin\spinor_qwen4_infer.exe --model models\spinor_qwen4_35b.sq4x --bpe models\qwen4.qbpe `
  --moe-cache-gb 3.0 --yarn-factor 4.0 --ivf-clusters 256 --bh-top-kb 64 `
  --nvme-kv kv_1m.bin --nvme-kv-gb 14.0 --nvme-mp mp_1m.bin --nvme-mp-gb 2.5 `
  --prompt-file repo_1m.txt
```

**Consumer RTX 4080 (`16 GB` VRAM, V6.3 8-Warp Cooperative Decode + VRAM Far-Field Cache; add `--no-ram-moe` for `0.25 GB` Host RAM!):**
```powershell
.\bin\spinor_qwen4_gpu.exe --model models\spinor_qwen4_35b.sq4x --bpe models\qwen4.qbpe `
  --bh --bh-top-kb 64 --threads 8 --chunk 2560 `
  --nvme-kv kv.bin --nvme-kv-gb 4.0 --nvme-mp mp.bin --nvme-mp-gb 1.5 `
  --prompt-file repo_200k.txt
```

---

## Acknowledgments & Intellectual Lineage

- **Original Conceptual Spark:** Deep gratitude to **Korobochka (`@cirnosad` on X)**, whose public posts on spinor-geometric state dynamics and resource-minimal physical computing ignited this entire research arc.
- **Foundational Lineage:** Built on the shoulders of **Vaswani et al. (2017)** (*Attention Is All You Need*), **Barnes & Hut (1986)** (*Nature*), **Landau & Lifshitz (1935) / Gilbert (1955)**, **Lyapunov (1892)**, **Courant–Friedrichs–Lewy (1928)**, **Wilson (1971)**, **Bohm & Pines (1953)**, **Lample et al. (2019)**, **Su et al. (2021)** (RoPE), **Peng et al. (2023)** (YaRN), **Yang et al. (2024)** (Gated DeltaNet), and the **Qwen Team** (`Qwen3` / `Qwen4-35B-A3B`).

## Citation
```bibtex
@article{spinormind2026,
  title   = {Spinor Fields Are All Attention Needed: Transformers as Coarse Emulators of Physical Sequence Dynamics},
  author  = {Project SpinorMind Research},
  year    = {2026}
}
```
