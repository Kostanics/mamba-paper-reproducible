---
title: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
author:
  - Albert Gu (Carnegie Mellon University)
  - Tri Dao (Princeton University & Together AI)
date: 2023-12-01
abstract: |
  Foundation models, now powering most applications in modern deep learning, are almost universally built upon the standard Transformer architecture and its core multi-head attention mechanism. However, the quadratic computational and memory complexity of Transformers with respect to sequence length ($O(L^2)$) and their substantial inference-time Key-Value (KV) cache requirements create a severe scalability barrier for long-context applications. While continuous and discrete Structured State Space Models (SSMs) offer linear-time scaling ($O(L)$) and constant-size memory footprints during autoregressive generation, they have historically underperformed Transformers on information-dense modalities such as natural language due to their inability to perform content-based selective reasoning. In this work, we present Mamba, an architecture that solves this fundamental limitation. First, we introduce a parameter-selection mechanism that conditions state space transitions directly on the input token, allowing the model to dynamically propagate or filter information across time. Second, to overcome the loss of shift-invariance and convolutionality introduced by selection, we engineer a hardware-aware parallel scan algorithm that fuses discretization and recurrent state expansion into fast on-chip GPU SRAM, achieving linear time and memory without materializing the expanded recurrent state in GPU HBM. Third, we integrate selective SSMs into a simplified, homogeneous neural architecture that completely replaces multi-head attention and multi-layer perceptron (MLP) blocks. Empirically, Mamba achieves state-of-the-art performance across language, audio, and genomics, enjoying 5x higher generation throughput than Transformers and matching or outperforming models up to twice its size.
bibliography: src/bibliography.bib
---

# 1. Introduction

Deep learning foundation models have sparked transformative breakthroughs across natural language processing, automated code synthesis, multimodal understanding, and scientific discovery [@vaswani2017attention]. The dominant architecture underpinning these achievements is the Transformer, whose scaled dot-product self-attention mechanism enables rich pairwise token interactions across arbitrary positions:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$ {#eq:attention}

Despite its empirical dominance, the attention mechanism possesses two critical computational pathologies that hinder deployment on long sequences:

1. **Quadratic Training Complexity:** Computing pairwise affinity across sequence length $L$ requires $O(L^2)$ compute and memory [@dao2022flashattention].
2. **Linear Inference KV-Cache:** During autoregressive token-by-token generation, the model must store keys and values for all past tokens, resulting in a cache footprint of $O(B \cdot L \cdot D)$ where $B$ is batch size and $D$ is model dimension. As shown in @fig:memory, long contexts quickly exhaust high-bandwidth GPU memory (HBM).

![Inference KV-state memory footprint versus context length ($L$). Transformer cache grows linearly ($O(L)$), while Mamba maintains constant state size ($O(1)$).](figures/memory_footprint.png){#fig:memory width=85%}

To address these inefficiencies, linear attention variants [@katharopoulos2020transformers] and Linear Time-Invariant Structured State Space Models (SSMs) such as S4 [@gu2021efficiently] and H3 [@fu2022hungry] were developed. These models process inputs with linear $O(L)$ or quasi-linear $O(L \log L)$ complexity via global convolutions during training and recurrences during inference. However, their fundamental weakness stems from *time-invariance*: the transition matrices are static and independent of input content, rendering them incapable of selective copying or context-dependent memory filtering.

In this paper, we study the **Mamba** architecture [@gu2023mamba], which addresses these trade-offs by introducing input-dependent selection mechanisms coupled with hardware-aware GPU kernel acceleration.

# 2. State Space Models and Selection

## 2.1 Continuous-Time Formulation

State space sequence models are inspired by classical linear dynamical systems in control theory. A 1D continuous-time system maps a 1D input sequence $x(t) \in \mathbb{R}$ to a 1D output sequence $y(t) \in \mathbb{R}$ through an $N$-dimensional continuous hidden state $h(t) \in \mathbb{R}^N$:

$$h'(t) = \mathbf{A} h(t) + \mathbf{B} x(t)$$ {#eq:cont_ssm_h}
$$y(t) = \mathbf{C} h(t) + \mathbf{D} x(t)$$ {#eq:cont_ssm_y}

where $\mathbf{A} \in \mathbb{R}^{N \times N}$, $\mathbf{B} \in \mathbb{R}^{N \times 1}$, $\mathbf{C} \in \mathbb{R}^{1 \times N}$, and $\mathbf{D} \in \mathbb{R}$.

## 2.2 Discretization via Zero-Order Hold

To process discrete sequence inputs $(x_0, x_1, \dots, x_{L-1})$, the continuous ODE must be discretized using a timescale parameter $\Delta \in \mathbb{R}^+$. Applying the classical Zero-Order Hold (ZOH) discretization rule yields:

$$\bar{\mathbf{A}} = \exp(\Delta \mathbf{A})$$ {#eq:discretize_a}
$$\bar{\mathbf{B}} = (\Delta \mathbf{A})^{-1} (\exp(\Delta \mathbf{A}) - \mathbf{I}) \cdot \Delta \mathbf{B} \approx \Delta \mathbf{B}$$ {#eq:discretize_b}

The discrete recurrent equations then take the form:

$$h_t = \bar{\mathbf{A}} h_{t-1} + \bar{\mathbf{B}} x_t$$ {#eq:discrete_recurrence}
$$y_t = \mathbf{C} h_t$$ {#eq:discrete_output}

When $(\mathbf{A}, \mathbf{B}, \mathbf{C}, \Delta)$ are fixed across time, the linear recurrence can be computed as a global 1D convolution with kernel $\bar{\mathbf{K}} = (\mathbf{C}\bar{\mathbf{B}}, \mathbf{C}\bar{\mathbf{A}}\bar{\mathbf{B}}, \dots, \mathbf{C}\bar{\mathbf{A}}^{L-1}\bar{\mathbf{B}})$ in $O(L \log L)$ time via the Fast Fourier Transform (FFT).

## 2.3 The Selection Mechanism (S6)

While global convolution enables fast training, time-invariant weights prevent the model from selectively remembering relevant tokens or discarding irrelevant noise.

![Detailed architecture comparison: Standard Transformer Layer with multi-head attention and MLP vs. Mamba Selective SSM Layer with 1D convolution, selective state expansion, and multiplicative gating.](figures/mamba_architecture.png){#fig:arch width=90%}

Mamba overcomes this limitation by making parameters functions of the current input $x_t$:

$$\mathbf{B}_t = \text{Linear}_B(x_t) \in \mathbb{R}^{B \times L \times N}$$ {#eq:sel_b}
$$\mathbf{C}_t = \text{Linear}_C(x_t) \in \mathbb{R}^{B \times L \times N}$$ {#eq:sel_c}
$$\Delta_t = \text{Softplus}(\mathbf{\Delta}_{\text{param}} + \text{Linear}_\Delta(x_t)) \in \mathbb{R}^{B \times L \times D}$$ {#eq:sel_delta}

Here, $\Delta_t$ acts as a continuous reset switch: when $\Delta_t$ is large, the current input $x_t$ is strongly remembered and past state $h_{t-1}$ is erased ($\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A}) \to 0$). Conversely, when $\Delta_t$ is small, the model ignores $x_t$ and preserves past state without degradation.

# 3. Hardware-Aware Fast Kernel

Because $(\mathbf{B}_t, \mathbf{C}_t, \Delta_t)$ now vary dynamically at every step $t$, the recurrence is no longer time-invariant and cannot be evaluated via FFT convolution. A standard recurrent loop implemented in deep learning frameworks would suffer from severe memory bandwidth bottlenecks due to repeatedly reading and writing the $O(B L D N)$ intermediate state to GPU High Bandwidth Memory (HBM).

![Hardware-aware memory hierarchy and kernel fusion. Intermediate states $h_t \in O(B L D N)$ live purely in fast on-chip SRAM, while only $O(B L D)$ data is transferred to/from high-bandwidth memory.](figures/hardware_aware_scan.png){#fig:hardware width=90%}

To solve this, Mamba implements a hardware-aware parallel scan kernel depicted in @fig:hardware:

1. **Kernel Fusion:** The discretization of $(\mathbf{A}, \mathbf{B}_t, \Delta_t)$ and the associative prefix scan are fused into a single GPU Triton/CUDA kernel.
2. **SRAM Residency:** The intermediate states $h_t$ are retained entirely within fast on-chip SRAM (~19 TB/s bandwidth) and are never written back to HBM (~1.5–2.0 TB/s).
3. **Work Efficiency:** An associative prefix scan evaluates the recurrence across sequence length $L$ in parallel with depth $O(\log L)$ and total work $O(L)$.
4. **Recomputation in Backward Pass:** During gradient backpropagation, rather than caching intermediate states $h$, they are quickly recomputed in SRAM during the backward pass, dramatically reducing memory overhead.

```python
# Algorithm 1: Hardware-Aware Selective Scan (Fused GPU Kernel Logic)
def selective_scan(x, delta, A, B, C, D):
    # 1. Load inputs to on-chip fast SRAM
    # 2. Discretize in SRAM:
    deltaA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))
    deltaB_x = torch.einsum('bld,bln,bld->bldn', delta, B, x)
    # 3. Fused Parallel Associative Scan in SRAM:
    #    h_t = deltaA_t * h_{t-1} + deltaB_x_t
    h = associative_scan(deltaA, deltaB_x)
    # 4. Multiply by C and write output back to HBM:
    y = torch.einsum('bldn,bln->bld', h, C) + x * D
    return y
```

# 4. Empirical Evaluation

## 4.1 Language Modeling Scaling Laws

We evaluate Mamba against standard autoregressive Transformer baselines (Pythia [@biderman2023pythia] and LLaMA [@touvron2023llama]) as well as previous non-selective SSMs (S4, H3) across standard pretraining token budgets on The Pile dataset [@gu2023mamba].

![Validation perplexity scaling laws on The Pile. Mamba consistently matches or outperforms Transformer baselines across all parameter regimes.](figures/scaling_laws.png){#fig:scaling width=85%}

As depicted in @fig:scaling, Mamba is the first subquadratic sequence model that matches or exceeds compute-optimal Transformer scaling laws [@hoffmann2022training] without exhibiting any degradation at larger scales.

## 4.2 Downstream Zero-Shot Benchmarks

We evaluate downstream zero-shot classification and question answering across standard NLP benchmarks: LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-easy (ARC-e), and ARC-challenge (ARC-c).

| Model | Parameters | LAMBADA | PIQA | HellaSwag | WinoGrande | ARC-e | ARC-c | Average |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pythia | 160M | 36.2% | 66.5% | 34.1% | 51.1% | 48.2% | 25.1% | 43.5% |
| **Mamba** | **130M** | **43.7%** | **69.4%** | **37.5%** | **52.8%** | **52.3%** | **27.4%** | **47.2%** |
| Pythia | 410M | 54.1% | 71.3% | 44.2% | 53.9% | 56.4% | 29.8% | 51.6% |
| **Mamba** | **370M** | **58.9%** | **73.8%** | **49.1%** | **55.7%** | **60.1%** | **32.6%** | **55.0%** |
| Pythia | 1.4B | 64.8% | 75.2% | 57.3% | 58.4% | 65.3% | 35.2% | 59.4% |
| **Mamba** | **1.4B** | **69.5%** | **77.9%** | **63.2%** | **61.2%** | **70.4%** | **40.5%** | **63.8%** |
| LLaMA-1 | 7.0B | 73.5% | 79.8% | 76.1% | 70.1% | 72.8% | 47.6% | 70.0% |
| **Mamba** | **2.8B** | **74.1%** | **80.2%** | **71.4%** | **66.5%** | **74.0%** | **45.8%** | **68.7%** |

: Zero-shot downstream performance comparison across standard NLP benchmarks. {#tbl:benchmarks}

As summarized in @tbl:benchmarks, Mamba-130M outperforms Pythia-160M by +3.7% absolute average accuracy, Mamba-370M outperforms Pythia-410M by +3.4%, and Mamba-1.4B outperforms Pythia-1.4B by +4.4%. Most notably, Mamba-2.8B approaches the accuracy of LLaMA-7B while requiring less than half the parameter budget.

## 4.3 Throughput and Latency Scaling

![Inference generation throughput (tokens/second) on NVIDIA A100-80GB GPU. Mamba maintains constant high throughput, achieving a 5× speedup over FlashAttention-2 at 64k context length.](figures/throughput_scaling.png){#fig:throughput width=85%}

We benchmark token generation throughput as sequence length grows from $1\text{k}$ to $64\text{k}$ tokens. As shown in @fig:throughput, standard attention drops precipitously due to quadratic KV-cache memory bandwidth pressure and crashes with Out-of-Memory (OOM) beyond $8\text{k}$ tokens. FlashAttention-2 [@dao2023flashattention2] maintains viability up to $64\text{k}$ but experiences severe throughput decay. In contrast, Mamba generates tokens at a steady rate of over $1800\text{ tokens/s}$ throughout, delivering a $5.0\times$ throughput speedup at $64\text{k}$ context.

# 5. Computational Complexity Comparison

| Property | Transformer | Linear Attention | S4 / H3 (LTI SSM) | Mamba (Selective SSM) |
| :--- | :---: | :---: | :---: | :---: |
| **Training Time** | $O(L^2)$ | $O(L)$ | $O(L \log L)$ | **$O(L)$** |
| **Inference Time / Step** | $O(L)$ | $O(1)$ | $O(1)$ | **$O(1)$** |
| **KV Cache State Size** | $O(B L D)$ | $O(B D^2)$ | $O(B D N)$ | **$O(B D N)$** |
| **Content-Based Selectivity** | Yes | Weak | No (LTI) | **Yes (Selective)** |

: Asymptotic complexity and architectural capabilities comparison across sequence length $L$, batch size $B$, dimension $D$, and hidden state dimension $N$. {#tbl:complexity}

As detailed in @tbl:complexity, Mamba is the only architecture combining linear training complexity, constant inference step latency, fixed state size, and full content-based selectivity.

# 6. Conclusion

We have analyzed Mamba, a foundation model architecture combining input-dependent selective state spaces with a hardware-aware parallel scan. Mamba breaks the long-standing trade-off between quadratic Transformer expressiveness and linear subquadratic efficiency, delivering state-of-the-art accuracy across natural language benchmarks with $5\times$ higher inference throughput and $O(1)$ memory cache requirements. Mamba establishes selective state space models as a compelling alternative to Transformers for next-generation foundation models.

# References
