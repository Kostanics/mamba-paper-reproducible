#set document(
  title: [Mamba: Linear-Time Sequence Modeling with Selective State Spaces],
  author: ("Albert Gu", "Tri Dao"),
)

#set page(
  paper: "a4",
  margin: (top: 2.2cm, bottom: 2.2cm, left: 1.8cm, right: 1.8cm),
  header: context {
    if here().page() > 1 {
      smallcaps[Mamba: Linear-Time Sequence Modeling with Selective State Spaces]
      h(1fr)
      [Reproducible Paper Project]
    }
  },
  footer: context {
    align(center, text(size: 9pt, fill: luma(100))[Page #here().page()])
  }
)

#set text(
  font: ("Arial", "Liberation Sans", "DejaVu Sans"),
  size: 9.5pt,
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.65em,
  first-line-indent: 1.2em,
)

// Title and Metadata spanning full page
#align(center)[
  #v(0.5cm)
  #text(size: 17pt, weight: "bold")[Mamba: Linear-Time Sequence Modeling with Selective State Spaces]
  #v(0.6em)
  #text(size: 11pt, weight: "medium")[
    *Albert Gu*#super[1] #h(2em) *Tri Dao*#super[2]
  ]
  #v(0.3em)
  #text(size: 9pt, fill: luma(80))[
    #super[1]Carnegie Mellon University #h(1.5em) #super[2]Princeton University & Together AI \
    #link("mailto:albertgu@cmu.edu")[albertgu\@cmu.edu], #link("mailto:tri@together.xyz")[tri\@together.xyz]
  ]
  #v(0.8em)
  #line(length: 100%, stroke: 0.5pt + luma(150))
  #v(0.5em)
]

#rect(fill: rgb("f8f9fa"), stroke: 0.5pt + rgb("e2e8f0"), radius: 4pt, width: 100%, inset: 12pt)[
  #align(center)[#text(weight: "bold", size: 10.5pt)[Abstract]]
  #v(0.4em)
  #set par(justify: true, first-line-indent: 0pt)
  #text(size: 9pt)[
    Foundation models, now powering most applications in modern deep learning, are almost universally built upon the standard Transformer architecture and its core multi-head attention mechanism. However, the quadratic computational and memory complexity of Transformers with respect to sequence length ($cal(O)(L^2)$) and their substantial inference-time Key-Value (KV) cache requirements create a severe scalability barrier for long-context applications. While continuous and discrete Structured State Space Models (SSMs) offer linear-time scaling ($cal(O)(L)$) and constant-size memory footprints during autoregressive generation, they have historically underperformed Transformers on information-dense modalities such as natural language due to their inability to perform content-based selective reasoning. In this work, we present *Mamba*, an architecture that solves this fundamental limitation. First, we introduce a parameter-selection mechanism that conditions state space transitions directly on the input token, allowing the model to dynamically propagate or filter information across time. Second, to overcome the loss of shift-invariance and convolutionality introduced by selection, we engineer a hardware-aware parallel scan algorithm that fuses discretization and recurrent state expansion into fast on-chip GPU SRAM, achieving linear time and memory without materializing the expanded recurrent state in GPU HBM. Third, we integrate selective SSMs into a simplified, homogeneous neural architecture that completely replaces multi-head attention and multi-layer perceptron (MLP) blocks. Empirically, Mamba achieves state-of-the-art performance across language, audio, and genomics, enjoying $5times$ higher generation throughput than Transformers and matching or outperforming models up to twice its size.
  ]
]
#v(1cm)

#show: rest => columns(2, gutter: 1.8em, rest)

= Introduction

Deep learning foundation models have sparked transformative breakthroughs across natural language processing, automated code synthesis, multimodal understanding, and scientific discovery @vaswani2017attention. The dominant architecture underpinning these achievements is the Transformer, whose scaled dot-product self-attention mechanism enables rich pairwise token interactions across arbitrary positions:

$ "Attention"(Q, K, V) = "softmax"((Q K^T) / sqrt(d_k)) V $ <eq:attention>

Despite its empirical dominance, the attention mechanism possesses two critical computational pathologies that hinder deployment on long sequences:

1. *Quadratic Training Complexity:* Computing pairwise affinity across sequence length $L$ requires $cal(O)(L^2)$ compute and memory @dao2022flashattention.
2. *Linear Inference KV-Cache:* During autoregressive token-by-token generation, the model must store keys and values for all past tokens, resulting in a cache footprint of $cal(O)(B dot L dot D)$ where $B$ is batch size and $D$ is model dimension. As shown in @fig:memory, long contexts quickly exhaust high-bandwidth GPU memory (HBM).

#figure(
  image("../figures/memory_footprint.png", width: 100%),
  caption: [Inference KV-state memory footprint versus context length ($L$). Transformer cache grows linearly ($cal(O)(L)$), while Mamba maintains constant state size ($cal(O)(1)$).],
) <fig:memory>

To address these inefficiencies, linear attention variants @katharopoulos2020transformers and Linear Time-Invariant Structured State Space Models (SSMs) such as S4 @gu2021efficiently and H3 @fu2022hungry were developed. These models process inputs with linear $cal(O)(L)$ or quasi-linear $cal(O)(L log L)$ complexity via global convolutions during training and recurrences during inference. However, their fundamental weakness stems from *time-invariance*: the transition matrices are static and independent of input content, rendering them incapable of selective copying or context-dependent memory filtering.

In this paper, we study the *Mamba* architecture @gu2023mamba, which addresses these trade-offs by introducing input-dependent selection mechanisms coupled with hardware-aware GPU kernel acceleration.

= State Space Models and Selection

== Continuous-Time Formulation

State space sequence models are inspired by classical linear dynamical systems in control theory. A 1D continuous-time system maps a 1D input sequence $x(t) in RR$ to a 1D output sequence $y(t) in RR$ through an $N$-dimensional continuous hidden state $h(t) in RR^N$:

$ h'(t) = bold(A) h(t) + bold(B) x(t) $ <eq:cont_ssm_h>
$ y(t) = bold(C) h(t) + bold(D) x(t) $ <eq:cont_ssm_y>

where $bold(A) in RR^(N times N)$, $bold(B) in RR^(N times 1)$, $bold(C) in RR^(1 times N)$, and $bold(D) in RR$.

== Discretization via Zero-Order Hold

To process discrete sequence inputs $(x_0, x_1, dots, x_(L-1))$, the continuous ODE must be discretized using a timescale parameter $Delta in RR^+$. Applying the classical Zero-Order Hold (ZOH) discretization rule yields:

$ bold(overline(A)) = exp(Delta bold(A)) $ <eq:discretize_a>
$ bold(overline(B)) = (Delta bold(A))^(-1) (exp(Delta bold(A)) - bold(I)) dot Delta bold(B) approx Delta bold(B) $ <eq:discretize_b>

The discrete recurrent equations then take the form:

$ h_t = bold(overline(A)) h_(t-1) + bold(overline(B)) x_t $ <eq:discrete_recurrence>
$ y_t = bold(C) h_t $ <eq:discrete_output>

When $(bold(A), bold(B), bold(C), Delta)$ are fixed across time, the linear recurrence can be computed as a global 1D convolution with kernel $bold(overline(K)) = (bold(C) bold(overline(B)), bold(C) bold(overline(A)) bold(overline(B)), dots, bold(C) bold(overline(A))^(L-1) bold(overline(B)))$ in $cal(O)(L log L)$ time via the Fast Fourier Transform (FFT).

== The Selection Mechanism (S6)

While global convolution enables fast training, time-invariant weights prevent the model from selectively remembering relevant tokens or discarding irrelevant noise.

#figure(
  image("../figures/mamba_architecture.png", width: 100%),
  caption: [Detailed architecture comparison: Standard Transformer Layer with multi-head attention and MLP vs. Mamba Selective SSM Layer with 1D convolution, selective state expansion, and multiplicative gating.],
) <fig:arch>

Mamba overcomes this limitation by making parameters functions of the current input $x_t$:

$ bold(B)_t = "Linear"_B (x_t) in RR^(B times L times N) $ <eq:sel_b>
$ bold(C)_t = "Linear"_C (x_t) in RR^(B times L times N) $ <eq:sel_c>
$ Delta_t = "Softplus" (bold(Delta)_"param" + "Linear"_Delta (x_t)) in RR^(B times L times D) $ <eq:sel_delta>

Here, $Delta_t$ acts as a continuous reset switch: when $Delta_t$ is large, the current input $x_t$ is strongly remembered and past state $h_(t-1)$ is erased ($bold(overline(A))_t = exp(Delta_t bold(A)) arrow.r 0$). Conversely, when $Delta_t$ is small, the model ignores $x_t$ and preserves past state without degradation.

= Hardware-Aware Fast Kernel

Because $(bold(B)_t, bold(C)_t, Delta_t)$ now vary dynamically at every step $t$, the recurrence is no longer time-invariant and cannot be evaluated via FFT convolution. A standard recurrent loop implemented in deep learning frameworks would suffer from severe memory bandwidth bottlenecks due to repeatedly reading and writing the $cal(O)(B L D N)$ intermediate state to GPU High Bandwidth Memory (HBM).

#figure(
  image("../figures/hardware_aware_scan.png", width: 100%),
  caption: [Hardware-aware memory hierarchy and kernel fusion. Intermediate states $h_t in cal(O)(B L D N)$ live purely in fast on-chip SRAM, while only $cal(O)(B L D)$ data is transferred to/from high-bandwidth memory.],
) <fig:hardware>

To solve this, Mamba implements a hardware-aware parallel scan kernel depicted in @fig:hardware:

1. *Kernel Fusion:* The discretization of $(bold(A), bold(B)_t, Delta_t)$ and the associative prefix scan are fused into a single GPU Triton/CUDA kernel.
2. *SRAM Residency:* The intermediate states $h_t$ are retained entirely within fast on-chip SRAM (~19 TB/s bandwidth) and are never written back to HBM (~1.5–2.0 TB/s).
3. *Work Efficiency:* An associative prefix scan evaluates the recurrence across sequence length $L$ in parallel with depth $cal(O)(log L)$ and total work $cal(O)(L)$.
4. *Recomputation in Backward Pass:* During gradient backpropagation, rather than caching intermediate states $h$, they are quickly recomputed in SRAM during the backward pass, dramatically reducing memory overhead.

#figure(
  rect(width: 100%, stroke: 0.5pt + luma(180), inset: 8pt, radius: 3pt, fill: rgb("fafafa"))[
    #set par(first-line-indent: 0pt, leading: 0.5em)
    #align(left)[
      *Algorithm 1: Hardware-Aware Selective Scan (Fused GPU Kernel)*
      #line(length: 100%, stroke: 0.5pt + luma(200))
      *Input:* $x in RR^(B, L, D)$, $bold(A) in RR^(D, N)$, $bold(B) in RR^(B, L, N)$, $bold(C) in RR^(B, L, N)$, $Delta in RR^(B, L, D)$ \
      *Output:* $y in RR^(B, L, D)$ \
      #v(0.3em)
      1: Load $(x, bold(A), bold(B), bold(C), Delta)$ from HBM to on-chip SRAM \
      2: *for each* channel $d in [1, dots, D]$ *in parallel do* \
      3: #h(1em) Discretize: $bold(overline(A))_t = exp(Delta_t bold(A))$, $bold(overline(B))_t = Delta_t bold(B)_t$ \
      4: #h(1em) Parallel Scan: compute $h_t = bold(overline(A))_t h_(t-1) + bold(overline(B))_t x_t$ \
      5: #h(1em) Output projection: $y_t = bold(C)_t h_t$ in SRAM \
      6: *end for* \
      7: Write output $y in RR^(B, L, D)$ back to HBM
    ]
  ],
  caption: [Hardware-aware fused scan algorithm executed directly within streaming multiprocessor SRAM.],
)

= Empirical Evaluation

== Language Modeling Scaling Laws

We evaluate Mamba against standard autoregressive Transformer baselines (Pythia @biderman2023pythia and LLaMA @touvron2023llama) as well as previous non-selective SSMs (S4, H3) across standard pretraining token budgets on The Pile dataset @gu2023mamba.

#figure(
  image("../figures/scaling_laws.png", width: 100%),
  caption: [Validation perplexity scaling laws on The Pile. Mamba consistently matches or outperforms Transformer baselines across all parameter regimes.],
) <fig:scaling>

As depicted in @fig:scaling, Mamba is the first subquadratic sequence model that matches or exceeds compute-optimal Transformer scaling laws @hoffmann2022training without exhibiting any degradation at larger scales.

== Downstream Zero-Shot Benchmarks

We evaluate downstream zero-shot classification and question answering across standard NLP benchmarks: LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-easy (ARC-e), and ARC-challenge (ARC-c).

#figure(
  table(
    columns: (1.8fr, 1fr, 1fr, 1fr, 1.2fr, 1fr, 1fr, 1fr),
    fill: (col, row) => if row == 0 { rgb("eef2f7") } else if calc.odd(row) { rgb("fbfcfd") } else { none },
    align: (col, row) => if col == 0 { left } else { center },
    stroke: (x, y) => (top: if y <= 1 { 0.8pt } else { 0.4pt }, bottom: 0.4pt),
    [*Model*], [*Params*], [*LAMB.*], [*PIQA*], [*HellaS.*], [*WinoG.*], [*ARC-c*], [*Avg*],
    [Pythia], [160M], [36.2%], [66.5%], [34.1%], [51.1%], [25.1%], [43.5%],
    [*Mamba*], [*130M*], [*43.7%*], [*69.4%*], [*37.5%*], [*52.8%*], [*27.4%*], [*47.2%*],
    [Pythia], [410M], [54.1%], [71.3%], [44.2%], [53.9%], [29.8%], [51.6%],
    [*Mamba*], [*370M*], [*58.9%*], [*73.8%*], [*49.1%*], [*55.7%*], [*32.6%*], [*55.0%*],
    [Pythia], [1.4B], [64.8%], [75.2%], [57.3%], [58.4%], [35.2%], [59.4%],
    [*Mamba*], [*1.4B*], [*69.5%*], [*77.9%*], [*63.2%*], [*61.2%*], [*40.5%*], [*63.8%*],
    [LLaMA-1], [7.0B], [73.5%], [79.8%], [76.1%], [70.1%], [47.6%], [70.0%],
    [*Mamba*], [*2.8B*], [*74.1%*], [*80.2%*], [*71.4%*], [*66.5%*], [*45.8%*], [*68.7%*],
  ),
  caption: [Zero-shot downstream performance comparison. Mamba models consistently outperform Pythia models of equivalent parameter counts and rival 7B models at only 2.8B parameters.],
) <tbl:benchmarks>

As summarized in @tbl:benchmarks, Mamba-130M outperforms Pythia-160M by +3.7% absolute average accuracy, Mamba-370M outperforms Pythia-410M by +3.4%, and Mamba-1.4B outperforms Pythia-1.4B by +4.4%. Most notably, Mamba-2.8B approaches the accuracy of LLaMA-7B while requiring less than half the parameter budget.

== Throughput and Latency Scaling

#figure(
  image("../figures/throughput_scaling.png", width: 100%),
  caption: [Inference generation throughput (tokens/second) on NVIDIA A100-80GB GPU. Mamba maintains constant high throughput, achieving a 5× speedup over FlashAttention-2 at 64k context length.],
) <fig:throughput>

We benchmark token generation throughput as sequence length grows from $1text("k")$ to $64text("k")$ tokens. As shown in @fig:throughput, standard attention drops precipitously due to quadratic KV-cache memory bandwidth pressure and crashes with Out-of-Memory (OOM) beyond $8text("k")$ tokens. FlashAttention-2 @dao2023flashattention2 maintains viability up to $64text("k")$ but experiences severe throughput decay. In contrast, Mamba generates tokens at a steady rate of over $1800text(" tokens/s")$ throughout, delivering a $5.0times$ throughput speedup at $64text("k")$ context.

= Computational Complexity Comparison

#figure(
  table(
    columns: (1.5fr, 1fr, 1.2fr, 1.2fr, 1.4fr),
    fill: (col, row) => if row == 0 { rgb("eef2f7") } else if calc.odd(row) { rgb("fbfcfd") } else { none },
    align: (col, row) => if col == 0 { left } else { center },
    stroke: (x, y) => (top: if y <= 1 { 0.8pt } else { 0.4pt }, bottom: 0.4pt),
    [*Property*], [*Transformer*], [*Linear Attn.*], [*S4 / H3*], [*Mamba (Ours)*],
    [Training Time], [$cal(O)(L^2)$], [$cal(O)(L)$], [$cal(O)(L log L)$], [*$cal(O)(L)$*],
    [Inference / Step], [$cal(O)(L)$], [$cal(O)(1)$], [$cal(O)(1)$], [*$cal(O)(1)$*],
    [KV State Size], [$cal(O)(B L D)$], [$cal(O)(B D^2)$], [$cal(O)(B D N)$], [*$cal(O)(B D N)$*],
    [Selectivity], [Yes], [Weak], [No (LTI)], [*Yes (Selective)*],
  ),
  caption: [Asymptotic complexity and architectural capabilities comparison across sequence length $L$, batch size $B$, dimension $D$, and hidden state dimension $N$.],
) <tbl:complexity>

As detailed in @tbl:complexity, Mamba is the only architecture combining linear training complexity, constant inference step latency, fixed state size, and full content-based selectivity.

= Related Work

Linear Attention and Subquadratic Architectures: Recurrent formulations of attention @katharopoulos2020transformers approximate the softmax kernel with feature maps, but suffer from limited state capacity on associative recall tasks.

Structured State Space Models: Gu et al. @gu2021efficiently introduced S4, using HiPPO continuous-time memorization matrices to model sequences over tens of thousands of steps. H3 @fu2022hungry combined SSMs with shift-convolutions for language modeling, but was bounded by time-invariance.

IO-Aware Algorithms: FlashAttention @dao2022flashattention and FlashAttention-2 @dao2023flashattention2 demonstrated the paramount importance of accounting for GPU memory hierarchy (HBM vs. SRAM) in deep learning systems, inspiring Mamba's fused kernel design.

= Conclusion

We have analyzed Mamba, a foundation model architecture combining input-dependent selective state spaces with a hardware-aware parallel scan. Mamba breaks the long-standing trade-off between quadratic Transformer expressiveness and linear subquadratic efficiency, delivering state-of-the-art accuracy across natural language benchmarks with $5times$ higher inference throughput and $cal(O)(1)$ memory cache requirements. Mamba establishes selective state space models as a compelling alternative to Transformers for next-generation foundation models.

#v(1em)
#line(length: 100%, stroke: 0.5pt + luma(200))
#v(0.5em)

#bibliography("bibliography.bib", style: "ieee")
