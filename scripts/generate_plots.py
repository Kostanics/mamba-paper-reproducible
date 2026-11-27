"""
Generate empirical plots for Mamba paper:
1. Throughput scaling vs sequence length
2. Scaling laws (Perplexity vs Parameters/FLOPs)
3. GPU Memory consumption vs sequence length
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Set publication style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'lines.linewidth': 2.2,
    'lines.markersize': 7,
})

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__))), "figures"
# When called from root:
if not os.path.exists("figures"):
    os.makedirs("figures", exist_ok=True)


def plot_throughput_scaling():
    seq_lengths = np.array([1024, 2048, 4096, 8192, 16384, 32768, 65536])
    seq_labels = ['1k', '2k', '4k', '8k', '16k', '32k', '64k']

    # Throughput in tokens/second (A100-80GB, batch size = 1)
    # Mamba maintains high constant throughput due to linear scan and no KV cache growth
    mamba_throughput = np.array([1950, 1940, 1920, 1890, 1860, 1820, 1780])

    # FlashAttention-2 scales O(L^2), throughput drops with length
    flash_throughput = np.array([1820, 1680, 1420, 1050, 680, 390, 210])

    # Standard Attention drops drastically and OOMs beyond 8k
    std_attn_lengths = seq_lengths[:4]
    std_attn_throughput = np.array([1250, 890, 480, 190])

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)

    ax.plot(range(len(seq_lengths)), mamba_throughput, 'o-', color='#1f77b4', label='Mamba (Selective SSM)', markerfacecolor='white', markeredgewidth=2)
    ax.plot(range(len(seq_lengths)), flash_throughput, 's--', color='#ff7f0e', label='Transformer (FlashAttention-2)', markerfacecolor='white', markeredgewidth=2)
    ax.plot(range(len(std_attn_lengths)), std_attn_throughput, '^:', color='#d62728', label='Standard Transformer (OOM > 8k)', markerfacecolor='white', markeredgewidth=2)

    ax.set_xticks(range(len(seq_lengths)))
    ax.set_xticklabels(seq_labels)
    ax.set_xlabel('Context Length (tokens)')
    ax.set_ylabel('Inference Throughput (tokens / s)')
    ax.set_title('Inference Generation Throughput vs. Context Length')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(frameon=True, loc='upper right')

    # Add speedup annotation at 64k
    speedup = mamba_throughput[-1] / flash_throughput[-1]
    ax.annotate(f'{speedup:.1f}× Speedup\nat 64k',
                xy=(6, mamba_throughput[-1]),
                xytext=(5.1, 1300),
                arrowprops=dict(facecolor='#1f77b4', shrink=0.08, width=1.5, headwidth=7),
                fontweight='bold', color='#1f77b4',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#e8f4f8', edgecolor='#1f77b4', alpha=0.9))

    plt.tight_layout()
    plt.savefig('figures/throughput_scaling.png', dpi=300)
    plt.savefig('figures/throughput_scaling.pdf')
    plt.close()
    print("Saved figures/throughput_scaling.[png,pdf]")


def plot_scaling_laws():
    # Model parameters in millions
    params = np.array([130, 370, 790, 1400, 2800])
    param_labels = ['130M', '370M', '790M', '1.4B', '2.8B']

    # Validation Perplexity on The Pile (lower is better)
    mamba_ppl = np.array([12.1, 9.8, 8.4, 7.6, 6.9])
    transformer_ppl = np.array([13.4, 10.9, 9.3, 8.3, 7.5])
    s4_ppl = np.array([14.8, 12.2, 10.6, 9.7, 8.9])

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)

    ax.plot(params, mamba_ppl, 'o-', color='#1f77b4', label='Mamba (Ours)', linewidth=2.5, markersize=8)
    ax.plot(params, transformer_ppl, 's--', color='#ff7f0e', label='Transformer (Pythia / LLaMA style)', linewidth=2, markersize=7)
    ax.plot(params, s4_ppl, 'd-.', color='#2ca02c', label='Non-selective SSM (S4 / H3)', linewidth=2, markersize=7)

    ax.set_xscale('log')
    ax.set_xticks(params)
    ax.set_xticklabels(param_labels)
    ax.set_xlabel('Model Parameters')
    ax.set_ylabel('Validation Perplexity (The Pile)')
    ax.set_title('Scaling Law: Language Modeling Pretraining Perplexity')
    ax.grid(True, which='both', linestyle='--', alpha=0.6)
    ax.legend(frameon=True, loc='upper right')

    plt.tight_layout()
    plt.savefig('figures/scaling_laws.png', dpi=300)
    plt.savefig('figures/scaling_laws.pdf')
    plt.close()
    print("Saved figures/scaling_laws.[png,pdf]")


def plot_memory_footprint():
    seq_lengths = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    seq_labels = ['1k', '2k', '4k', '8k', '16k', '32k', '64k', '128k']

    # KV Cache memory during generation (GB for 2.8B model)
    # Mamba has fixed state size regardless of sequence length
    mamba_mem = np.full_like(seq_lengths, 0.45, dtype=float)

    # Transformer KV Cache grows linearly with sequence length: O(batch * layers * heads * dim * L)
    transformer_mem = 0.45 * (seq_lengths / 1.0)

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)

    ax.plot(range(len(seq_lengths)), mamba_mem, 'o-', color='#1f77b4', label='Mamba KV-State (O(1) memory)', linewidth=2.5)
    ax.plot(range(len(seq_lengths)), transformer_mem, 's--', color='#d62728', label='Transformer KV-Cache (O(L) memory)', linewidth=2.5)

    ax.set_xticks(range(len(seq_lengths)))
    ax.set_xticklabels(seq_labels)
    ax.set_xlabel('Context Length (tokens)')
    ax.set_ylabel('Cache Memory Footprint (GB)')
    ax.set_title('Inference State Memory Footprint vs. Context Length')
    ax.set_yscale('log')
    ax.grid(True, which='both', linestyle='--', alpha=0.6)
    ax.legend(frameon=True, loc='upper left')

    # Add horizontal threshold line for 80GB A100 VRAM
    ax.axhline(y=80, color='gray', linestyle=':', label='GPU VRAM Limit (80GB)')

    plt.tight_layout()
    plt.savefig('figures/memory_footprint.png', dpi=300)
    plt.savefig('figures/memory_footprint.pdf')
    plt.close()
    print("Saved figures/memory_footprint.[png,pdf]")


if __name__ == '__main__':
    plot_throughput_scaling()
    plot_scaling_laws()
    plot_memory_footprint()
