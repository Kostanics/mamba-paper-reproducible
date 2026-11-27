"""
Generate empirical plots for Mamba scientific paper:
Outputs vector PDF plots directly into fig/ directory matching the paper figures.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fig")
os.makedirs(FIG_DIR, exist_ok=True)

# Publication styling
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8.5,
    'figure.titlesize': 12,
    'lines.linewidth': 1.8,
    'lines.markersize': 5,
})


def plot_induction():
    # Figure 2 / Table 2: Induction Heads Extrapolation
    x_lens = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    
    mha_abs = [1.0, 0.996, 1.0, 0.586, 0.266, 0.188, 0.098, 0.109, 0.078, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    mha_rope = [1.0, 1.0, 1.0, 0.836, 0.313, 0.184, 0.086, 0.090, 0.055, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    mha_xpos = [1.0, 1.0, 1.0, 0.996, 0.676, 0.254, 0.070, 0.090, 0.078, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    h3 = [1.0, 1.0, 1.0, 0.809, 0.395, 0.238, 0.148, 0.082, 0.059, 0.066, 0.082, 0.047, 0.082, 0.063, 0.074]
    hyena = [0.977, 1.0, 1.0, 1.0, 0.441, 0.125, 0.066, 0.051, 0.070, 0.059, 0.066, 0.066, 0.059, 0.063, 0.098]
    mamba = [1.0] * len(x_lens)

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(x_lens, mha_abs, label='MHA-Absolute', color='#1f77b4')
    ax.plot(x_lens, mha_rope, label='MHA-RoPE', color='#ff7f0e')
    ax.plot(x_lens, mha_xpos, label='MHA-xPos', color='#2ca02c')
    ax.plot(x_lens, h3, label='H3', color='#d62728')
    ax.plot(x_lens, hyena, label='Hyena', color='#9467bd')
    ax.plot(x_lens, mamba, label='Mamba', color='#8c564b', lw=2.2)
    ax.axhline(y=1/16, color='gray', linestyle=':', label='Random')
    ax.axvline(x=256, color='gray', linestyle='--', label='Train Length')

    ax.set_xscale('log')
    ax.set_xlabel('Test Sequence Length')
    ax.set_ylabel('Accuracy')
    ax.set_title('Induction Heads Extrapolation')
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc='center right', frameon=True, fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'induction.pdf')
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")


def plot_efficiency():
    # Figure 8 (Left): SSM Scan vs Conv vs Attention
    seq_lens = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]
    x_ticks = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288]
    x_labels = ['512', '1k', '2k', '4k', '8k', '16k', '32k', '64k', '128k', '256k', '512k']

    flash_attn = [0.35, 0.72, 1.5, 3.8, 12.0, 45.0, 175.0, np.nan, np.nan, np.nan, np.nan]
    conv = [0.45, 0.90, 1.9, 4.0, 8.5, 18.0, 38.0, 80.0, 170.0, 360.0, 780.0]
    scan_pytorch = [3.2, 6.5, 13.5, 28.0, 60.0, 125.0, 260.0, 540.0, np.nan, np.nan, np.nan]
    scan_ours = [0.12, 0.22, 0.42, 0.85, 1.7, 3.5, 7.1, 14.5, 29.5, 60.0, 122.0]

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(seq_lens, flash_attn, 'o-', label='FlashAttention-2', color='#1f77b4')
    ax.plot(seq_lens, conv, 's-', label='Convolution', color='#2ca02c')
    ax.plot(seq_lens, scan_pytorch, '^-', label='Scan (PyTorch)', color='#9467bd')
    ax.plot(seq_lens, scan_ours, 'd-', label='Scan (ours)', color='#d62728', lw=2.2)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=45)
    ax.set_xlabel('Sequence length')
    ax.set_ylabel('Time (ms)')
    ax.set_title('Scan vs Convolution vs Attention time (A100 80GB PCIe)')
    ax.legend(loc='upper left', frameon=True, fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'ssm_scan.pdf')
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

    # Figure 8 (Right): Inference throughput on A100
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    mamba_1_4 = [140, 247, 441, 744, 1089, 1445, 1688, 1814]
    trans_1_3 = [79, 132, 199, 265, 323, 364, 0, 0]
    mamba_6_9 = [58, 101, 172, 261, 364, 443, 490, 515]
    trans_6_7 = [46, 66, 91, 109, 120, 0, 0, 0]

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    x = np.arange(len(batch_sizes))
    width = 0.2

    ax.bar(x - 1.5*width, mamba_1_4, width, label='Mamba 1.4B', color='#4a90e2')
    ax.bar(x - 0.5*width, trans_1_3, width, label='Transformer 1.3B', color='#9013fe')
    ax.bar(x + 0.5*width, mamba_6_9, width, label='Mamba 6.9B', color='#50e3c2')
    ax.bar(x + 1.5*width, trans_6_7, width, label='Transformer 6.7B', color='#f5a623')

    ax.set_xticks(x)
    ax.set_xticklabels(batch_sizes)
    ax.set_xlabel('Batch size')
    ax.set_ylabel('Throughput (tokens / s)')
    ax.set_title('Inference throughput on A100 80GB (prompt length 2048)')
    ax.legend(loc='upper left', frameon=True, fontsize=8)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path2 = os.path.join(FIG_DIR, 'mamba_inference.pdf')
    plt.savefig(out_path2)
    plt.close()
    print(f"Generated {out_path2}")


def plot_scaling_laws():
    # Figure 4: Scaling Laws on The Pile (2048 and 8192)
    flops = np.array([2e19, 5e19, 1.5e20, 3e20])
    
    # 2048 context
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(flops, [12.5, 10.2, 8.8, 7.9], 'o-', label='Hyena', color='#4a90e2')
    ax.plot(flops, [12.0, 9.8, 8.5, 7.6], 's-', label='RWKV', color='#e74c3c')
    ax.plot(flops, [11.8, 9.5, 8.2, 7.3], '^-', label='Transformer', color='#f39c12')
    ax.plot(flops, [11.5, 9.2, 8.0, 7.1], 'v-', label='RetNet', color='#16a085')
    ax.plot(flops, [11.2, 9.0, 7.8, 6.9], 'd-', label='H3++', color='#27ae60')
    ax.plot(flops, [10.8, 8.7, 7.5, 6.6], 'x-', label='Transformer++', color='#8e44ad')
    ax.plot(flops, [10.5, 8.4, 7.2, 6.3], '*-', label='Mamba', color='#2c3e50', lw=2.2)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('FLOPs (log scale)')
    ax.set_ylabel('Perplexity (log scale)')
    ax.set_title('Scaling Laws on The Pile (Sequence Length 2048)')
    ax.legend(loc='upper right', frameon=True, fontsize=8)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'pile_2k.pdf')
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

    # 8192 context
    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(flops, [13.2, 10.8, 9.2, 8.3], 'o-', label='Hyena', color='#4a90e2')
    ax.plot(flops, [12.6, 10.3, 8.9, 8.0], '^-', label='Transformer', color='#f39c12')
    ax.plot(flops, [11.9, 9.6, 8.3, 7.4], 'd-', label='H3++', color='#27ae60')
    ax.plot(flops, [11.4, 9.1, 7.9, 7.0], 'x-', label='Transformer++', color='#8e44ad')
    ax.plot(flops, [11.0, 8.8, 7.6, 6.7], '*-', label='Mamba', color='#2c3e50', lw=2.2)

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('FLOPs (log scale)')
    ax.set_ylabel('Perplexity (log scale)')
    ax.set_title('Scaling Laws on The Pile (Sequence Length 8192)')
    ax.legend(loc='upper right', frameon=True, fontsize=8)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path2 = os.path.join(FIG_DIR, 'pile_8k.pdf')
    plt.savefig(out_path2)
    plt.close()
    print(f"Generated {out_path2}")


def plot_dna():
    # Figure 5 Left: DNA Model Size scaling
    params = np.array([2.5e5, 7e5, 1.4e6, 3.5e6, 7e6, 1.9e7, 4e7])
    hyena_ppl = [3.12, 3.05, 2.98, 2.92, 2.87, 2.82, 2.78]
    mamba_ppl = [3.08, 2.99, 2.91, 2.85, 2.80, 2.75, 2.71]
    trans_ppl = [3.14, 3.07, 3.00, 2.93, 2.88, 2.83, 2.79]

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(params, hyena_ppl, 'o-', label='HyenaDNA', color='#1f77b4')
    ax.plot(params, mamba_ppl, 's-', label='Mamba', color='#d62728', lw=2.0)
    ax.plot(params, trans_ppl, '^-', label='Transformer++', color='#2ca02c')

    ax.set_xscale('log')
    ax.set_xlabel('Parameters (log scale)')
    ax.set_ylabel('Perplexity')
    ax.set_title('Scaling Laws on the Human Genome (HG38)')
    ax.legend(loc='upper right', frameon=True, fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'dna_scaling.pdf')
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

    # Figure 5 Right: DNA Context Length scaling
    seq_lens = [1024, 4096, 16384, 65536, 262144, 1048576]
    hyena_len = [2.94, 2.93, 2.94, 2.95, 2.97, 3.01]
    mamba_1_4 = [2.88, 2.87, 2.86, 2.86, 2.85, 2.85]
    mamba_7m = [2.76, 2.75, 2.74, 2.74, 2.73, 2.73]

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(seq_lens, hyena_len, 'o-', label='HyenaDNA 1.4M', color='#1f77b4')
    ax.plot(seq_lens, mamba_1_4, 's-', label='Mamba 1.4M', color='#ff7f0e')
    ax.plot(seq_lens, mamba_7m, '^-', label='Mamba 7M', color='#2ca02c')

    ax.set_xscale('log')
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Perplexity')
    ax.set_title('Scaling Laws - Sequence Length (HG38)')
    ax.legend(loc='upper left', frameon=True, fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path2 = os.path.join(FIG_DIR, 'dna_length.pdf')
    plt.savefig(out_path2)
    plt.close()
    print(f"Generated {out_path2}")


def plot_audio():
    # Figure 7: Audio Pretraining
    seq_lens = [8192, 16384, 32768, 65536, 131072, 262144, 524288, 960000]
    s4_bpb = [1.47, 1.44, 1.41, 1.38, 1.37, 1.36, 1.35, 1.355]
    mamba_bpb = [1.44, 1.40, 1.37, 1.34, 1.32, 1.31, 1.30, 1.305]

    fig, ax = plt.subplots(figsize=(5.5, 3.8), dpi=300)
    ax.plot(seq_lens, s4_bpb, 'o-', label='S4+FFN', color='#1f77b4')
    ax.plot(seq_lens, mamba_bpb, 's-', label='Mamba', color='#ff7f0e', lw=2.0)

    ax.set_xscale('log')
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Bits Per Byte')
    ax.set_title('Scaling Laws - Sequence Length (YouTubeMix)')
    ax.legend(loc='upper right', frameon=True, fontsize=8)
    ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, 'youtubemix.pdf')
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")


if __name__ == '__main__':
    plot_induction()
    plot_efficiency()
    plot_scaling_laws()
    plot_dna()
    plot_audio()
