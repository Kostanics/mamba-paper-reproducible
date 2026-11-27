"""
Generate architecture diagrams and memory hierarchy diagrams for Mamba paper:
1. Transformer block vs Mamba block architecture
2. Hardware-aware memory hierarchy and kernel fusion
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

if not os.path.exists("figures"):
    os.makedirs("figures", exist_ok=True)


def draw_architecture_comparison():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 6.2), dpi=300)
    fig.patch.set_facecolor('white')

    # Styles
    box_props_trans = dict(boxstyle="round,pad=0.5", facecolor="#fff2cc", edgecolor="#d6b656", linewidth=1.5)
    box_props_mamba = dict(boxstyle="round,pad=0.5", facecolor="#dae8fc", edgecolor="#6c8ebf", linewidth=1.5)
    box_props_ssm   = dict(boxstyle="round,pad=0.5", facecolor="#d5e8d4", edgecolor="#82b366", linewidth=2.0)
    box_props_norm  = dict(boxstyle="round,pad=0.3", facecolor="#f5f5f5", edgecolor="#666666", linewidth=1.2)
    arrow_props     = dict(facecolor='#333333', edgecolor='#333333', arrowstyle="->", lw=1.5)

    # ------------------ 1. Transformer Block ------------------
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 14)
    ax1.axis('off')
    ax1.set_title("Standard Transformer Layer", fontsize=13, fontweight='bold', pad=15)

    # Elements
    ax1.text(5, 0.8, "Input Token $x_t$\n(B, L, D)", ha="center", va="center", bbox=box_props_norm, fontsize=10)
    ax1.annotate("", xy=(5, 2.3), xytext=(5, 1.4), arrowprops=arrow_props)

    ax1.text(5, 2.8, "LayerNorm / RMSNorm", ha="center", va="center", bbox=box_props_norm, fontsize=10)
    ax1.annotate("", xy=(5, 4.3), xytext=(5, 3.4), arrowprops=arrow_props)

    ax1.text(5, 5.0, "Multi-Head Self-Attention\n$O(L^2)$ Memory & Compute\n(Softmax($QK^T / \\sqrt{d}$) $V$)", 
             ha="center", va="center", bbox=box_props_trans, fontsize=10)
    ax1.annotate("", xy=(5, 6.7), xytext=(5, 5.9), arrowprops=arrow_props)

    ax1.text(5, 7.3, "+ Residual Connection", ha="center", va="center", bbox=box_props_norm, fontsize=10)
    ax1.annotate("", xy=(5, 8.5), xytext=(5, 7.8), arrowprops=arrow_props)

    ax1.text(5, 9.2, "LayerNorm / RMSNorm", ha="center", va="center", bbox=box_props_norm, fontsize=10)
    ax1.annotate("", xy=(5, 10.4), xytext=(5, 9.7), arrowprops=arrow_props)

    ax1.text(5, 11.2, "Feed-Forward MLP Network\n$4D$ Projection + GeLU", 
             ha="center", va="center", bbox=box_props_trans, fontsize=10)
    ax1.annotate("", xy=(5, 12.8), xytext=(5, 12.1), arrowprops=arrow_props)

    ax1.text(5, 13.3, "Output Representation $y_t$", ha="center", va="center", bbox=box_props_norm, fontsize=10, fontweight='bold')

    # Residual arrows
    ax1.plot([2.5, 2.5], [1.4, 7.3], color='#333333', lw=1.5, linestyle='--')
    ax1.annotate("", xy=(3.5, 7.3), xytext=(2.5, 7.3), arrowprops=arrow_props)

    ax1.plot([2.5, 2.5], [7.8, 13.3], color='#333333', lw=1.5, linestyle='--')
    ax1.annotate("", xy=(3.2, 13.3), xytext=(2.5, 13.3), arrowprops=arrow_props)


    # ------------------ 2. Mamba Block ------------------
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 14)
    ax2.axis('off')
    ax2.set_title("Mamba Selective SSM Block", fontsize=13, fontweight='bold', pad=15)

    ax2.text(5, 0.8, "Input Sequence $x$\n(B, L, D)", ha="center", va="center", bbox=box_props_norm, fontsize=10)
    ax2.annotate("", xy=(5, 2.2), xytext=(5, 1.4), arrowprops=arrow_props)

    ax2.text(5, 2.6, "RMSNorm", ha="center", va="center", bbox=box_props_norm, fontsize=10)
    ax2.annotate("", xy=(5, 3.8), xytext=(5, 3.1), arrowprops=arrow_props)

    # Branching
    ax2.text(3, 4.4, "Linear ($D \\to E D$)", ha="center", va="center", bbox=box_props_mamba, fontsize=9.5)
    ax2.text(7.5, 4.4, "Gating Linear", ha="center", va="center", bbox=box_props_mamba, fontsize=9.5)

    ax2.plot([5, 3], [3.8, 4.0], color='#333333', lw=1.5)
    ax2.plot([5, 7.5], [3.8, 4.0], color='#333333', lw=1.5)

    # Left branch (SSM computation)
    ax2.annotate("", xy=(3, 5.7), xytext=(3, 4.8), arrowprops=arrow_props)
    ax2.text(3, 6.2, "1D Conv ($k=4$) + SiLU", ha="center", va="center", bbox=box_props_mamba, fontsize=9.5)

    ax2.annotate("", xy=(3, 7.5), xytext=(3, 6.7), arrowprops=arrow_props)
    ax2.text(3, 8.4, "Selective SSM (S6)\n$s_B(x), s_C(x), s_\\Delta(x)$\nFused Kernel Scan $O(L)$", 
             ha="center", va="center", bbox=box_props_ssm, fontsize=10, fontweight='bold')

    # Right branch (Gating)
    ax2.annotate("", xy=(7.5, 8.0), xytext=(7.5, 4.8), arrowprops=arrow_props)
    ax2.text(7.5, 8.4, "SiLU Activation\nGate", ha="center", va="center", bbox=box_props_mamba, fontsize=9.5)

    # Multiplicative Gating
    ax2.plot([3, 5], [9.3, 10.3], color='#333333', lw=1.5)
    ax2.plot([7.5, 5], [9.0, 10.3], color='#333333', lw=1.5)
    ax2.text(5, 10.5, r"$\bigotimes$ Gated Elementwise Product", ha="center", va="center", 
             bbox=dict(boxstyle="circle,pad=0.3", facecolor="#ffe6cc", edgecolor="#d79b00", linewidth=1.5), fontsize=10)

    ax2.annotate("", xy=(5, 11.7), xytext=(5, 11.0), arrowprops=arrow_props)
    ax2.text(5, 12.0, "Linear Projection ($E D \\to D$)", ha="center", va="center", bbox=box_props_mamba, fontsize=10)

    ax2.annotate("", xy=(5, 13.0), xytext=(5, 12.4), arrowprops=arrow_props)
    ax2.text(5, 13.4, "Output Sequence $y$ (+ Residual)", ha="center", va="center", bbox=box_props_norm, fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig('figures/mamba_architecture.png', dpi=300)
    plt.savefig('figures/mamba_architecture.pdf')
    plt.close()
    print("Saved figures/mamba_architecture.[png,pdf]")


def draw_hardware_aware_scan():
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title("Hardware-Aware Parallel Selective Scan (GPU Memory Hierarchy)", fontsize=13, fontweight='bold', pad=15)

    # GPU HBM Memory Box
    hbm_rect = patches.FancyBboxPatch((0.5, 5.0), 11.0, 2.3, boxstyle="round,pad=0.3", 
                                      facecolor="#f8cecc", edgecolor="#b85450", linewidth=2)
    ax.add_patch(hbm_rect)
    ax.text(6.0, 6.8, "High Bandwidth Memory (HBM / GPU DRAM) ~ 1.5 - 2.0 TB/s", 
            ha="center", va="center", fontsize=11, fontweight='bold', color="#900")
    ax.text(6.0, 5.8, "Parameters & Inputs loaded once: (A, B, C, Delta, x) in O(B L D)\n"
                      "Standard approach writes intermediate states h in O(B L D N) back to HBM -> IO Bottleneck!",
            ha="center", va="center", fontsize=9.5)

    # GPU On-Chip SRAM Box
    sram_rect = patches.FancyBboxPatch((1.5, 0.8), 9.0, 2.6, boxstyle="round,pad=0.3", 
                                       facecolor="#d5e8d4", edgecolor="#82b366", linewidth=2)
    ax.add_patch(sram_rect)
    ax.text(6.0, 2.9, "Fast On-Chip SRAM (GPU Streaming Multiprocessors) ~ 19 TB/s", 
            ha="center", va="center", fontsize=11, fontweight='bold', color="#274e13")
    ax.text(6.0, 1.7, "Fused Kernel: Discretization + Parallel Associative Prefix Scan\n"
                      "Discretize: A_bar = exp(Delta * A),  B_bar = Delta * B\n"
                      "Scan recurrence: h_t = A_bar * h_{t-1} + B_bar * x_t,  then y_t = C_t * h_t\n"
                      "Hidden states h_t live purely in SRAM and are never written to HBM!",
            ha="center", va="center", fontsize=9.5)

    # Bidirectional arrows between HBM and SRAM
    arrow_down = patches.FancyArrow(4.0, 5.0, 0, -1.3, width=0.15, head_width=0.4, head_length=0.3, 
                                     facecolor='#1f77b4', edgecolor='#0b5394')
    ax.add_patch(arrow_down)
    ax.text(3.0, 4.2, "Read Inputs\nO(B L D)", ha="center", va="center", fontsize=9.5, fontweight='bold', color="#0b5394")

    arrow_up = patches.FancyArrow(8.0, 3.4, 0, 1.3, width=0.15, head_width=0.4, head_length=0.3, 
                                   facecolor='#2ca02c', edgecolor='#274e13')
    ax.add_patch(arrow_up)
    ax.text(9.0, 4.2, "Write Outputs y\nO(B L D)", ha="center", va="center", fontsize=9.5, fontweight='bold', color="#274e13")

    plt.tight_layout()
    plt.savefig('figures/hardware_aware_scan.png', dpi=300)
    plt.savefig('figures/hardware_aware_scan.pdf')
    plt.close()
    print("Saved figures/hardware_aware_scan.[png,pdf]")


if __name__ == '__main__':
    draw_architecture_comparison()
    draw_hardware_aware_scan()
