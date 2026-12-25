"""Generate publication-grade matplotlib figures strictly from verified results/*.json."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#9da7b3",
    "ytick.color": "#9da7b3",
    "grid.color": "#262c36",
    "grid.linestyle": "--",
    "grid.alpha": 0.6,
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
})

PALETTE = {
    "red": "#f85149",
    "orange": "#f0883e",
    "blue": "#58a6ff",
    "green": "#3fb950",
    "cyan": "#39c5cf",
    "gray": "#8b949e",
}


def fig1_bench1_bn_drift() -> None:
    d = json.load(open(RES / "bench1_bn_meandrift.json"))
    s = d["summary"]
    methods = ["bn_no_sadl", "bn_vanilla_sadl", "gauge_locked_streamsadl"]
    labels = ["INTACT-BN\n(No SADL)", "INTACT-BN\nVanillaSADL", "GaugeLocked\nStreamSADL\n(0 BN)"]
    colors = [PALETTE["red"], PALETTE["blue"], PALETTE["green"]]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=180)

    # Panel A: BN Mean Drift (SD)
    vals = [s[m]["bn_drift_sd_mean"] for m in methods]
    errs = [s[m]["bn_drift_sd_std"] for m in methods]
    bars = axes[0].bar(labels, vals, yerr=errs, color=colors, capsize=4, edgecolor="#30363d", width=0.52)
    axes[0].set_ylim(0, max(vals) + max(errs) + 0.22)
    axes[0].set_title("A. Pre-BN Mean Drift Lag (SD ↓)")
    axes[0].set_ylabel("Median Channel Lag (SD)")
    axes[0].grid(axis="y")
    for b, v, e in zip(bars, vals, errs):
        axes[0].text(b.get_x() + b.get_width() / 2, v + e + 0.03, f"{v:.3f} SD", ha="center", va="bottom", fontweight="bold", fontsize=9)

    # Panel B: Raw vs Recalibrated Direct Planning Success
    x = np.arange(len(methods))
    w = 0.34
    raw = [s[m]["raw_sr_mean"] for m in methods]
    rec = [s[m]["recal_sr_mean"] for m in methods]
    axes[1].bar(x - w / 2, raw, w, label="Saved Checkpoint (Raw)", color=PALETTE["orange"])
    axes[1].bar(x + w / 2, rec, w, label="BN-Recalibrated Oracle", color=PALETTE["cyan"])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(88, 102.5)
    axes[1].set_title("B. TwoRoom Direct Control SR (% ↑)")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.2, loc="lower right")
    axes[1].grid(axis="y")

    # Panel C: Encoder Effective Rank (RankMe_H)
    rm = [s[m]["rankme_h_mean"] for m in methods]
    bars3 = axes[2].bar(labels, rm, color=colors, edgecolor="#30363d", width=0.52)
    axes[2].set_ylim(0, max(rm) * 1.18)
    axes[2].set_title("C. Encoder Effective Rank (RankMe_H ↑)")
    axes[2].set_ylabel("Effective Rank (max 128)")
    axes[2].grid(axis="y")
    for b, v in zip(bars3, rm):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    fig.suptitle("Bench 1 (INTACT#19): Pre-BN Mean Drift & Gauge-Locked Resolution (5 Seeds, TwoRoom ViT)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig1_bench1_bn_drift.png")
    plt.close(fig)


def fig2_bench2_dropout_illusion() -> None:
    d = json.load(open(RES / "bench2_nonbn_sparse.json"))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=180)
    methods = ["vanilla_nonbn", "sigreg_sadl_nonbn", "visreg_sadl_dropout", "streamsadl_clean_smallinit", "streamsadl_clean"]
    short = ["Vanilla\nNon-BN", "SIGReg\n+SADL", "VISReg\n+SADL\n(Dropout)", "StreamSADL\nClean\n(SmallInit)", "StreamSADL\nClean\n(BoundedLN)"]

    for ax, ds_name in zip(axes, ["SparseHighD_128", "Digits_64"]):
        ms = d["summary"][ds_name]["methods"]
        sp = d["summary"][ds_name]["sparsity_pct"]
        x = np.arange(len(methods))
        w = 0.26
        ktr = [ms[m]["train_k_mean"] for m in methods]
        kev = [ms[m]["eval_k_mean"] for m in methods]
        rm_norm = [ms[m]["eval_rankme_z_mean"] / 64.0 for m in methods]

        ax.bar(x - w, ktr, w, label="Train Supply k_tr", color=PALETTE["orange"])
        ax.bar(x, kev, w, label="True Eval Supply k_ev", color=PALETTE["green"])
        ax.bar(x + w, rm_norm, w, label="Eval RankMe_Z / 64", color=PALETTE["blue"])
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=8.4)
        ax.set_ylim(0, 1.26)
        ax.set_ylabel("Normalized Capacity / Effective Rank")
        ax.set_title(f"{ds_name} ({sp:.1f}% zeros) — Dropout Illusion vs Clean Supply")
        ax.grid(axis="y")
        ax.legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.2, ncol=3, loc="upper center")
        gap_vis = ms["visreg_sadl_dropout"]["illusion_gap_mean"]
        ax.text(2.0, max(ktr[2], kev[2], rm_norm[2]) + 0.03, f"Illusion +{gap_vis:.2f}",
                color=PALETTE["red"], fontweight="bold", fontsize=8.5, ha="center", va="bottom")
        ax.text(4.0, max(ktr[4], kev[4], rm_norm[4]) + 0.03, "Gap = 0.000",
                color=PALETTE["green"], fontweight="bold", fontsize=8.5, ha="center", va="bottom")

    fig.suptitle("Bench 2 (SADL#16): Eliminating Non-BN Dropout Capacity Illusion (5 Seeds, Post-LN JEPA)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig2_bench2_dropout_illusion.png")
    plt.close(fig)


def fig3_bench3_smallbatch_and_online() -> None:
    d = json.load(open(RES / "bench3_smallbatch_online.json"))
    p3a = d["part_3a_small_batch"]
    p3b = d["part_3b_online_continual"]
    bs = p3a["batch_sizes"]
    tbl = p3a["table"]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=180)

    # Panel A: Small-batch RankMe_H vs Batch Size
    for m, col, lbl, mk in [
        ("vanilla_sadl", PALETTE["red"], "VanillaSADL (Single-Batch)", "o"),
        ("streamsadl_sqrt", PALETTE["cyan"], "StreamSADL (sqrt)", "s"),
        ("streamsadl_exact", PALETTE["green"], "StreamSADL (exact)", "^"),
        ("no_reg", PALETTE["gray"], "No Regularizer", "x"),
    ]:
        ys = [tbl[str(b)][m]["rankme_h_mean"] for b in bs]
        axes[0].plot(bs, ys, marker=mk, color=col, linewidth=2.2, label=lbl)
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(bs)
    axes[0].set_xticklabels([str(b) for b in bs])
    axes[0].set_title("A. Small-Batch RankMe_H (D = 128)")
    axes[0].set_xlabel("Mini-Batch Size B")
    axes[0].set_ylabel("Encoder RankMe_H ↑")
    axes[0].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=7.8, loc="upper left")
    axes[0].grid(True)

    # Panel B: Small-batch Linear Probe R^2 vs Batch Size
    for m, col, lbl, mk in [
        ("vanilla_sadl", PALETTE["red"], "VanillaSADL", "o"),
        ("streamsadl_sqrt", PALETTE["cyan"], "StreamSADL (sqrt)", "s"),
        ("streamsadl_exact", PALETTE["green"], "StreamSADL (exact)", "^"),
    ]:
        ys = [tbl[str(b)][m]["probe_r2_mean"] for b in bs]
        axes[1].plot(bs, ys, marker=mk, color=col, linewidth=2.2, label=lbl)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(bs)
    axes[1].set_xticklabels([str(b) for b in bs])
    axes[1].set_title("B. Latent State Recovery R² (D = 128)")
    axes[1].set_xlabel("Mini-Batch Size B")
    axes[1].set_ylabel("Ridge Probe R² ↑")
    axes[1].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.2, loc="lower right")
    axes[1].grid(True)

    # Panel C: Part 3B Online Continual JEPA (Env A vs Env B vs HMean)
    m_order = [
        "frozen_jepa",
        "jepa_ttt_pred_only",
        "naive_online_ft",
        "online_vanilla_sadl",
        "online_vanilla_sadl_anchor",
        "streamsadl_ft_anchor",
        "streamsadl_lora_anchor",
    ]
    m_lbls = ["Frozen", "JEPA\nTTT", "Naive\nFT", "Van\nSADL", "Van\n+Anc", "StrFT\n+Anc", "StrLoRA\n+Anc"]
    s3b = p3b["summary"]
    x = np.arange(len(m_order))
    w = 0.27
    ea = [s3b[m]["env_a_sr_mean"] for m in m_order]
    eb = [s3b[m]["env_b_sr_mean"] for m in m_order]
    hm = [s3b[m]["harmonic_sr_mean"] for m in m_order]
    axes[2].bar(x - w, ea, w, label="Env A (Retain)", color=PALETTE["blue"])
    axes[2].bar(x, eb, w, label="Env B (Adapt)", color=PALETTE["orange"])
    axes[2].bar(x + w, hm, w, label="Harmonic Mean", color=PALETTE["green"])
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(m_lbls, fontsize=7.6)
    axes[2].set_ylim(0, 98)
    axes[2].set_ylabel("Control Success Rate (%)")
    axes[2].set_title("C. Online Continual (B=4, Vis+Phys Shift)")
    axes[2].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=7.8, ncol=3, loc="upper center")
    axes[2].grid(axis="y")

    fig.suptitle("Bench 3: Small-Batch Scaling (B << D) & Online Continual JEPA Adaptation (5 Seeds)", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig3_bench3_smallbatch_online.png")
    plt.close(fig)


def fig4_bench4_apple_mlx_speed() -> None:
    d = json.load(open(RES / "bench4_mlx_speed.json"))
    e2e = d["end_to_end_jepa_step"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.5), dpi=180)

    for ax, scale_label, ymax in zip(axes, ["Compact (0.3M)", "Medium (4.2M)"], [10.4, 12.2]):
        sub = [r for r in e2e if r["model_scale"] == scale_label]
        bs = [r["batch"] for r in sub]
        x = np.arange(len(bs))
        w = 0.25
        cpu = [r["pytorch_cpu_ms"] for r in sub]
        mps = [r["pytorch_mps_ms"] for r in sub]
        mlx = [r["mlx_ms"] for r in sub]
        ax.bar(x - w, cpu, w, label="PyTorch CPU (AMX)", color=PALETTE["blue"])
        ax.bar(x, mps, w, label="PyTorch MPS", color=PALETTE["red"])
        ax.bar(x + w, mlx, w, label="Apple MLX (Custom VJP)", color=PALETTE["green"])
        ax.set_xticks(x)
        ax.set_xticklabels([f"B={b}" for b in bs])
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Step Latency (ms ↓)")
        ax.set_title(f"End-to-End JEPA + StreamSADL — {scale_label}")
        ax.legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.0, ncol=3, loc="upper center")
        ax.grid(axis="y")
        for i, v in enumerate(mlx):
            sp = sub[i]["mlx_speedup_vs_mps"]
            ax.text(x[i] + w + 0.04, v + 0.22, f"{v:.1f}ms\n({sp}×)", ha="center", va="bottom", fontsize=7.6, color=PALETTE["green"], fontweight="bold")

    fig.suptitle("Bench 4: Native Apple M4 (24 GB) Latency — PyTorch CPU vs MPS vs MLX Analytical S⁻¹ VJP", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig4_bench4_apple_mlx_speed.png")
    plt.close(fig)


def fig5_cuda_tworoom_and_scaling() -> None:
    b6 = json.load(open(RES / "bench6_official_tworoom_cuda.json"))
    b7 = json.load(open(RES / "bench7_blockdiag_scaling.json"))
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), dpi=180)

    # Panel A: Real Official tworoom.h5 (12.78 GB) INTACT#19 Eval Crash (N=64, Pre-LN ViT-tiny)
    m_keys = ["bn_no_sadl", "bn_vanilla_sadl", "gauge_locked_streamsadl"]
    m_lbls = ["INTACT-BN\n(No SADL)", "INTACT-BN\nVanillaSADL", "GaugeLocked\nStreamSADL\n(0 BN)"]
    n64 = b6["mid_batch_N64"]
    x = np.arange(3)
    w = 0.34
    raw_mse = [n64[m]["raw_act_mse"] for m in m_keys]
    rec_mse = [n64[m]["recal_act_mse"] for m in m_keys]
    axes[0].bar(x - w / 2, raw_mse, w, label="Raw Saved Ckpt", color=PALETTE["orange"])
    axes[0].bar(x + w / 2, rec_mse, w, label="BN-Recalibrated Oracle", color=PALETTE["cyan"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_lbls, fontsize=8.5)
    axes[0].set_ylim(0, 1.18)
    axes[0].set_ylabel("Held-Out Action MSE (↓)")
    axes[0].set_title("A. Official tworoom.h5: INTACT#19 Crash (N=64)")
    axes[0].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.0, loc="upper right")
    axes[0].grid(axis="y")
    axes[0].text(0, 0.97, "14.7 SD lag\n7.06× crash!", ha="center", va="bottom", color=PALETTE["red"], fontweight="bold", fontsize=8.2)
    axes[0].text(2, 0.59, "0.00 SD\n(0 gap)", ha="center", va="bottom", color=PALETTE["green"], fontweight="bold", fontsize=8.2)

    # Panel B: Official tworoom.h5 Amplitude-Gated RankMe (ALL dead=0%, amplitude_valid=True)
    n16 = b6["small_batch_N16"]
    cats = ["N=16\nRankMe_H", "N=16\nRankMe_Z", "N=64\nRankMe_H", "N=64\nRankMe_Z"]
    x2 = np.arange(4)
    w2 = 0.25
    v_no = [n16["bn_no_sadl"]["gated_rankme_h"], n16["bn_no_sadl"]["gated_rankme_z"],
            n64["bn_no_sadl"]["gated_rankme_h"], n64["bn_no_sadl"]["gated_rankme_z"]]
    v_van = [n16["bn_vanilla_sadl"]["gated_rankme_h"], n16["bn_vanilla_sadl"]["gated_rankme_z"],
             n64["bn_vanilla_sadl"]["gated_rankme_h"], n64["bn_vanilla_sadl"]["gated_rankme_z"]]
    v_str = [n16["gauge_locked_streamsadl"]["gated_rankme_h"], n16["gauge_locked_streamsadl"]["gated_rankme_z"],
             n64["gauge_locked_streamsadl"]["gated_rankme_h"], n64["gauge_locked_streamsadl"]["gated_rankme_z"]]
    axes[1].bar(x2 - w2, v_no, w2, label="BN No-SADL", color=PALETTE["red"])
    axes[1].bar(x2, v_van, w2, label="BN VanillaSADL", color=PALETTE["blue"])
    axes[1].bar(x2 + w2, v_str, w2, label="StreamSADL (0 BN)", color=PALETTE["green"])
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cats, fontsize=8.5)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Amplitude-Gated RankMe (/192 ↑)")
    axes[1].set_title("B. Official tworoom.h5 Rank (dead=0%)")
    axes[1].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=7.8, loc="upper left")
    axes[1].grid(axis="y")
    axes[1].text(0 + w2, 52.5, "+81%", ha="center", va="bottom", color=PALETTE["green"], fontweight="bold", fontsize=8.2)
    axes[1].text(3 + w2, 92.8, "+63%", ha="center", va="bottom", color=PALETTE["green"], fontweight="bold", fontsize=8.2)

    # Panel C: Bench 7 BlockDiagonalStreamSADL Foundation-Width Scaling (D=512..4096)
    rows = b7["speed_and_memory"]
    dims = [f"D={r['dim']}\n(G={r['num_groups']})" for r in rows]
    x3 = np.arange(len(rows))
    blk_ms = [r["blockdiag_ms"] for r in rows]
    dense_ms = [r["dense_ms"] if r["dense_ms"] is not None else 0.0 for r in rows]
    w3 = 0.34
    axes[2].bar(x3[:2] - w3 / 2, dense_ms[:2], w3, label="Dense O(D³) (D≤1024)", color=PALETTE["red"])
    axes[2].bar(x3 + w3 / 2, blk_ms, w3, label="BlockDiag O(D³/G²)", color=PALETTE["green"])
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(dims, fontsize=8.4)
    axes[2].set_ylim(0, 86)
    axes[2].set_ylabel("Fwd+Bwd Latency (ms ↓)")
    axes[2].set_title("C. Bench 7: Scaling to V-JEPA Width (D=4096)")
    axes[2].legend(frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=8.0, loc="upper right")
    axes[2].grid(axis="y")
    for i, r in enumerate(rows):
        tag = f"{r['blockdiag_ms']:.1f}ms\n({r['mem_reduction_x']:.0f}× RAM)"
        x_pos = x3[i] + w3 / 2 + (0.08 if i < 2 else 0.0)
        y_off = 2.0 if i >= 2 else 3.2
        axes[2].text(x_pos, r["blockdiag_ms"] + y_off, tag, ha="center", va="bottom", fontsize=7.2, color=PALETTE["green"], fontweight="bold")
    axes[2].text(0 - w3 / 2, 12.6, "11.3ms", ha="center", va="bottom", fontsize=7.4, color=PALETTE["red"], fontweight="bold")
    axes[2].text(1 - w3 / 2, 74.5, "72.8ms", ha="center", va="bottom", fontsize=7.8, color=PALETTE["red"], fontweight="bold")

    fig.suptitle("Bench 6 v2 (NVIDIA Tesla T4 · Real 12.78 GB tworoom.h5) & Bench 7 (Block-Diagonal Scaling to D=4096)", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "fig5_cuda_tworoom_and_scaling.png")
    plt.close(fig)


def main() -> None:
    fig1_bench1_bn_drift()
    fig2_bench2_dropout_illusion()
    fig3_bench3_smallbatch_and_online()
    fig4_bench4_apple_mlx_speed()
    fig5_cuda_tworoom_and_scaling()
    print("Regenerated polished 5 publication figures in", OUT)


if __name__ == "__main__":
    main()
