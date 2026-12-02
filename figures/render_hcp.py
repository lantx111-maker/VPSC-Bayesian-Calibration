"""Render Figures 8 and 9 from paired HCP reruns and held-out predictions."""

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from matplotlib import font_manager

DATA = Path(__file__).resolve().parent / "inputs"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def style():
    # Print dimensions, type and line settings used for the manuscript.
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "font.size": 10.7,
            "axes.labelsize": 11,
            "axes.titlesize": 11.1,
            "axes.titlepad": 6,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10.2,
            "axes.linewidth": 0.78,
            "lines.linewidth": 0.9,
            "lines.markersize": 3.2,
            "lines.markeredgewidth": 0.7,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 3.3,
            "ytick.major.size": 3.3,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "pdf.fonttype": 42,
            "savefig.pad_inches": 0,
            "savefig.dpi": 1000,
            "savefig.bbox": "standard",
        }
    )


def resolution_figure():
    rec = rows(DATA / "hcp_resolution.csv")
    tasks = ["tension_x", "compression_x", "tension_z", "shear_xy", "compression_z"]
    variants = ["grain128_60", "steps64_120", "refined128_120"]
    groups = ["Stress", "Texture", "PTR fraction"]

    def group(obs):
        return (
            groups[0]
            if obs == "von_Mises_Cauchy_stress"
            else (groups[2] if obs == "PTR_EFFR4" else groups[1])
        )

    values = np.zeros((3, 5, 3))
    seen = np.zeros_like(values, dtype=int)
    for r in rec:
        g = groups.index(group(r["observable"]))
        k = (g, tasks.index(r["task"]), variants.index(r["variant"]))
        shift = float(r["mean_paired_difference"])
        assert np.isclose(shift, float(r["refined_mean"]) - float(r["coarse_mean"]))
        values[k] = max(values[k], abs(shift) / (3.2 if g == 0 else 0.05))
        seen[k] += 1
    assert (
        np.unique(seen[0]).tolist() == [21]
        and np.unique(seen[1]).tolist() == [9]
        and np.unique(seen[2]).tolist() == [3]
    )
    assert round(values[1, 2, 2], 2) == 2.44
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.5))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.89, bottom=0.33, wspace=0.29)
    cmap = mpl.colormaps["viridis"]
    norm = mpl.colors.Normalize(0, 2.5)
    for i, (ax, t) in enumerate(zip(axes, groups)):
        ax.set_title(f"({'abc'[i]})  {t}", loc="left", weight="bold")
        # pcolormesh keeps heatmap cells vector.
        ax.pcolormesh(
            np.arange(4),
            np.arange(6),
            values[i],
            cmap=cmap,
            norm=norm,
            edgecolors="white",
            linewidth=0.5,
        )
        ax.set(xlim=(0, 3), ylim=(5, 0))
        ax.set_xticks(
            np.arange(3) + 0.5,
            ["128/60", "64/120", "128/120"],
            rotation=32,
            ha="right",
            rotation_mode="anchor",
        )
        ax.tick_params(axis="x", labelsize=9.3)
        ax.set_yticks(
            np.arange(5) + 0.5, ["Tx", "Cx", "Tz", "Sxy", "Cz"] if i == 0 else [""] * 5
        )
        ax.tick_params(axis="both", length=0)
        ax.minorticks_off()
        for r, c in np.ndindex(values[i].shape):
            val = values[i, r, c]
            rgba = cmap(norm(val))
            light = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax.text(
                c + 0.5,
                r + 0.5,
                f"{val:.2f}",
                va="center",
                ha="center",
                color="black" if light > 0.53 else "white",
                fontsize=9.7,
            )
    barax = fig.add_axes([0.22, 0.128, 0.56, 0.029])
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=barax,
        orientation="horizontal",
        ticks=[0, 0.5, 1, 1.5, 2, 2.5],
    )
    bar.ax.tick_params(labelsize=9.2, top=False, length=2.5, direction="out")
    bar.set_label("Maximum shift / observation scale", labelpad=2)
    return fig


def heldout_figure():
    f0 = DATA / "hcp_matched_predictions.csv"
    f1 = DATA / "hcp_generating_responses.npz"
    f2 = DATA / "hcp_matched_predictions.npz"
    f3 = DATA / "hcp_mismatched_predictions.csv"
    blue, red, lightblue, lightred = "#006BE7", "#D9410D", "#9FD1FF", "#FFB69B"
    mr = [r for r in rows(f0) if r["observable"] == "von_Mises_Cauchy_stress"]
    xr = [r for r in rows(f3) if r["observable"] == "stress_MPa"]
    assert len(mr) == len(xr) == 21
    with np.load(f1) as a, np.load(f2) as b:
        truth = a["generating__base64_60__compression_z"][:21] * b["display_scale"][:21]
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.987, top=0.84, bottom=0.22, wspace=0.12)
    for k, (ax, rr, gg, tt, color, shade) in enumerate(
        zip(
            axs,
            [mr, xr],
            [truth, np.array([float(r["kappa20_generating_response"]) for r in xr])],
            ["Matched texture", "Mismatched texture"],
            [blue, red],
            [lightblue, lightred],
        )
    ):
        x = np.array([float(r["strain"]) for r in rr])
        err = np.array([float(r["mean"]) for r in rr]) - gg
        low = np.array([float(r["q025"]) for r in rr]) - gg
        hi = np.array([float(r["q975"]) for r in rr]) - gg
        inside = (low <= 0) & (hi >= 0)
        assert [15, 9][k] == inside.sum() and [5.53, 6.45][k] == round(
            float(np.linalg.norm(err) / np.sqrt(21)), 2
        )
        ax.fill_between(x, low, hi, color=shade, alpha=0.73, zorder=1, edgecolor="none")
        ax.axhline(0, color="#282828", linewidth=1, ls="--", zorder=3)
        ax.plot(x, err, color=color, lw=1.8, zorder=4)
        ax.scatter(
            x, err, s=12, facecolor="white", edgecolor=color, linewidth=0.7, zorder=5
        )
        ax.set_title(f"({'ab'[k]})  {tt}", loc="left", weight="bold")
        ax.set_xlabel("Equivalent plastic strain")
        ax.set_xlim(0, 0.154)
        ax.set_xticks([0, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
        ax.set_ylim(-31, 32)
        ax.set_yticks([-30, -15, 0, 15, 30])
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(3))
        ax.text(
            0.97,
            0.06,
            f"Coverage {int(inside.sum())}/21",
            transform=ax.transAxes,
            ha="right",
            fontsize=10.3,
            color=color,
        )
    axs[0].set_ylabel("Stress residual (MPa)")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    opts.output.mkdir(exist_ok=True, parents=True)
    style()
    for number, build in [(8, resolution_figure), (9, heldout_figure)]:
        fig = build()
        name = f"fig{number:02d}"
        fig.savefig(
            opts.output / (name + ".pdf"),
            metadata={"Creator": "matplotlib; comp-mech-paper", "Title": name},
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
