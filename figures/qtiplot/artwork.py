"""Rebuild Figures 1–7 in QtiPlot."""

import argparse
import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FixedLocator, NullFormatter, NullLocator
import numpy as np
from project import FONT_FAMILY, Panel, project

BLUE, ORANGE, PURPLE, TEAL = "#0057F5", "#ED410A", "#AC19BE", "#00896F"
INK, MUTED, GRID, FRAME = "#162535", "#344452", "#E1E6EA", "#242B32"
FRAME_WIDTH = 0.88
PANEL_RATIO = 0.90
GRID_WIDTH = 169
GRID_HEIGHT = round(GRID_WIDTH * PANEL_RATIO)
GRID_TOP = 46
GRID_ROW_GAP = 64
GRID_FIGURE_HEIGHT = GRID_TOP + 2 * GRID_HEIGHT + GRID_ROW_GAP + 43
PATHS = {
    "Tx": (BLUE, "-", "o"),
    "Sxy": (PURPLE, "-.", "s"),
    "Cx": (ORANGE, "--", "^"),
    "Tz": (TEAL, ":", "D"),
}
METHODS = [
    ("conditional", "Conditional", BLUE, "-", "o"),
    ("density", "Density risk", ORANGE, "--", "s"),
    ("joint", "Joint group", PURPLE, "-.", "^"),
    ("space_filling", "Latin hypercube", TEAL, ":", "D"),
]
REAL = [
    ("20261116", -0.15, BLUE, "o", BLUE),
    ("20261117", 0.15, ORANGE, "s", "#ffffff"),
]
W = 460.8
STRAIN = [0, 0.05, 0.1, 0.15]
DATA = Path(__file__).resolve().parents[1] / "inputs"
CURVES = json.loads((DATA / "datagraph_curves.json").read_text())


def rows(name):
    with (DATA / name).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def setup_fonts():
    for suffix in ("", " Bold", " Italic", " Bold Italic"):
        path = Path("/System/Library/Fonts/Supplemental") / (
            FONT_FAMILY + suffix + ".ttf"
        )
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    font_manager.findfont(
        font_manager.FontProperties(family=FONT_FAMILY), fallback_to_default=False
    )
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "font.size": 11,
            "text.color": INK,
            "axes.edgecolor": FRAME,
            "axes.labelcolor": INK,
            "axes.linewidth": FRAME_WIDTH,
            "axes.labelsize": 12,
            "axes.labelpad": 4.1,
            "xtick.labelsize": 10.8,
            "ytick.labelsize": 10.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2,
            "ytick.minor.size": 2,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.52,
            "ytick.minor.width": 0.52,
            "xtick.major.pad": 2.7,
            "ytick.major.pad": 2.7,
            "pdf.fonttype": 42,
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT_FAMILY,
            "mathtext.it": FONT_FAMILY + ":italic",
            "mathtext.bf": FONT_FAMILY + ":bold",
            "mathtext.bfit": FONT_FAMILY + ":italic:bold",
            "mathtext.sf": FONT_FAMILY,
            "mathtext.tt": FONT_FAMILY,
            "mathtext.cal": FONT_FAMILY + ":italic",
            "mathtext.fallback": None,
        }
    )


def key(name, col, style="-", symbol="", face=None, size=5):
    return Line2D(
        [],
        [],
        label=name,
        color=col,
        ls=style or "none",
        lw=1.8,
        marker=symbol or "None",
        ms=size,
        mfc=face or col,
        mec=col,
        mew=1,
    )


def ribbon_key(label, color):
    return Patch(facecolor=colors.to_rgba(color, 0.22), edgecolor="none", label=label)


def path_keys(names):
    return [key(k, *PATHS[k], face="white") for k in names]


class Figure:
    def __init__(self, name, height, width=W):
        self.name, self.width, self.height = name, width, height
        self.fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
        self.panels = []

    def text(self, x, y, t, **kwargs):
        return self.fig.text(x / self.width, 1 - y / self.height, t, **kwargs)

    def ax(self, rect):
        x, y, w, h = rect
        return self.fig.add_axes(
            [x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height]
        )

    def panel(
        self,
        letter,
        title,
        rect,
        xlim,
        ylim,
        xticks,
        yticks,
        xlab="",
        ylab="",
        *,
        log=False,
        xlabels=None,
        ylabels=None,
        grid=False,
        categorical=False,
        show_title=True,
    ):
        ax = self.ax(rect)
        if log:
            ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(xticks, labels=xlabels)
        ax.set_yticks(yticks, labels=ylabels)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.xaxis.set_minor_locator(
            NullLocator() if categorical or len(xticks) < 2 else AutoMinorLocator(2)
        )
        if log:
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_minor_formatter(NullFormatter())
        else:
            ax.yaxis.set_minor_locator(
                AutoMinorLocator(2) if len(yticks) > 1 else NullLocator()
            )
        # The compositor draws all four frame edges above the native data layer.
        ax.spines[:].set_visible(False)
        if grid:
            ax.grid(axis="y", color=GRID, linewidth=0.52)
        if show_title:
            self.text(
                rect[0],
                rect[1] - 6.4,
                f"({letter})  {title}" if letter else title,
                fontsize=12,
                fontweight="bold",
                va="bottom",
            )
        p = Panel(self.name + (letter or "a"), title, ax, rect)
        self.panels.append(p)
        return p

    def legend(self, handles, y=5, fontsize=12, spacing=1.0):
        self.fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1 - y / self.height),
            frameon=False,
            ncols=len(handles),
            handlelength=1.65,
            handletextpad=0.42,
            borderpad=0,
            borderaxespad=0,
            columnspacing=spacing,
            fontsize=fontsize,
        )


def grid_rect(i):
    return (
        52 if i % 2 == 0 else 280,
        GRID_TOP + (i // 2) * (GRID_HEIGHT + GRID_ROW_GAP),
        GRID_WIDTH,
        GRID_HEIGHT,
    )


def strain_panel(
    fig,
    i,
    title,
    ylim,
    yticks,
    ylabel="Equivalent stress (MPa)",
    sampled=False,
    top_offset=0,
):
    x, y, w, h = grid_rect(i)
    return fig.panel(
        "abcd"[i],
        title,
        (x, y + top_offset, w, h),
        (0.044, 0.156) if sampled else (0, 0.154),
        ylim,
        STRAIN[1:] if sampled else STRAIN,
        yticks,
        "Equivalent plastic strain",
        ylabel,
        xlabels=["0.05", "0.10", "0.15"] if sampled else ["0", "0.05", "0.10", "0.15"],
    )


def fit(p, material):
    data = CURVES[material + "_calibration_20261116"]
    for mean, obs in zip(data[::2], data[1::2]):
        np.testing.assert_array_equal(mean["x"], obs["x"])
        name = mean["label"]
        color, style, marker = PATHS[name]
        p.curve(name + " posterior mean", mean["x"], mean["y"], color, style)
        p.curve(
            name + " virtual observations",
            obs["x"],
            obs["y"],
            color,
            "",
            symbol=marker,
            size=4,
            face="#ffffff",
            edge=0.78,
        )


def prediction(p, material):
    mean, lo, hi, truth = CURVES[material + "_prediction_20261116"]
    for r in (lo, hi, truth):
        np.testing.assert_array_equal(r["x"], mean["x"])
    p.band("95% latent interval", mean["x"], lo["y"], hi["y"], TEAL, 0.22)
    p.curve("Posterior mean", mean["x"], mean["y"], TEAL, width=1.95)
    p.curve("Generating curve", truth["x"], truth["y"], INK, "--", 1.05)


def prediction_keys():
    return [
        key("Posterior mean", TEAL),
        key("Generating curve", INK, "--"),
        ribbon_key("95% interval", TEAL),
    ]


def stress_fig():
    f = Figure("Fig01", GRID_FIGURE_HEIGHT)
    f.legend(path_keys(["Tx", "Sxy"]) + prediction_keys())
    for i, (material, ylim, yticks) in enumerate(
        [
            ("fcc", (49, 145), [60, 80, 100, 120, 140]),
            ("bcc", (163, 303), [180, 210, 240, 270, 300]),
        ]
    ):
        fit(
            strain_panel(f, 2 * i, material.upper() + " calibration", ylim, yticks),
            material,
        )
        prediction(
            strain_panel(f, 2 * i + 1, material.upper() + " held-out PS", ylim, yticks),
            material,
        )
    return f


def heat_fig():
    f = Figure("Fig02", 220)
    data = rows("fcc_joint_marginal.csv")
    components = []
    for model in ("fixed", "free"):
        items = [r for r in data if r["model"] == model]
        x = np.unique([float(r[k]) for r in items for k in ("tau0_left", "tau0_right")])
        y = np.unique([float(r[k]) for r in items for k in ("tau1_left", "tau1_right")])
        bins = {
            (float(r["tau0_left"]), float(r["tau1_left"])): float(r["posterior_mass"])
            for r in items
        }
        mass = np.array([[bins[a, b] for a in x[:-1]] for b in y[:-1]])
        np.testing.assert_allclose(mass.sum(), 1)
        components.append(mass / (np.diff(y)[:, None] * np.diff(x)[None, :]))
    high = max(a.max() for a in components)
    low = high / 100
    cmap = colors.LinearSegmentedColormap.from_list(
        "density",
        ["#E9FAF8", "#88E2DA", "#2DBBD3", "#1978DE", "#153992", "#17175E"],
        N=256,
    )
    palette = [colors.to_hex(cmap(i)) for i in range(cmap.N)]
    for i, (title, a, r) in enumerate(
        zip(["Fixed $θ_0$", "Inferred $θ_0$"], components, ["−0.776", "0.137"])
    ):
        p = f.panel(
            "ab"[i],
            title,
            (47 + i * 190, 28, 144, 144),
            (15, 25),
            (15, 45),
            [15, 17.5, 20, 22.5, 25],
            [15, 25, 35, 45],
            r"$\tau_0$ (MPa)",
            r"$\tau_1$ (MPa)" if i == 0 else "",
            xlabels=["15", "17.5", "20", "22.5", "25"],
        )
        p.heat = (a, low, high, palette)
        p.curve(
            "Generating point halo",
            [20],
            [30],
            "#ffffff",
            "",
            symbol="+",
            size=10,
            edge=2.5,
        )
        p.curve(
            "Generating point", [20], [30], ORANGE, "", symbol="+", size=9, edge=1.4
        )
        f.text(
            p.rect[0] + p.rect[2],
            p.rect[1] - 6.4,
            r"$r$ = " + r,
            fontsize=10.8,
            ha="right",
            va="bottom",
            color=MUTED,
        )
    cb = f.fig.colorbar(
        ScalarMappable(norm=colors.LogNorm(low, high), cmap=cmap),
        cax=f.ax((397, 28, 8, 144)),
        extend="min",
    )
    ticks = [v for v in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1) if low <= v <= high]
    cb.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(labelsize=10.8)
    cb.set_label("Density (MPa$^{-2}$)", size=12, labelpad=3)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.22)
    return f


def pair_data():
    data = rows("bcc_matched_stress_density.csv")
    return {
        (path, s): np.array(
            [
                [
                    float(r[k])
                    for k in ("strain", "stress_MPa", "forest_per_m2", "debris_per_m2")
                ]
                for r in data
                if (r["path"], r["state"]) == (path, s)
            ]
        )
        for path in ("tension_x", "shear_xy")
        for s in "AB"
    }


def bcc_fig():
    f = Figure("Fig03", GRID_FIGURE_HEIGHT)
    d = pair_data()
    f.legend(
        [
            key("State A", BLUE),
            key("State B", ORANGE, "--"),
            key("Tx gap", BLUE),
            key("Sxy gap", PURPLE, "-."),
            key("1 MPa threshold", MUTED, ":"),
        ]
    )
    panels = [
        strain_panel(f, i, t, b, ys, lab)
        for i, (t, b, ys, lab) in enumerate(
            [
                (
                    "Tensile stress",
                    (175, 303),
                    [180, 210, 240, 270, 300],
                    "Equivalent stress (MPa)",
                ),
                (
                    "Calibration stress gap",
                    (0, 1.10),
                    [0, 0.25, 0.5, 0.75, 1],
                    "Absolute stress gap (MPa)",
                ),
                (
                    "Tensile forest density",
                    (0, 20),
                    [0, 5, 10, 15, 20],
                    "Forest density ($10^{12}$ m$^{-2}$)",
                ),
                (
                    "Tensile debris density",
                    (0, 8),
                    [0, 2, 4, 6, 8],
                    "Debris density ($10^{12}$ m$^{-2}$)",
                ),
            ]
        )
    ]
    for i, column, units in [(0, 1, 1), (2, 2, 1e12), (3, 3, 1e12)]:
        for s, col, sty in [("A", BLUE, "-"), ("B", ORANGE, "--")]:
            dat = d["tension_x", s]
            panels[i].curve("State " + s, dat[:, 0], dat[:, column] / units, col, sty)
    receipt = json.loads((DATA / "bcc_matched_stress_density_receipt.json").read_text())
    panels[1].curve(
        "Threshold", [0, 0.154], [receipt["stress_limit_MPa"]] * 2, MUTED, ":", 1
    )
    for path, l in [("tension_x", "Tx"), ("shear_xy", "Sxy")]:
        a, b = d[path, "A"], d[path, "B"]
        np.testing.assert_array_equal(a[:, 0], b[:, 0])
        diff = np.abs(a[:, 1] - b[:, 1])
        np.testing.assert_allclose(diff.max(), receipt["maximum_stress_gap_MPa"][path])
        panels[1].curve(l + " stress gap", a[:, 0], diff, *PATHS[l][:2])
    return f


def response_fig():
    legend_offset = 18
    f = Figure("Fig04", GRID_FIGURE_HEIGHT + legend_offset)
    f.legend(path_keys(["Tx", "Cx", "Tz", "Sxy"]), spacing=1.45)
    f.legend(prediction_keys(), y=5 + legend_offset, spacing=1.45)
    cal = strain_panel(
        f,
        0,
        "HCP calibration",
        (67, 253),
        [80, 120, 160, 200, 240],
        top_offset=legend_offset,
    )
    cal.curve("Strain guide", [0.05, 0.05], [67, 253], "#8B97A4", ":", 0.85)
    fit(cal, "hcp")
    prediction(
        strain_panel(
            f,
            1,
            "HCP held-out Cz",
            (132, 278),
            [140, 180, 220, 260],
            top_offset=legend_offset,
        ),
        "hcp",
    )
    for i, k, t, lim, ticks, lab in [
        (
            2,
            "hcp_texture",
            "Basal-axis moment",
            (-0.52, 1.05),
            [-0.5, 0, 0.5, 1],
            "Texture moment $T_1$",
        ),
        (
            3,
            "hcp_reorientation",
            "Twin reorientation",
            (-0.075, 1.05),
            [0, 0.25, 0.5, 0.75, 1],
            "Effective PTR fraction",
        ),
    ]:
        p = strain_panel(f, i, t, lim, ticks, lab, True, top_offset=legend_offset)
        for r in CURVES[k]:
            name = r["label"]
            col, sty, marker = PATHS[name]
            p.curve(
                name,
                r["x"],
                r["y"],
                col,
                sty,
                1.5,
                marker,
                3 if name == "Sxy" else 6,
                face=col if name == "Sxy" else "#ffffff",
            )
    return f


def interval_fig():
    f = Figure("Fig05", GRID_FIGURE_HEIGHT - 7)
    f.legend(
        [
            key("All observations", BLUE, "", "o"),
            key("Stress only", ORANGE, "", "s"),
            key("Generating value", INK, "", "_", size=9),
        ],
        spacing=1.5,
    )
    data = [r for r in rows("marginal_intervals.csv") if r["material"] == "hcp"]
    names = list(dict.fromkeys(r["parameter"] for r in data))
    assert len(names) == 12 and len(data) == 24
    params = {"tau0": r"$\tau_0$", "tau1": r"$\tau_1$", "theta0": r"$\theta_0$"}
    families = [
        ("basal", "Basal"),
        ("prismatic", "Prismatic"),
        ("pyramidal", "Pyramidal"),
        ("twinning", "Extension twin"),
    ]
    for i, (prefix, family) in enumerate(families):
        members = [name for name in names if name.startswith(prefix + "_")]
        assert len(members) == 3, (prefix, names)
        p = f.panel(
            "abcd"[i],
            family,
            grid_rect(i),
            (-0.58, 2.58),
            (-0.045, 1.045),
            [0, 1, 2],
            [0, 0.25, 0.5, 0.75, 1],
            ylab="Affine prior coordinate",
            xlabels=[params[name.split("_")[1]] for name in members],
            ylabels=["0", "0.25", "0.50", "0.75", "1.00"],
            grid=True,
            categorical=True,
        )
        for x, name in enumerate(members):
            for r in [row for row in data if row["parameter"] == name]:
                stress = r["population"] == "stress"
                color, marker = (ORANGE, "s") if stress else (BLUE, "o")
                xi = x + (0.15 if stress else -0.15)
                mean, lo, hi = map(
                    float, (r["unit_mean"], r["unit_q025"], r["unit_q975"])
                )
                assert lo <= mean <= hi
                lab = name + " " + r["population"]
                p.curve(
                    lab + " interval",
                    [xi, xi],
                    [lo, hi],
                    color,
                    width=1.36,
                    symbol="_",
                    size=5,
                    edge=0.95,
                )
                p.curve(lab + " mean", [xi], [mean], color, "", symbol=marker, size=5)
                if not stress:
                    p.curve(
                        name + " generating",
                        [x],
                        [float(r["unit_generating"])],
                        INK,
                        "",
                        symbol="_",
                        size=8,
                        edge=1.35,
                    )
    return f


def risk_fig():
    left, top, width, height = grid_rect(0)
    right = grid_rect(1)[0]
    bottom = grid_rect(2)[1]
    f = Figure("Fig06", GRID_FIGURE_HEIGHT)
    handles = [
        key(name, col, style, marker, face="white")
        for _, name, col, style, marker in METHODS
    ]
    f.legend(handles, spacing=1.2)
    data = rows("learning_risk_checkpoints.csv")
    cases = [
        ("fcc", left, top, (0.0006, 0.034), [0.001, 0.003, 0.01, 0.03], [0, 4, 8, 12]),
        ("bcc", right, top, (0.054, 1.04), [0.1, 0.3, 1], [0, 8, 16, 24]),
        ("hcp", (left + right) / 2, bottom, (6, 50), [10, 20, 40], [0, 16, 32, 48]),
    ]
    for i, (mat, x0, y0, bounds, ys, xs) in enumerate(cases):
        rect = (x0, y0, width, height)
        p = f.panel(
            "abc"[i],
            mat.upper(),
            rect,
            (-0.035 * xs[-1], 1.035 * xs[-1]),
            bounds,
            xs,
            ys,
            "Added histories",
            "Centred log-error risk",
            log=True,
            ylabels=[f"{v:g}" for v in ys],
            grid=True,
        )
        curves = []
        for strategy, label, col, style, marker in METHODS:
            sel = sorted(
                (r for r in data if r["material"] == mat and r["strategy"] == strategy),
                key=lambda r: int(r["added_histories"]),
            )
            x = np.array([int(r["added_histories"]) for r in sel])
            lo, median, hi = (
                [float(r[k]) for r in sel]
                for k in ("q25_risk", "median_risk", "q75_risk")
            )
            assert np.all(np.asarray(lo) <= median) and np.all(np.asarray(hi) >= median)
            p.band(label + " interquartile range", x, lo, hi, col, 0.13)
            curves.append((label, col, style, marker, x, np.array(median)))
        for label, col, style, marker, x, median in curves:
            p.curve(label + " median", x, median, col, style, width=1.75)
            mark = np.unique(
                np.r_[np.arange(0, len(x), max(1, len(x) // 5)), len(x) - 1]
            )
            p.curve(
                label + " markers",
                x[mark],
                median[mark],
                col,
                "",
                symbol=marker,
                size=4,
                face="#ffffff",
                edge=0.85,
            )
    return f


def diagnostics_fig():
    f = Figure("Fig07", GRID_FIGURE_HEIGHT)
    f.legend(
        [
            key("Realisation 1", BLUE, "", "o"),
            key("Realisation 2", ORANGE, "", "s", face="#ffffff"),
            key("Group median", INK, "", "_", size=9),
            key("95% target", MUTED, "--"),
        ]
    )
    data = rows("mechanism_error.csv")
    coverage = rows("hcp_channel_coverage.csv")
    cat = ("Cond.", "Density", "Joint", "Latin")
    for i, (title, channel) in enumerate(
        [
            ("Mechanism discrepancy", ""),
            ("Stress coverage", "stress"),
            ("Texture-moment coverage", "texture"),
            ("Active PTR coverage", "PTR"),
        ]
    ):
        box = grid_rect(i)
        p = f.panel(
            "abcd"[i],
            title,
            box,
            (-0.5, 3.5),
            (0, 1.17)
            if i == 0
            else (93.8, 100.8)
            if channel == "stress"
            else (30, 105),
            list(range(4)),
            [0, 0.25, 0.5, 0.75, 1]
            if i == 0
            else [94, 96, 98, 100]
            if channel == "stress"
            else [40, 60, 80, 100],
            ylab="Discrepancy $D_{\\mathrm{mech}}$"
            if i == 0
            else "Latent GP coverage (%)",
            xlabels=cat if i == 0 else ["Tx", "Cx", "Tz", "Sxy"],
            grid=True,
            categorical=True,
        )
        if not i:
            for j, (strategy, *_) in enumerate(METHODS):
                for seed, offset, col, marker, face in REAL:
                    val = [
                        float(r["mechanism_summary_error"])
                        for r in sorted(data, key=lambda x: int(x["design_seed"]))
                        if r["material"] == "hcp"
                        and r["noise_seed"] == seed
                        and r["strategy"] == strategy
                    ]
                    assert len(val) == 5
                    p.curve(
                        strategy + " " + seed,
                        j + offset + np.linspace(-0.082, 0.082, 5),
                        val,
                        col,
                        "",
                        symbol=marker,
                        size=4,
                        face=face,
                    )
                    p.curve(
                        "Median " + strategy + " " + seed,
                        [j + offset - 0.12, j + offset + 0.12],
                        [np.median(val)] * 2,
                        INK,
                        width=1.2,
                    )
        else:
            chosen = [r for r in coverage if r["channel"] == channel]
            paths = ["Tx", "Cx", "Tz", "Sxy"]
            inactive = [
                k
                for k, path in enumerate(paths)
                if channel == "PTR"
                and all(
                    float(r["native_min"]) == float(r["native_max"]) == 0
                    for r in chosen
                    if r["path"] == path
                )
            ]
            for k in inactive:
                p.ax.axvspan(k - 0.48, k + 0.48, color="#EEF2F5", lw=0, zorder=0)
                p.ax.text(k, 68, "N/A", fontsize=10.8, ha="center", color=MUTED)
            p.curve("Nominal 95% coverage", [-0.5, 3.5], [95, 95], MUTED, "--", 0.95)
            for seed, offset, col, marker, face in REAL:
                bypath = {
                    r["path"]: float(r["coverage_95_percent"])
                    for r in chosen
                    if r["noise_seed"] == seed
                }
                assert set(bypath) == set(paths)
                active = [k for k in range(4) if k not in inactive]
                p.curve(
                    "Coverage " + seed,
                    np.array(active) + offset,
                    [bypath[paths[k]] for k in active],
                    col,
                    "",
                    symbol=marker,
                    size=5,
                    face=face,
                    edge=1.0,
                )
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--figures", nargs="*")
    parser.add_argument(
        "--use-saved-projects",
        action="store_true",
        help="Render saved QtiPlot style edits and check numerical values",
    )
    opts = parser.parse_args()
    stage = opts.stage.resolve()
    stage.mkdir(exist_ok=True, parents=True)
    projects = Path(__file__).with_name("projects")
    projects.mkdir(exist_ok=True)
    setup_fonts()
    specs = {}
    figures = {
        "Fig01": stress_fig,
        "Fig02": heat_fig,
        "Fig03": bcc_fig,
        "Fig04": response_fig,
        "Fig05": interval_fig,
        "Fig06": risk_fig,
        "Fig07": diagnostics_fig,
    }
    for name, factory in figures.items():
        if opts.figures and name not in opts.figures:
            continue
        f = factory()
        specs[name] = {
            "panels": project(
                f, projects, stage, opts.executable, opts.use_saved_projects
            ),
            "frame_rgb": colors.to_rgb(FRAME),
            "frame_width": FRAME_WIDTH,
        }
        f.fig.savefig(stage / (name + "-layout.pdf"), metadata={"Title": name})
        print(
            name,
            "verified",
            sum(len(p.series) for p in f.panels),
            "QtiPlot curves or bands",
            flush=True,
        )
        plt.close(f.fig)
    (stage / "layout.json").write_text(json.dumps(specs, indent=2))


if __name__ == "__main__":
    main()
