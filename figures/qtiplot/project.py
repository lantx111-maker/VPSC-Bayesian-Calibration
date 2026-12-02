"""Build editable QtiPlot panels, export their native vectors, and audit every XY row."""

import os
import re
import subprocess
from pathlib import Path
import numpy as np

FONT_FAMILY = "Times New Roman"
TEMPLATE = Path(__file__).with_name("panel.qti.in").read_text()
SYMBOL = {"": 0, "o": 1, "s": 2, "D": 3, "^": 4, "+": 9, "_": 11, "|": 12}
DASH = {"-": 0, "--": 1, ":": 2, "-.": 3}


def joined(fields):
    return "\t".join(map(str, fields))


def block(name, rows):
    return "\n".join([f"<{name}>", *rows, f"</{name}>"])


class Panel:
    def __init__(self, name, title, ax, rect):
        self.name, self.title, self.ax, self.rect = name, title, ax, rect
        self.series, self.heat = [], None

    def curve(
        self,
        name,
        x,
        y,
        color,
        dash="-",
        width=1.75,
        symbol="",
        size=4,
        face=None,
        edge=0.85,
        fill=0,
    ):
        xy = np.column_stack([x, y]).astype(float)
        assert len(xy) and np.all(np.isfinite(xy)), name
        self.series.append(
            (name, xy, color, dash, width, symbol, size, face, edge, fill)
        )

    def band(self, name, x, low, high, color, alpha):
        assert np.all(np.asarray(low) <= high)
        self.curve(
            name,
            np.r_[x, x[::-1], x[0]],
            np.r_[low, high[::-1], low[0]],
            color,
            width=0,
            fill=alpha,
        )


def qt_label(label):
    # Rich-text indices use the family's own figures, including for characters
    # such as subscript zero that Times New Roman does not encode separately.
    symbols = {
        r"\tau_0": "<i>τ</i><sub>0</sub>",
        r"\tau_1": "<i>τ</i><sub>1</sub>",
        r"\theta_0": "<i>θ</i><sub>0</sub>",
        "θ_0": "<i>θ</i><sub>0</sub>",
        r"D_{\mathrm{mech}}": "<i>D</i><sub>mech</sub>",
        "T_1": "<i>T</i><sub>1</sub>",
        "10^{12}": "10<sup>12</sup>",
        "^{-2}": "<sup>−2</sup>",
    }
    for source, rich_text in symbols.items():
        label = label.replace(source, rich_text)
    return label.replace("$", "")


def project(fig, projects, stage, executable, use_saved=False):
    tables, matrices, graphs, plan, layout = [], [], [], [], []
    for panel in fig.panels:
        ax, graph_name = panel.ax, panel.name
        markup = (
            TEMPLATE.replace("__NAME__", graph_name)
            .replace("__X__", qt_label(ax.get_xlabel()))
            .replace("__Y__", qt_label(ax.get_ylabel()))
        )
        markup = markup.replace("__FONT__", FONT_FAMILY).replace(
            "PlotTitle\t\t", "PlotTitle\t" + qt_label(panel.title) + "\t"
        )
        canvas_width = 450
        canvas_height = round(canvas_width * panel.rect[3] / panel.rect[2])
        markup = markup.replace("__CANVAS_H__", str(canvas_height)).replace(
            "__GRAPH_H__", str(canvas_height + 93)
        )
        markup = markup.replace("__WINDOW_H__", str(canvas_height + 136))
        items, modes = [], []
        for n, (
            label,
            xy,
            color,
            style,
            width,
            symbol,
            size,
            face,
            edge,
            alpha,
        ) in enumerate(panel.series, 1):
            table = graph_name + "T" + str(n)
            column = re.sub(r"[^A-Za-z0-9]+", "", label) or "Y"
            table_data = [f"{i}\t{x:.17g}\t{y:.17g}" for i, (x, y) in enumerate(xy)]
            tables.append(
                block(
                    "table",
                    [
                        joined([table, len(xy), 2, "2026/11/25"]),
                        "geometry\t0\t0\t480\t250\thidden",
                        "header\tX[X]\t" + column + "[Y]",
                        "ColWidth\t120\t120",
                        "<com>\n</com>",
                        "ColType\t0;0/16\t0;0/16",
                        "ReadOnlyColumn\t0\t0",
                        "HiddenColumn\t0\t0",
                        "Comments\tCoordinate\t" + label,
                        "WindowLabel\t" + label + "\t2",
                        block("data", table_data),
                    ],
                )
            )
            kind = 1 if style == "" else (2 if symbol else 0)
            items.append(
                joined(
                    [
                        "curve",
                        table + "_X",
                        table + "_" + column,
                        kind,
                        0 if kind == 1 else 1,
                        color,
                        DASH.get(style, 0),
                        width,
                        size,
                        SYMBOL[symbol],
                        color,
                        face or color,
                        alpha,
                        color,
                        0 if alpha else 14,
                        edge,
                        2,
                        0,
                        0,
                        len(xy) - 1,
                        1,
                    ]
                )
            )
            modes.append("fill" if alpha else "curve")
        matrix, low, high, palette = "-", 0, 1, ["#ffffff"]
        if panel.heat is not None:
            data, low, high, palette = panel.heat
            matrix = graph_name + "Density"
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            ny, nx = data.shape
            dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
            matrices.append(
                block(
                    "matrix",
                    [
                        joined([matrix, ny, nx, "2026/11/25"]),
                        "geometry\t0\t0\t510\t260\thidden",
                        "ColWidth\t80",
                        "<formula>\n\n</formula>",
                        "TextFormat\tg\t16",
                        "WindowLabel\tPosterior density (MPa^-2)\t2",
                        joined(
                            [
                                "Coordinates",
                                x0 + dx / 2,
                                x1 - dx / 2,
                                y0 + dy / 2,
                                y1 - dy / 2,
                            ]
                        ),
                        "ViewType\t0",
                        "HeaderViewType\t0",
                        "ColorPolicy\t0",
                        block(
                            "data",
                            [
                                joined([r, *[f"{v:.17g}" for v in row]])
                                for r, row in enumerate(data)
                            ],
                        ),
                    ],
                )
            )
            # QtiPlot interpolates stops on a linear density coordinate. Log-spaced stops
            # give the native project the same shared concentration scale as the paper.
            stops = [
                f"<Stop>{(low * (high / low) ** (i / (len(palette) - 1)) - low) / (high - low):.16g}\t{palette[i]}</Stop>"
                for i in range(1, len(palette) - 1)
            ]
            cmap = block(
                "ColorMap",
                [
                    "<Mode>1</Mode>",
                    f"<MinColor>{palette[0]}</MinColor>",
                    f"<MaxColor>{palette[-1]}</MaxColor>",
                    f"<Range>{low}\t{high}</Range>",
                    f"<ColorStops>{len(stops)}</ColorStops>",
                    *stops,
                ],
            )
            items.insert(
                0,
                block(
                    "spectrogram",
                    [
                        f"<matrix>{matrix}</matrix>",
                        "<useMatrixFormula>0</useMatrixFormula>",
                        "<xAxis>2</xAxis>",
                        "<yAxis>0</yAxis>",
                        cmap,
                        "<Image>1</Image>",
                        "<ContourLines>0</ContourLines>",
                        "<Visible>1</Visible>",
                    ],
                ),
            )
        for i in range(4):
            bounds, ticks = (
                (ax.get_ylim(), ax.get_yticks())
                if i < 2
                else (ax.get_xlim(), ax.get_xticks())
            )
            islog = i < 2 and ax.get_yscale() == "log"
            step = 0 if islog or len(ticks) < 2 else float(ticks[1] - ticks[0])
            line = joined(
                ["scale", i, *bounds, step, max(3, len(ticks)), 1, int(islog), 0]
            )
            markup = re.sub(rf"^scale\t{i}\t.*$", line, markup, flags=re.M)
        markup = re.sub(
            r"^LabelsFormat.*$",
            joined(["LabelsFormat", 0, 4, 0, 4, 0, 4, 0, 4]),
            markup,
            flags=re.M,
        )
        graphs.append(
            markup.replace("scale\t0\t", "\n".join(items) + "\nscale\t0\t", 1)
        )
        left, top, width, height = panel.rect
        layer = stage / (graph_name + ".pdf")
        plan.append(
            joined(
                [
                    graph_name,
                    layer,
                    width,
                    height,
                    *ax.get_xlim(),
                    *ax.get_ylim(),
                    ax.get_yscale(),
                    ",".join(modes),
                    matrix,
                    low,
                    high,
                    ",".join(palette),
                ]
            )
        )
        layout.append([graph_name, *panel.rect])
    project_file = projects / (fig.name + ".qti")
    windows = tables + matrices + graphs
    if not use_saved:
        project_file.write_text(
            "QtiPlot 0.9.8 project file\n<scripting-lang>\tmuParser\n<windows>\t"
            + str(len(windows))
            + "\n"
            + "\n".join(windows)
            + "\n<open>1</open>\n<log>\n</log>\n"
        )
    spec = stage / (fig.name + ".tsv")
    spec.write_text("\n".join(plan) + "\n")
    subprocess.run(
        [executable, project_file],
        env=dict(os.environ, VPSC_QTI_PLAN=str(spec)),
        check=True,
        timeout=90,
    )
    for panel in fig.panels:
        if panel.heat is not None:
            matrix = np.loadtxt(stage / (panel.name + ".pdf.matrix.tsv"), ndmin=2)
            np.testing.assert_allclose(
                matrix[:, 2].reshape(panel.heat[0].shape),
                panel.heat[0],
                rtol=4e-13,
                atol=0,
            )
        values = np.loadtxt(stage / (panel.name + ".pdf.tsv"), ndmin=2)
        assert len(values) == sum(len(s[1]) for s in panel.series), panel.name
        for i, s in enumerate(panel.series):
            np.testing.assert_allclose(
                values[values[:, 0] == i, 1:],
                s[1],
                rtol=3e-13,
                atol=1e-14,
                err_msg=f"{panel.name}, {s[0]}",
            )
    return layout
