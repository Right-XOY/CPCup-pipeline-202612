from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))

from figure_skill.setup_style import setup_style
from figure_skill.export_figure import export_figure
from figure_skill.layout_tools import add_panel_labels, finalize_figure

PALETTE = CFG["visualize"]["palette"]
BG_COLOR = "#FFFDFC"
SCARCITY_COLORS = {1: PALETTE[0], 2: PALETTE[2], 3: PALETTE[9]}
SCARCITY_MARKERS = {1: "o", 2: "s", 3: "^"}
SCARCITY_LINESTYLES = {1: "-", 2: "--", 3: "-."}
Q_ORDER = ["P25", "P50", "P75"]
FIG_DIR = ROOT / CFG["paths"]["figures_cn"]


def setup():
    setup_style(journal="general", lang=CFG["visualize"]["lang"], use_sciplots=False)
    plt.rcParams.update({
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": BG_COLOR,
        "savefig.facecolor": BG_COLOR,
    })


def load_result(rel):
    return pd.read_csv(ROOT / rel)


def save(fig, name, size):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return export_figure(
        fig, str(FIG_DIR / name),
        formats=CFG["visualize"]["formats"],
        dpi=CFG["visualize"]["dpi"],
        size_inches=size,
    )


def _export_fixed(fig, name, size):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 3D 轴标签不参与 tight bbox 计算，固定画布导出避免裁切
    export_figure(fig, str(FIG_DIR / name), formats=CFG["visualize"]["formats"],
                  dpi=CFG["visualize"]["dpi"], size_inches=size, tight=False)


def _q3_surface_grid(quantile):
    d = load_result("outputs/results/q3/q3_threshold_grid.csv")
    d = d[d["quantile"] == quantile]
    mat = d.pivot(index="scarcity_level", columns="price_sens", values="mapr_est").reindex(
        index=[1, 2, 3], columns=[1, 2, 3, 4, 5])
    return mat.index.to_numpy(float), mat.columns.to_numpy(float), mat.to_numpy(float)


def draw_q3_surface3d(ax, quantile, vmax):
    from scipy.interpolate import RectBivariateSpline
    from matplotlib.colors import Normalize

    xs, ys, Z0 = _q3_surface_grid(quantile)
    spline = RectBivariateSpline(xs, ys, Z0, kx=2, ky=3)
    xi = np.linspace(xs.min(), xs.max(), 56)
    yi = np.linspace(ys.min(), ys.max(), 80)
    X, Y = np.meshgrid(xi, yi, indexing="ij")
    Z = spline(xi, yi)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    zmin, zmax = -45, 65

    # 曲面四周向下封边，形成实体体积
    edges = [(X[:, 0], Y[:, 0], Z[:, 0]), (X[:, -1], Y[:, -1], Z[:, -1]),
             (X[0, :], Y[0, :], Z[0, :]), (X[-1, :], Y[-1, :], Z[-1, :])]
    t = np.linspace(0.0, 1.0, 40)
    for xe, ye, ze in edges:
        Xw = np.repeat(xe[:, None], len(t), axis=1)
        Yw = np.repeat(ye[:, None], len(t), axis=1)
        Zw = zmin + (ze[:, None] - zmin) * t[None, :]
        ax.plot_surface(Xw, Yw, Zw, cmap="RdBu_r", norm=norm, linewidth=0,
                        antialiased=True, shade=False)
    ax.plot_surface(X, Y, Z, cmap="RdBu_r", norm=norm, linewidth=0,
                    antialiased=True, alpha=0.96)
    ax.set_zlim(zmin, zmax)
    ax.set_zticks([-40, -20, 0, 20, 40, 60])
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["余票多", "余票适中", "余票紧张"], fontsize=8.5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=8)
    ax.zaxis.set_tick_params(labelsize=8.5, pad=1)
    ax.tick_params(pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("#E3E3E3")
        axis._axinfo["grid"]["color"] = (0.88, 0.88, 0.88, 1.0)
        axis._axinfo["grid"]["linewidth"] = 0.4
    ax.set_xlabel("余票压力", labelpad=4, fontsize=9)
    ax.set_ylabel("价格敏感度", labelpad=5, fontsize=9)
    ax.view_init(elev=24, azim=-128)


def q3_surface_panels(name):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    plt.rcParams["figure.constrained_layout.use"] = False
    all_vals = np.concatenate([_q3_surface_grid(q)[2].ravel() for q in Q_ORDER])
    vmax = float(np.ceil(np.abs(all_vals).max() / 10) * 10)
    fig = plt.figure(figsize=(11.6, 3.7))
    for i, (q, let) in enumerate(zip(Q_ORDER, ["a", "b", "c"])):
        ax = fig.add_axes([0.04 + i * 0.29, 0.06, 0.27, 0.88], projection="3d")
        draw_q3_surface3d(ax, q, vmax)
        ax.set_zlabel("MAPR（%）", labelpad=-2, fontsize=9)
        ax.set_title(f"({let}) MAPR 分位数 {q}", loc="left", fontsize=9.5,
                     fontweight="bold", pad=0)
    cax = fig.add_axes([0.93, 0.24, 0.012, 0.52])
    sm = ScalarMappable(norm=Normalize(-vmax, vmax), cmap="RdBu_r")
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks(np.arange(-vmax, vmax + 1, 20))
    cb.set_label("MAPR（%）", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    _export_fixed(fig, name, (11.6, 3.7))
