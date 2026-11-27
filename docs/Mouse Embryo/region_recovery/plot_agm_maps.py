"""

Reads only from this folder and writes only into it:
    <section>/<section>.MOSTA.h5ad  MOSTA h5ad of every E9.5 section, as downloaded; only obs (spot "x_y",
                                    annotation) and obsm['spatial'] are read
    <section>/adata_<method>.h5ad   copy of each method's output; only its domains obs[KEYS[method]] are read,
                                    aligned to the spots of the MOSTA h5ad by spot name
    agm_maps.csv                    written: one row per section and spot: spot, agm (1 = annotated AGM) and per
                                    method 1 if the spot is in its majority-AGM group
    agm_maps.tif, agm_maps_<MAIN_SAMPLE>.tif  written

"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata.io import read_elem

HERE = Path(__file__).resolve().parent
REGION = "AGM"
SAMPLES = ["E9.5_E1S1", "E9.5_E2S1", "E9.5_E2S2", "E9.5_E2S3", "E9.5_E2S4"]   # E10.5_E1S1: no AGM label
MAIN_SAMPLE = "E9.5_E1S1"                                           # Fig. 6D (plot_main)
SUPP_SAMPLES = [s for s in SAMPLES if s != MAIN_SAMPLE]             # Supplementary Fig. S11 (plot)
METHODS = ["stHTMC", "STAGATE", "SEDR", "GraphST", "stDCL"]
KEYS = {"stHTMC": "imp_stHTMC", "STAGATE": "STAGATE", "SEDR": "SEDR", "GraphST": "GraphST",
        "stDCL": "stDCL"}                                           # method -> key of its domains in obs
MODEL_COLORS = {"stHTMC": "#E63946", "STAGATE": "#457B9D", "SEDR": "#2A9D8F", "GraphST": "#6A4C93", "stDCL": "#264653"}
MARKERS = {"stHTMC": "D", "STAGATE": "o", "SEDR": "s", "GraphST": "^", "stDCL": "v"}
CORRECT, MISSED, EXTRA, TISSUE = "#3d3c38", "#2a78d6", "#eb6834", "#ecebe6"
INK, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
GAP_IN, TITLE_IN, LEGEND_IN = 0.06, 0.34, 0.2                       # least gap; above, below the maps (in)
LEFT_IN, STRIP_IN, TICKS_IN = 0.6, 0.9, 0.2                         # plot(): left of the maps; F1 strip; below it (in)
DOT, MARKER_PT = 1.5, 4                                             # dot (spot spacings); legend dot (pt)
FONT = 8
plt.rcParams.update({"font.family": "Arial", "font.size": FONT, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
                     "axes.titlesize": FONT, "axes.titlepad": 3})   # titles set by scanpy


def read_elems(path, *keys):
    """Only the named elements of an .h5ad, e.g. "obs", "obsm/spatial"; X and layers stay on disk."""
    with h5py.File(path, "r") as f:
        return [read_elem(f[k]) for k in keys]


def read_labels(sample):
    """Spot names, annotation and the domains of every method (one column each) of one section: the spots of the
    MOSTA h5ad, the domains of each method aligned to them by spot name (KeyError if a method lacks a spot)."""
    obs = read_elems(HERE / sample / f"{sample}.MOSTA.h5ad", "obs")[0]
    d = pd.DataFrame({"spot": obs.index, "annotation": obs["annotation"].astype(str).to_numpy()})
    for m in METHODS:
        d[m] = read_elems(HERE / sample / f"adata_{m}.h5ad", "obs")[0][KEYS[m]].astype(str).loc[obs.index].to_numpy()
    return d


def save_plot_data():
    """Per spot: annotated AGM, membership of each method's majority-AGM group -> agm_maps.csv."""
    rows = []
    for s in SAMPLES:
        d = read_labels(s)
        t = pd.DataFrame({"sample": s, "spot": d["spot"], "agm": (d["annotation"] == REGION).astype(int)})
        for m in METHODS:
            major = pd.crosstab(d[m], d["annotation"]).idxmax(axis=1)  # majority annotation of each domain
            t[m] = d[m].isin(major.index[major == REGION]).astype(int)
        rows.append(t)
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(HERE / "agm_maps.csv", index=False)
    return df


def plot(df, figsize):
    """Supplementary Fig. S11: the F1 strip, then one row of maps per section of SUPP_SAMPLES, each as Fig. 6D."""
    g = df.groupby("sample")                                         # F1 = 2 |group ∩ AGM| / (|group| + |AGM|)
    f1 = pd.DataFrame({m: 2 * (df[m] * df["agm"]).groupby(df["sample"]).sum() / (g[m].sum() + g["agm"].sum())
                       for m in METHODS}).loc[SUPP_SAMPLES]
    ads = []
    for sample in SUPP_SAMPLES:                                      # as in plot_main
        d = df[df["sample"] == sample].set_index("spot")
        obs, xy = read_elems(HERE / sample / f"{sample}.MOSTA.h5ad", "obs", "obsm/spatial")
        adata = sc.AnnData(obs=pd.DataFrame(index=d.index),
                           obsm={"spatial": pd.DataFrame(xy, index=obs.index).loc[d.index].to_numpy(copy=True)})
        adata.obsm["spatial"][:, 1] = -1 * adata.obsm["spatial"][:, 1]  # head (brain) at the top, as in mouse_embryo.py
        region = d["agm"].to_numpy() == 1
        for m in ["annotation"] + METHODS:
            group = region if m == "annotation" else d[m].to_numpy() == 1
            adata.obs[m] = pd.Categorical(np.select([group & region, region, group],   # the first true condition
                                                    ["Correct", "Missed", "Extra"], "Other"))
        ads.append(adata)

    W, H = figsize
    n = len(SUPP_SAMPLES)
    lo = np.array([a.obsm["spatial"].min(axis=0) for a in ads]) - DOT / 2   # per section: the outermost dots inside
    hi = np.array([a.obsm["spatial"].max(axis=0) for a in ads]) + DOT / 2
    box = (hi - lo).max(axis=0)                                      # common box: same scale in every map
    k = min((W - LEFT_IN - 6 * GAP_IN) / 6 / box[0],                 # inches per spot spacing
            (H - 2 * LEGEND_IN - STRIP_IN - TICKS_IN - n * TITLE_IN) / n / box[1])
    w, h = k * box                                                   # map size (in)
    s = (2 * DOT * 72 * k) ** 2                                      # dot area (pt²): scanpy's "." is √s / 2 pt wide
    gap = (W - LEFT_IN - 6 * w) / 6                                  # equal gaps; half a gap at either edge
    x0 = LEFT_IN + gap / 2                                           # left edge of the maps and of the strip
    y = (H + STRIP_IN + TICKS_IN + n * (TITLE_IN + h)) / 2           # top of the strip: all centred vertically
    fig = plt.figure(figsize=figsize)

    ax = fig.add_axes((x0 / W, (y - STRIP_IN) / H, (W - LEFT_IN - gap) / W, STRIP_IN / H))   # as wide as the maps
    for j, m in enumerate(METHODS):
        ax.scatter(np.arange(n) + (j - 2) * 0.11, f1[m], s=20, marker=MARKERS[m], color=MODEL_COLORS[m],
                   edgecolor="white", linewidth=0.5, zorder=3, label=m)
    ax.set_xticks(range(n), SUPP_SAMPLES)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.03, 1.0)
    ax.set_ylabel("Union F1 of AGM")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=5, frameon=False, handletextpad=0.2, columnspacing=1.0,
              borderaxespad=0, borderpad=0.3)

    palette = {"Correct": CORRECT, "Missed": MISSED, "Extra": EXTRA, "Other": TISSUE}
    y -= STRIP_IN + TICKS_IN                                         # top of the titles of the first row
    for i, (sample, adata) in enumerate(zip(SUPP_SAMPLES, ads)):
        y -= TITLE_IN + h                                            # bottom of this row
        mid = (lo[i] + hi[i]) / 2                                    # the section centred in the common box
        for j, m in enumerate(["annotation"] + METHODS):
            ax = fig.add_axes(((x0 + j * (w + gap)) / W, y / H, w / W, h / H))
            sc.pl.embedding(adata, basis="spatial", color=m, palette=palette, s=s, frameon=False,
                            title="Annotated AGM" if m == "annotation" else f"{m}\nF1={f1.at[sample, m]:.2f}",
                            legend_loc="none", show=False, ax=ax)
            ax.set(xlim=(mid[0] - box[0] / 2, mid[0] + box[0] / 2), ylim=(mid[1] - box[1] / 2, mid[1] + box[1] / 2))
            if j == 0:
                ax.text(-0.02, 0.5, sample, transform=ax.transAxes, ha="right", va="center", rotation=90)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=MARKER_PT, mew=0, color=c) for c in (CORRECT, MISSED, EXTRA)]
    fig.legend(handles, ["Correct", "Missed", "Extra"], loc="upper center", bbox_to_anchor=((LEFT_IN + W) / 2 / W, y / H),
               ncol=3, frameon=False, handlelength=0.7, handletextpad=0.3, columnspacing=1.2, borderaxespad=0,
               borderpad=0.3)                                        # centred on the maps, as the strip's legend
    fig.savefig(HERE / "agm_maps.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def plot_main(df, figsize):
    """Fig. 6D: the maps of MAIN_SAMPLE in one row, equal gaps; F1 in the titles; legend below; no F1 strip."""
    d = df[df["sample"] == MAIN_SAMPLE].set_index("spot")
    obs, xy = read_elems(HERE / MAIN_SAMPLE / f"{MAIN_SAMPLE}.MOSTA.h5ad", "obs", "obsm/spatial")
    adata = sc.AnnData(obs=pd.DataFrame(index=d.index),
                       obsm={"spatial": pd.DataFrame(xy, index=obs.index).loc[d.index].to_numpy(copy=True)})
    adata.obsm["spatial"][:, 1] = -1 * adata.obsm["spatial"][:, 1]  # head (brain) at the top, as in mouse_embryo.py
    region = d["agm"].to_numpy() == 1

    W, H = figsize
    lo = adata.obsm["spatial"].min(axis=0) - DOT / 2                # map limits: the outermost dots inside
    hi = adata.obsm["spatial"].max(axis=0) + DOT / 2
    k = min((W - 6 * GAP_IN) / 6 / (hi - lo)[0], (H - TITLE_IN - LEGEND_IN) / (hi - lo)[1])  # inches per spot spacing
    w, h = k * (hi - lo)                                            # map size (in)
    s = (2 * DOT * 72 * k) ** 2                                     # dot area (pt²): scanpy's "." is √s / 2 pt wide
    gap = (W - 6 * w) / 6                                           # equal gaps; half a gap at either edge
    bottom = LEGEND_IN + (H - TITLE_IN - LEGEND_IN - h) / 2         # maps centred between legend and titles
    palette = {"Correct": CORRECT, "Missed": MISSED, "Extra": EXTRA, "Other": TISSUE}
    fig = plt.figure(figsize=figsize)
    for i, m in enumerate(["annotation"] + METHODS):
        group = region if m == "annotation" else d[m].to_numpy() == 1
        adata.obs[m] = pd.Categorical(np.select([group & region, region, group],   # the first true condition
                                                ["Correct", "Missed", "Extra"], "Other"))
        f1 = 2 * (group & region).sum() / (group.sum() + region.sum())
        ax = fig.add_axes(((gap / 2 + i * (w + gap)) / W, bottom / H, w / W, h / H))
        sc.pl.embedding(adata, basis="spatial", color=m, palette=palette, s=s, frameon=False,
                        title="Annotated AGM" if m == "annotation" else f"{m}\nF1={f1:.2f}", legend_loc="none",
                        show=False, ax=ax)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]))
    handles = [plt.Line2D([], [], ls="", marker="o", ms=MARKER_PT, mew=0, color=c) for c in (CORRECT, MISSED, EXTRA)]
    fig.legend(handles, ["Correct", "Missed", "Extra"], loc="upper center", bbox_to_anchor=(0.5, bottom / H), ncol=3,
               frameon=False, handlelength=0.7, handletextpad=0.3, columnspacing=1.2, borderaxespad=0, borderpad=0.3)
    fig.savefig(HERE / f"agm_maps_{MAIN_SAMPLE}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    df = save_plot_data()
    plot(df, figsize=(7.0, 6.6))
    plot_main(df, figsize=(7.0, 1.65))
