"""

ranks_<measure>.tif   per method, how often it ranks 1st ... 5th of the five methods over the ranked
                      annotated regions (Union: 75, Single: 78).  Every region counts once; no region is
                      chosen.  The x axis spans all 78 annotated regions for both measures, so the two
                      panels of Fig. S10A share one scale
heatmap_<measure>.tif per region (rows) and section (columns), stHTMC's F1 minus the best other
                      method's (red: stHTMC higher; blue: lower; clipped at +-0.2), number: stHTMC's
                      rank; blank: region not annotated in that section; grey "–": missed by every
                      method.  Rows sorted by the mean difference

Reads only from this folder and writes only into it:
    <section>/<section>.MOSTA.h5ad  MOSTA h5ad of the section, as downloaded; only obs['annotation'] is read
    <section>/adata_<method>.h5ad   copy of each method's output; only its domains obs[KEYS[method]] are read,
                                    aligned to the spots of the MOSTA h5ad by spot name
    region_ranks.csv                written: one row per measure, section and region: measure (Union, Single),
                                    sample, region, n_spots, F1 of the five methods, delta (stHTMC - best other),
                                    rank_stHTMC (empty if every method scores 0)
    region_ranks_Union.tif, region_ranks_Single.tif, region_heatmap_Union.tif, region_heatmap_Single.tif  written

"""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from anndata.io import read_elem
from matplotlib.colors import LinearSegmentedColormap

from stHTMC import metrics

HERE = Path(__file__).resolve().parent
SAMPLES = ["E9.5_E1S1", "E9.5_E2S1", "E9.5_E2S2", "E9.5_E2S3", "E9.5_E2S4", "E10.5_E1S1"]
SHORT = {"E9.5_E1S1": "E1S1", "E9.5_E2S1": "E2S1", "E9.5_E2S2": "E2S2", "E9.5_E2S3": "E2S3", "E9.5_E2S4": "E2S4",
         "E10.5_E1S1": "E10.5"}
METHODS = ["stHTMC", "STAGATE", "SEDR", "GraphST", "stDCL"]
KEYS = {"stHTMC": "imp_stHTMC", "STAGATE": "STAGATE", "SEDR": "SEDR", "GraphST": "GraphST",
        "stDCL": "stDCL"}                                            # method -> key of its domains in obs
MEASURES = {"Union": metrics.union_f1, "Single": metrics.single_domain_f1}   # plot_ranks / plot_heatmap(measure) -> F1
LABELS = {"Union": "Union F1", "Single": "Single-domain F1"}         # name of the measure in the figure
RANK_COLORS = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#d3e3f7"]   # 1st (dark) ... 5th (light)
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"])
LIM = 0.2                                                            # colour scale of the difference
INK, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
FONT = 8                                                             # Genome Research artwork: 8-10 pt
plt.rcParams.update({"font.family": "Arial", "font.size": FONT, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK})


def read_elems(path, *keys):
    """Only the named elements of an .h5ad, e.g. "obs"; X and layers stay on disk."""
    with h5py.File(path, "r") as f:
        return [read_elem(f[k]) for k in keys]


def read_labels(sample):
    """Annotation and the domains of every method (one column each) of one section: the spots of the MOSTA h5ad,
    the domains of each method aligned to them by spot name (KeyError if a method lacks a spot)."""
    obs = read_elems(HERE / sample / f"{sample}.MOSTA.h5ad", "obs")[0]
    d = pd.DataFrame({"annotation": obs["annotation"].astype(str).to_numpy()})
    for m in METHODS:
        d[m] = read_elems(HERE / sample / f"adata_{m}.h5ad", "obs")[0][KEYS[m]].astype(str).loc[obs.index].to_numpy()
    return d


def save_plot_data():
    """F1 of every method, stHTMC minus the best other method and stHTMC's rank, per measure -> region_ranks.csv."""
    labels = {s: read_labels(s) for s in SAMPLES}
    rows = []
    for measure, score in MEASURES.items():
        for s, d in labels.items():
            W = pd.DataFrame({m: score(d["annotation"], d[m]) for m in METHODS})    # rows: annotated regions
            W.insert(0, "n_spots", d["annotation"].value_counts())
            rows.append(W.rename_axis("region").reset_index().assign(measure=measure, sample=s))
    df = pd.concat(rows, ignore_index=True)[["measure", "sample", "region", "n_spots"] + METHODS]
    df["delta"] = df["stHTMC"] - df[METHODS[1:]].max(axis=1)
    df["rank_stHTMC"] = df[METHODS].rank(axis=1, ascending=False, method="max")["stHTMC"].where(df[METHODS].max(axis=1) > 0)
    df.to_csv(HERE / "region_ranks.csv", index=False, float_format="%.4f")
    return df


def plot_ranks(df, measure, figsize):
    """Ranks 1st ... 5th of every method for measure "Union" (Fig. S10A top) or "Single" (Fig. S10A bottom)."""
    d = df[df["measure"] == measure]                                 # every annotated region (78)
    W = d[d["rank_stHTMC"].notna()]                                  # the ranked ones (Union: 75, Single: 78)
    R = W[METHODS].rank(axis=1, ascending=False, method="max")
    counts = pd.DataFrame({m: R[m].value_counts().reindex(range(1, 6), fill_value=0) for m in METHODS})  # rank x method
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    y = np.arange(len(METHODS))
    left = np.zeros(len(METHODS))
    for r in range(1, 6):
        c = counts.loc[r, METHODS].to_numpy()
        ax.barh(y, c, left=left, height=0.7, color=RANK_COLORS[r - 1], edgecolor="white", linewidth=0.5)
        for yi, (l, v) in enumerate(zip(left, c)):
            if v >= 4:
                ax.text(l + v / 2, yi, str(v), ha="center", va="center", color="white" if r <= 3 else INK)
        left += c
    ax.set_yticks(y, METHODS)
    ax.set_ylim(len(METHODS) - 0.5, -0.5)
    ax.set_xlim(0, len(d))                                           # same scale for both measures
    ax.set_xlabel(f"annotated regions (n = {len(W)})")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in RANK_COLORS]
    ax.legend(handles, ["1st", "2nd", "3rd", "4th", "5th"], title=f"{LABELS[measure]} rank", ncol=5, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=1.0, handletextpad=0.3, columnspacing=0.8)
    fig.savefig(HERE / f"region_ranks_{measure}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def plot_heatmap(df, measure, figsize):
    """Heatmap of stHTMC minus the best other method for measure "Union" (Fig. 6C) or "Single" (Fig. S10B)."""
    d = df[df["measure"] == measure]
    order = d.groupby("region")["delta"].mean().sort_values(ascending=False).index
    D = d.pivot(index="region", columns="sample", values="delta").reindex(index=order, columns=SAMPLES)
    K = d.pivot(index="region", columns="sample", values="rank_stHTMC").reindex(index=order, columns=SAMPLES)
    missed = d.assign(z=d[METHODS].max(axis=1) == 0).pivot(index="region", columns="sample", values="z") \
              .reindex(index=order, columns=SAMPLES).fillna(False).to_numpy(bool)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.imshow(np.ma.masked_invalid(D.to_numpy()), cmap=DIVERGING, vmin=-LIM, vmax=LIM, aspect="auto")
    for i, j in np.argwhere(missed):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=GRID, lw=0))
        ax.text(j, i, "–", ha="center", va="center", color=MUTED)
    for (i, j), k in np.ndenumerate(K.to_numpy()):
        if not np.isnan(k):
            ax.text(j, i, f"{k:.0f}", ha="center", va="center", color="white" if abs(D.iat[i, j]) > 0.12 else INK)
    ax.set_xticks(range(len(SAMPLES)), [SHORT[s] for s in SAMPLES], rotation=90)
    ax.set_yticks(range(len(order)), order)
    ax.set_xticks(np.arange(len(SAMPLES) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(order) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    wins, n = int((d["rank_stHTMC"] == 1).sum()), int(d["rank_stHTMC"].notna().sum())
    ax.set_title(f"stHTMC 1st in {wins} of {n} regions", fontsize=FONT)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-LIM, LIM)), ax=ax, fraction=0.06,
                      pad=0.04, ticks=[-LIM, 0, LIM])
    cb.outline.set_visible(False)
    cb.set_label(f"{LABELS[measure]} of stHTMC\nminus best other method")
    fig.savefig(HERE / f"region_heatmap_{measure}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    df = save_plot_data()
    plot_ranks(df, "Union", figsize=(3.5, 1.875))                   # stacked in S10A: 2 x 1.875 in = height of S10B
    plot_ranks(df, "Single", figsize=(3.5, 1.875))
    plot_heatmap(df, "Union", figsize=(3.1, 3.75))
    plot_heatmap(df, "Single", figsize=(3.1, 3.75))
