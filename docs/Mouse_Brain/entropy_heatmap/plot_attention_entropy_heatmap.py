"""
Usage:
    1. Set DATASET_CONFIG below for the target dataset.
    2. Run: python plot_attention_entropy_heatmap.py

    The script trains both models, computes per-spot attention entropy,
    and saves a two-panel heatmap.

Reads only from this folder and writes only into it:
    <dataset_name>/                                     Space Ranger output of the dataset: <count_file> and spatial/
    attention_entropy_heatmap_<dataset_name>.tif        written: the two-panel heatmap
    <normal|SCA>_cluster_emb_stHTMC_<resolution>.tif    written: Louvain domains of stHTMC and stHTMC-SCA
"""

import os
from pathlib import Path
import torch
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.stats import wilcoxon

mpl.rcParams['font.family'] = 'Arial'

# ── Configuration ────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'

# --- Choose dataset ---
# Uncomment one block:

# Mouse Brain Sagittal-Posterior
# DATASET_CONFIG = dict(
#     file_fold=HERE / 'Posterior',
#     count_file='V1_Mouse_Brain_Sagittal_Posterior_Section_2_filtered_feature_bc_matrix.h5',
#     n_clusters=25,
#     epochs=3000,
#     dataset_name='Posterior',
# )

# Adult Mouse Brain Coronal
DATASET_CONFIG = dict(
    file_fold=HERE / 'Coronal',
    count_file='V1_Adult_Mouse_Brain_Coronal_Section_1_filtered_feature_bc_matrix.h5',
    n_clusters=23,
    epochs=3000,
    dataset_name='Coronal',
)


# ── Train or load ────────────────────────────────────────────────────────

def train_and_get_entropy(file_fold, count_file, n_clusters, epochs, levels):
    adata = sc.read_visium(file_fold, count_file=count_file, load_images=True)
    adata.var_names_make_unique()
    adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=np.float64)

    from stHTMC import stHTMC
    model = stHTMC.stHTMC(adata, device=device, epochs=epochs,
                          n_clusters=n_clusters, data_path=file_fold, levels=levels)
    adata = model.train()
    entropy = model.compute_attention_entropy()
    return adata, entropy


# ── Plotting helpers ─────────────────────────────────────────────────────

def _draw_panel_labels(axes, labels, fontsize=13):
    """Add journal-style sub-labels (e.g. 'a', 'b') to axes."""
    for ax, label in zip(axes, labels):
        ax.text(-0.05, 1.04, label, transform=ax.transAxes,
                fontsize=fontsize, fontweight='bold', va='top', ha='left')


def _draw_stats_boxes(fig, axes, entropies, fontsize=7, y_offset=0.02, pad=0.3):
    """
    Draw mean/median statistics as figure-level text below each subplot.

    Returns the lowest text-anchor y (figure fraction) so the caller
    can position additional annotations beneath the boxes.
    """
    fig.canvas.draw()
    bottom_y = 1.0
    for ax, entropy in zip(axes, entropies):
        pos = ax.get_position()
        cx = pos.x0 + pos.width * 0.5
        y = pos.y0 - y_offset
        bottom_y = min(bottom_y, y)
        fig.text(cx, y,
                 f'mean = {entropy.mean():.3f}  |  median = {np.median(entropy):.2e}',
                 ha='center', va='top', fontsize=fontsize,
                 bbox=dict(boxstyle=f'round,pad={pad}', fc='white',
                           ec='#cccccc', alpha=0.9, lw=0.6))
    return bottom_y


# ── Main plot function ───────────────────────────────────────────────────

def plot_entropy_heatmap(adata_base, entropy_base, adata_sca, entropy_sca,
                         save_path, stats_fontsize=7):
    """
    Generate a two-panel entropy heatmap with colorbars and summary stats.

    Parameters
    ----------
    stats_fontsize : float
        Font size for the mean/median box below each panel.
        The bounding box scales proportionally with this value.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 3), layout='constrained')

    panels = [
        (ax1, adata_base, entropy_base, 'stHTMC'),
        (ax2, adata_sca,  entropy_sca,  'stHTMC-SCA'),
    ]

    for ax, adata, entropy, title in panels:
        coords = adata.obsm['spatial']
        sc_ = ax.scatter(coords[:, 0], coords[:, 1], c=entropy, cmap='inferno',
                         vmin=0, vmax=entropy.max(), s=8,
                         edgecolors='none', rasterized=True)
        ax.set_title(title, fontsize=13, fontweight='bold', pad=3)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.axis('off')

        # Vertical colorbar, full height matching the tissue image
        cbar = fig.colorbar(sc_, ax=ax, location='right',
                            fraction=0.045, pad=0.03)
        cbar.set_label('attention entropy (nats)', fontsize=7.5, labelpad=3)
        cbar.ax.tick_params(labelsize=6, length=2, width=0.5, pad=1.5)
        cbar.outline.set_linewidth(0.5)

        # Ensure the maximum value appears as a colorbar tick
        vmax = entropy.max()
        ticks = cbar.get_ticks()
        ticks = ticks[(ticks >= 0) & (ticks <= vmax)]
        if len(ticks) == 0 or not np.isclose(ticks[-1], vmax, rtol=0.02):
            ticks = np.append(ticks, vmax)
        cbar.set_ticks(ticks)

    # ── Panel sub-labels (a, b) ──────────────────────────────────────────
    # _draw_panel_labels([ax1, ax2], ['A', 'B'])

    # ── Mean/median stats boxes (below subplots, figure-level) ───────────
    stats_y = _draw_stats_boxes(fig, [ax1, ax2], [entropy_base, entropy_sca],
                                fontsize=stats_fontsize)

    # ── Wilcoxon signed-rank test (bottom center, below stats boxes) ─────
    n = min(len(entropy_base), len(entropy_sca))
    _, p = wilcoxon(entropy_base[:n], entropy_sca[:n])
    pct = (entropy_base[:n] > entropy_sca[:n]).sum() / n * 100
    fig.text(0.50, stats_y - 0.07,
             f'Wilcoxon signed-rank  p < {max(p, 1e-300):.1e}   |   '
             f'entropy reduced in {pct:.1f}% of spots',
             ha='center', va='top', fontsize=8, style='italic', color='#444444')

    plt.savefig(save_path, bbox_inches='tight', dpi=600, pad_inches=0.05,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


# ── Clustering helper ────────────────────────────────────────────────────

def clusters(adata, model_name, n_clusters, mode):
    # title=f"{model_name} (SCA, rec)"
    # # title=f"{model_name} (no-att, rec)"
    # pre_label=f'imp_{model_name}'

    title = f"{model_name} (SCA, emb)"
    # title=f"{model_name} (no-att, emb)"
    pre_label = f'emb_{model_name}'

    feature_type = pre_label

    sc.pp.neighbors(adata, use_rep=feature_type, random_state=41)
    sc.tl.umap(adata, random_state=41)

    lib = list(adata.uns["spatial"].keys())[0]
    sf = adata.uns["spatial"][lib]["scalefactors"]["tissue_hires_scalef"]
    adata.uns["raw_spatial"] = adata.obsm["spatial"]
    adata.obsm["spatial"] = adata.obsm["spatial"] * sf

    start, end, increment = 0, 2., 0.01
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        sc.tl.louvain(adata, resolution=res, key_added=pre_label, random_state=41)
        count_unique = len(np.unique(adata.obs[pre_label]))
        print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique <= n_clusters:
            resolution = res
            break

    # sc.pl.spatial(adata,img_key="hires",color=pre_label,show=False)
    # cats = list(adata.obs[pre_label].cat.categories)
    # colors = list(adata.uns[f"{pre_label}_colors"])
    # pal = dict(zip(cats, colors))
    # a,b='22','11'
    # if a in pal and b in pal:
    #     pal[a], pal[b] = pal[b], pal[a]
    # else:
    #     raise KeyError("Could not find categories 1 and 2 in the clustering labels.")
    # adata.uns[f"{pre_label}_colors"] = [pal[cat] for cat in adata.obs[pre_label].cat.categories]

    fig, ax = plt.subplots(figsize=(4, 4))  # Ground truth
    sc.pl.spatial(
        adata,
        img_key="hires",
        library_id=lib,
        scale_factor=1,  # make sure spots & labels land in the right pixel space
        color=pre_label,
        ax=ax,
        title=title,
        # title='Tissue',
        # legend_loc='on data',
        legend_loc='none',
        frameon=False,
        # legend_fontoutline=2,  # Make legend text more readable
        # legend_fontsize=6,
        spot_size=20,
        # spot_size=0,
        show=False,
        # palette=pal,
    )
    ax.set_title(ax.get_title(), fontsize=16)

    plt.tight_layout()
    plt.savefig(
        HERE / f'{mode}_cluster_{feature_type}_{resolution}.tif',
        bbox_inches='tight',
        dpi=600,
        pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
    )
    adata.obsm["spatial"] = adata.uns["raw_spatial"]


if __name__ == '__main__':
    cfg = DATASET_CONFIG

    adata_base, entropy_base = train_and_get_entropy(
        cfg['file_fold'], cfg['count_file'], cfg['n_clusters'], cfg['epochs'], levels=[1, 1])
    clusters(adata_base, "stHTMC", cfg['n_clusters'], "normal")

    adata_sca, entropy_sca = train_and_get_entropy(
        cfg['file_fold'], cfg['count_file'], cfg['n_clusters'], cfg['epochs'], levels=[2, 2])
    clusters(adata_sca, "stHTMC", cfg['n_clusters'], "SCA")

    save_path = HERE / f"attention_entropy_heatmap_{cfg['dataset_name']}.tif"
    plot_entropy_heatmap(adata_base, entropy_base, adata_sca, entropy_sca, save_path)
    print(f'Saved: {save_path}')
