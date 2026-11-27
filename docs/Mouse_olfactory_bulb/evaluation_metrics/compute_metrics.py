"""

Reads only from this folder and writes only into it:
    marker_genes.csv               the 74 panel genes (Supplemental Note S5); only the column "gene" is used
    <dataset>/counts.h5ad          raw counts of all genes (X) and obsm['spatial'] of the evaluated spots, the
                                   count matrix each method was run on:
                                       Stereo-seq   raw.h5ad (Stereo-seq.py)
                                       Slide-seqV2  Puck_200127_15 digital expression and bead locations, the
                                                    beads of used_barcodes.txt (Slide-seqV2.py)
                                       10x Visium   sc.read_visium(..., load_images=True) of the Space Ranger output
    <dataset>/adata_<method>.h5ad  copy of each method's output: domains obs[key], latent embedding obsm[key]
    <dataset>/metrics.csv          written: one row per method, one column per metric

Reference expression X_ref: counts → normalize_total(1e4) → log1p, all genes; its marker panel columns feed the
biological metrics.  Reference PCs: 50 PCs of the 3,000 HVGs of X_ref (Scanpy defaults: dispersion-based HVGs,
genes centred, not scaled).  Coordinates: obsm['spatial'] of counts.h5ad, the same for every method.  The domains
and the embedding of every method are aligned to the spots of counts.h5ad by barcode.
"""

from pathlib import Path

import h5py
import pandas as pd
import scanpy as sc
from anndata.io import read_elem

from stHTMC import metrics

HERE = Path(__file__).resolve().parent
DATASETS = ["Stereo-seq", "Slide-seqV2", "10x Visium"]
METHODS = {                     # method → (h5ad, key of its domains in obs and of its latent embedding in obsm)
    "stHTMC":  ("adata_stHTMC.h5ad",  "emb_stHTMC"),
    "STAGATE": ("adata_STAGATE.h5ad", "emb_STAGATE"),
    "SEDR":    ("adata_SEDR.h5ad",    "emb_SEDR"),
    "GraphST": ("adata_GraphST.h5ad", "emb_GraphST"),
    "stDCL":   ("adata_stDCL.h5ad",   "emb_stDCL"),
}


def read_elems(path, *keys):
    """Only the named elements of an .h5ad, e.g. "obs", "obsm/emb_stHTMC"; X, layers and the dense n × n
    obsm['adj'] of stHTMC and GraphST stay on disk."""
    with h5py.File(path, "r") as f:
        return [read_elem(f[k]) for k in keys]


def reference(path, markers):
    """Coordinates, marker columns of X_ref, reference PCs and barcodes of the spots of counts.h5ad."""
    ref = sc.read_h5ad(path)
    ref.var_names_make_unique()
    sc.pp.normalize_total(ref, target_sum=1e4)
    sc.pp.log1p(ref)
    X = ref[:, markers].to_df().to_numpy(float)
    sc.pp.highly_variable_genes(ref, n_top_genes=3000)
    sc.pp.pca(ref, n_comps=50)
    return ref.obsm["spatial"], X, ref.obsm["X_pca"], ref.obs_names


def evaluate(labels, emb, coords, X, pcs):
    """The 11 unsupervised (Supplemental Note S2) and 4 biological (Methods) metrics of one method."""
    return {
        "Morans_I":          metrics.morans_i(labels, coords),
        "Spatial_Coherence": metrics.spatial_coherence(labels, coords),
        "PAS":               metrics.pas(labels, coords),
        "LISI":              metrics.lisi(labels, coords),
        "Silhouette":        metrics.silhouette(emb, labels),
        "Calinski_Harabasz": metrics.calinski_harabasz(emb, labels),
        "Davies_Bouldin":    metrics.davies_bouldin(emb, labels),
        "CCC":               metrics.cophenetic_correlation(emb),
        "kNN_PCs":           metrics.knn_overlap(emb, pcs),
        "kNN_Spatial":       metrics.knn_overlap(emb, coords),
        "Trustworthiness":   metrics.trustworthiness(emb, pcs),
        "Mean_eta2":         metrics.mean_eta2(X, labels),
        "MF":                metrics.marker_fidelity(X, labels, coords),
        "DSA":               metrics.dsa(X, labels, coords),
        "RSA":               metrics.rsa(X, labels, coords),
    }


if __name__ == "__main__":
    markers = pd.read_csv(HERE / "marker_genes.csv")["gene"].tolist()
    for dataset in DATASETS:
        coords, X, pcs, spots = reference(HERE / dataset / "counts.h5ad", markers)
        rows = {}
        for method, (file, key) in METHODS.items():
            obs, emb = read_elems(HERE / dataset / file, "obs", f"obsm/{key}")
            labels = obs.loc[spots, key].astype(str).to_numpy()
            emb = pd.DataFrame(emb, index=obs.index).loc[spots].to_numpy()
            rows[method] = evaluate(labels, emb, coords, X, pcs)
        table = pd.DataFrame(rows).T.rename_axis("method")
        table.to_csv(HERE / dataset / "metrics.csv")
        print(f"\n{dataset}\n{table.to_string(float_format=lambda v: f'{v:.4f}')}")
