"""Evaluation metrics of stHTMC, one function per metric (main-text Methods, "Evaluation methods").

With annotations
    ari, ami, v_measure, homogeneity, completeness, nmi      Eqs. 25-28
    union_f1, single_domain_f1                                Eqs. 29-30, one score per annotated region
Without annotations: the 15 metrics of the mouse brain and olfactory bulb datasets
    spatial contiguity     morans_i, spatial_coherence, pas, lisi                      Supplemental Note S2
    cluster structure      silhouette, calinski_harabasz, davies_bouldin, cophenetic_correlation
    neighbourhoods         knn_overlap (with the reference PCs and with physical space), trustworthiness
    biological             mean_eta2, marker_fidelity, dsa, rsa                       Eqs. 31-38

Inputs (N spots)
    labels      (N,) array, domain label of every spot
    annotation  (N,) array, annotated region of every spot
    coords      (N, 2) spot coordinates
    emb         (N, d) latent embedding of the method
    pcs         (N, 50) reference principal components
    X           (N, G0) reference expression (log1p CP10k) of the marker panel genes
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import pdist
from sklearn.manifold import trustworthiness as sk_trustworthiness
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score, calinski_harabasz_score,
                             completeness_score, davies_bouldin_score, homogeneity_score,
                             normalized_mutual_info_score, silhouette_score, v_measure_score)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.neighbors import NearestNeighbors


# ─── With annotations ─────────────────────────────────────────────────

def ari(annotation, labels):
    """Adjusted Rand index (Hubert & Arabie 1985; Eq. 25)."""
    return adjusted_rand_score(annotation, labels)


def ami(annotation, labels):
    """Adjusted mutual information (Vinh et al. 2009; Eq. 26), normalised by the arithmetic mean of the entropies."""
    return adjusted_mutual_info_score(annotation, labels, average_method="arithmetic")


def v_measure(annotation, labels):
    """V-measure (Rosenberg & Hirschberg 2007; Eq. 27): 2hc / (h + c)."""
    return v_measure_score(annotation, labels)


def homogeneity(annotation, labels):
    """Homogeneity h = 1 − H(annotation | domains) / H(annotation); 1 when every domain lies in one annotated region."""
    return homogeneity_score(annotation, labels)


def completeness(annotation, labels):
    """Completeness c = 1 − H(domains | annotation) / H(domains); 1 when every annotated region lies in one domain."""
    return completeness_score(annotation, labels)


def nmi(annotation, labels):
    """Normalized mutual information (Strehl & Ghosh 2002; Eq. 28), normalised by the arithmetic mean of the
    entropies."""
    return normalized_mutual_info_score(annotation, labels, average_method="arithmetic")


def union_f1(annotation, labels):
    """Union F1 score of every annotated region R (Eq. 29): 2|U_R ∩ R| / (|U_R| + |R|).

    U_R is the union of the domains assigned to R; every domain is assigned to the region that holds most of
    its spots (ties: the first region in sorted order).  0 when no domain is assigned to R.
    Returns a Series indexed by region.
    """
    M = contingency_matrix(annotation, labels)                         # (regions, domains): |R ∩ D_k|
    owner = M.argmax(0)                                                # region assigned to every domain
    inter = np.bincount(owner, M.max(0), minlength=len(M))             # |U_R ∩ R|
    size = np.bincount(owner, M.sum(0), minlength=len(M))              # |U_R|
    return pd.Series(2 * inter / (size + M.sum(1)), index=np.unique(annotation))


def single_domain_f1(annotation, labels):
    """Single-domain F1 score of every annotated region R (Eq. 30): max_k 2|D_k ∩ R| / (|D_k| + |R|).

    Returns a Series indexed by region.
    """
    M = contingency_matrix(annotation, labels)                         # (regions, domains): |R ∩ D_k|
    return pd.Series((2 * M / np.add.outer(M.sum(1), M.sum(0))).max(1), index=np.unique(annotation))


# ─── Without annotations: spatial contiguity of the domains ─────────

def _knn(M, k):
    """(N, k) indices of the k rows of M nearest to each row (Euclidean), the row itself excluded."""
    return NearestNeighbors(n_neighbors=k).fit(M).kneighbors(return_distance=False)


def _neighbor_mean(A, coords):
    """ã_i: mean of the rows of A over the six physically nearest spots of spot i, i itself excluded."""
    return A[_knn(coords, 6)].mean(1)


def morans_i(labels, coords):
    """Moran's I of the domain labels (Eq. S2.1), mean over the K domains.  Higher is better.

    I_c = Σ_i u_i^c ũ_i^c / Σ_i (u_i^c)²,  u_i^c = 1[ℓ_i = c] − π_c.
    """
    U = labels[:, None] == np.unique(labels)                           # (N, K) 1[ℓ_i = c]
    U = U - U.mean(0)                                                  # u_i^c
    return ((U * _neighbor_mean(U, coords)).sum(0) / (U * U).sum(0)).mean()


def spatial_coherence(labels, coords):
    """Spatial Coherence (Eq. S2.2): fraction of the six physically nearest spots that carry the label of the
    spot itself, averaged over all spots.  Higher is better."""
    return (labels[_knn(coords, 6)] == labels[:, None]).mean()


def pas(labels, coords):
    """Percentage of Abnormal Spots (Shang & Zhou 2022; reimplementation of SpatialPCA::fx_PAS).  Lower is better.

    Fraction of spots whose label differs from the labels of at least 6 of their 10 nearest spots.  Spots at
    equal distance are ordered by row index, as R's stable order() in fx_PAS; 20 candidates contain every such
    tie at the 10th neighbour on square and hexagonal grids.
    """
    d, idx = NearestNeighbors(n_neighbors=20).fit(coords).kneighbors()
    idx = np.take_along_axis(idx, np.lexsort((idx, d), axis=1), axis=1)[:, :10]
    return ((labels[idx] != labels[:, None]).sum(1) >= 6).mean()


def lisi(labels, coords):
    """Local Inverse Simpson's Index (Korsunsky et al. 2019; reimplementation of lisi::compute_lisi, perplexity 30)
    of the domain labels on the coordinates, median over spots.  Lower is better (1 to K).

    For spot i and its 89 nearest spots j (the reference queries 3 · 30 spots including i, then drops i;
    distance d_ij Euclidean, not squared):
        p_ij   = exp(−β_i d_ij) / Σ_j exp(−β_i d_ij),  β_i by bisection from 1 (tol 1e-5, at most 50 steps)
                 until the entropy of p_i· is log 30
        LISI_i = 1 / Σ_b (Σ_{j: ℓ_j = b} p_ij)²,  the effective number of labels around spot i.
    """
    codes = np.unique(labels, return_inverse=True)[1]
    d, idx = NearestNeighbors(n_neighbors=89).fit(coords).kneighbors()
    d -= d[:, :1]                                                      # p_ij, entropy unchanged; no exp underflow
    n = len(d)
    beta, lo, hi = np.ones(n), np.zeros(n), np.full(n, np.inf)
    for _ in range(50):
        p = np.exp(-beta[:, None] * d)
        s = p.sum(1)
        h = np.log(s) + beta * (p * d).sum(1) / s - np.log(30)          # entropy − log 30
        up, down = h > 1e-5, h < -1e-5                                 # entropy too high: larger β; too low: smaller β
        if not (up | down).any():
            break
        lo[up], hi[down] = beta[up], beta[down]
        beta[up] = np.where(np.isinf(hi[up]), 2 * beta[up], (beta[up] + hi[up]) / 2)
        beta[down] = (beta[down] + lo[down]) / 2                       # lo = 0 until bracketed: halving
    p = np.exp(-beta[:, None] * d)
    p /= p.sum(1, keepdims=True)
    w = np.zeros((n, codes.max() + 1))                                 # w_ib = Σ_{j: ℓ_j = b} p_ij
    np.add.at(w, (np.arange(n)[:, None], codes[idx]), p)
    return np.median(1 / (w * w).sum(1))


# ─── Without annotations: cluster structure of the latent embedding ──

def silhouette(emb, labels):
    """Silhouette Coefficient (Rousseeuw 1987) of the domains in the latent embedding, Euclidean, all spots.
    Higher is better."""
    return silhouette_score(emb, labels)


def calinski_harabasz(emb, labels):
    """Calinski-Harabasz Index (Calinski & Harabasz 1974) of the domains in the latent embedding.  Higher is better."""
    return calinski_harabasz_score(emb, labels)


def davies_bouldin(emb, labels):
    """Davies-Bouldin Index (Davies & Bouldin 1979) of the domains in the latent embedding.  Lower is better."""
    return davies_bouldin_score(emb, labels)


def cophenetic_correlation(emb):
    """Cophenetic Correlation Coefficient (Sokal & Rohlf 1962): Pearson correlation between the Euclidean distances
    of the spots in the latent embedding and their cophenetic distances in the Ward dendrogram built on them.
    Higher is better."""
    D = pdist(emb)
    return cophenet(linkage(D, method="ward"), D)[0]


# ─── Without annotations: preservation of neighbourhoods ─────────────

def knn_overlap(emb, ref):
    """k-NN overlap O(R) (Eq. S2.3): fraction of the 12 nearest spots of a spot in the latent embedding that are
    also among its 12 nearest spots in R, averaged over all spots.  Higher is better.

    R = reference PCs: k-NN Overlap (Ref. PCs), Q_NX(12) of Lee & Verleysen 2009.
    R = coordinates:   k-NN Overlap (Spatial).
    """
    a, b = _knn(emb, 12), _knn(ref, 12)
    return (a[:, :, None] == b[:, None, :]).sum() / a.size


def trustworthiness(emb, pcs):
    """Trustworthiness (Venna & Kaski 2001) of the latent embedding with respect to the reference PCs, 12 neighbours.
    Higher is better.

    T(12) = 1 − 2 / (N k (2N − 3k − 1)) · Σ_i Σ_{j ∈ U_k(i)} (r(i, j) − k),  k = 12;  U_k(i): the 12 nearest
    spots of i in emb that are not among its 12 nearest in pcs;  r(i, j): rank of j among the nearest spots of i
    in pcs.
    """
    return sk_trustworthiness(pcs, emb, n_neighbors=12)


# ─── Without annotations: biological metrics ─────────────────────────

def _standardize(X):
    """z_ig = (x_ig − x̄_g) / σ_g (population SD) of the G genes whose expression is not constant."""
    X = X[:, X.std(0) > 0]
    return (X - X.mean(0)) / X.std(0)


def _domain_means(Z, labels):
    """(K, G) mean z̄_gc of every column g of Z over every domain c, and the (N,) domain index of every spot."""
    codes = np.unique(labels, return_inverse=True)[1]
    A = sp.csr_matrix((np.ones(codes.size), (codes, np.arange(codes.size))))   # (K, N) domain indicator
    return A @ Z / np.bincount(codes)[:, None], codes


def mean_eta2(X, labels):
    """Mean η² effect size (Eq. 32): mean over the G genes of η²_g = N⁻¹ Σ_i ẑ_ig², ẑ_ig = z̄_gℓ_i (Eq. 31).
    Higher is better (0 to 1)."""
    means, codes = _domain_means(_standardize(X), labels)
    return (means[codes] ** 2).mean()


def marker_fidelity(X, labels, coords):
    """Marker Fidelity (Eq. 35): MF = Σ_g ω_g max_{1≤q≤K−1} r_gq.  Higher is better (0 to 1).

    r_gq = Σ_{i∈H_gq} z_ig / √(m_gq (N − m_gq))  (Eq. 34), H_gq: the m_gq spots of the q domains with the highest
    z̄_gc.  ω_g = max(I_g, 0) / Σ_h max(I_h, 0), I_g = N⁻¹ Σ_i z_ig z̃_ig the Moran's I of gene g (Eq. 36),
    the same for every method.
    """
    Z = _standardize(X)
    means, codes = _domain_means(Z, labels)
    n_c = np.bincount(codes)
    order = np.argsort(-means, axis=0)                                 # (K, G) domains by decreasing z̄_gc
    S = np.cumsum(np.take_along_axis(means * n_c[:, None], order, 0), 0)[:-1]   # (K−1, G) Σ_{i∈H_gq} z_ig
    m = np.cumsum(n_c[order], 0)[:-1]                                  # (K−1, G) m_gq
    r = (S / np.sqrt(m * (len(Z) - m))).max(0)                         # (G,) max_q r_gq
    omega = np.maximum((Z * _neighbor_mean(Z, coords)).mean(0), 0)     # max(I_g, 0)
    return omega @ r / omega.sum()


def dsa(X, labels, coords):
    """Domain-Mean Spatial Autocovariance (Eq. 37): mean over the G genes of DSA_g = N⁻¹ Σ_i ẑ_ig ẑ̃_ig.
    Higher is better."""
    means, codes = _domain_means(_standardize(X), labels)
    Z_hat = means[codes]
    return (Z_hat * _neighbor_mean(Z_hat, coords)).mean()


def rsa(X, labels, coords):
    """Residual Spatial Autocovariance (Eq. 38): mean over the G genes of RSA_g = N⁻¹ Σ_i ε_ig ε̃_ig,
    ε_ig = z_ig − ẑ_ig.  Closer to 0 is better."""
    Z = _standardize(X)
    means, codes = _domain_means(Z, labels)
    E = Z - means[codes]
    return (E * _neighbor_mean(E, coords)).mean()
