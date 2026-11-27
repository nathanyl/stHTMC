import math
import os
from time import sleep

import ot
import torch
import random
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from scanpy.neighbors import neighbors
from torch.backends import cudnn
# from scipy.sparse import issparse
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from sklearn.neighbors import NearestNeighbors
from scipy.stats import pearsonr, wasserstein_distance
import torch.nn.functional as F
from .utils import *
from scipy.stats import spearmanr

def construct_interaction(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    sorted_index = torch.argsort(X_dense, dim=-1, stable=True).to(dtype)
    results = []
    for i in range(n_spots):
        results.append(torch.sum(sorted_index[i] == sorted_index, dim=-1).cpu().numpy())
    results = torch.from_numpy(np.array(results)).to(device).to(dtype)

    order = torch.full((n_spots, n_spots), float('-inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]

    adj_3, _ = retain_top3(order, ke, largest=True)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
    print(torch.sum(remote_3 == indices))
def construct_interaction_Euclidean(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    # ------------------------------------------------------------
    results = torch.cdist(X_dense, X_dense)

    order = torch.full((n_spots, n_spots), float('inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]
    adj_3, _ = retain_top3(order, ke,False)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # _,max_index=retain_top3(order,1)  # shape=(n, 1)
    # max_index=max_index.flatten()

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)
    # smallest_1_index = retain_top3(order, 1)[1]  # shape=(n, 1)
    # smallest_1_index = smallest_1_index.flatten().to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        # col_indices = max_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(results, k=3, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
def construct_interaction_Kendall(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    # sorted_index = torch.argsort(torch.argsort(X_dense, dim=-1), dim=-1).to(dtype)
    # from scipy.stats import kendalltau  # [web:72]
    # from scipy.spatial.distance import pdist, squareform  # [web:76]
    # # sorted_index: (n_cells, n_genes) from torch.argsort(torch.argsort(...))
    # X = sorted_index.detach().cpu().numpy()
    # def kendall_distance(u, v):
    #     tau, _ = kendalltau(u, v)
    #     return 0.5 * (1.0 - tau)
    # # condensed pairwise distances, then square to full matrix
    # d_condensed = pdist(X, metric=kendall_distance)
    # kendall_dist_matrix = squareform(d_condensed)
    # # back to torch, on same device / dtype as original
    # kendall_dist_matrix = torch.from_numpy(kendall_dist_matrix).to(sorted_index.device, sorted_index.dtype)
    # results=kendall_dist_matrix
    # torch.save(results.detach().cpu(), r"C:\Users\SJT\Downloads\results.pt")
    # exit()
    results = torch.load(r"D:/JetBrains/PyCharm Programs/SJT/docs/DLPFC/Ablation Analysis/Adjacency Matrix/Kendall/151508.pt").to(device).to(dtype)

    order = torch.full((n_spots, n_spots), float('inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]

    adj_3, _ = retain_top3(order, ke, largest=False)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # _,max_index=retain_top3(order,1)  # shape=(n, 1)
    # max_index=max_index.flatten()

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)
    # smallest_1_index = retain_top3(order, 1)[1]  # shape=(n, 1)
    # smallest_1_index = smallest_1_index.flatten().to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        # col_indices = max_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = retain_top3(results, ke, largest=True)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()

def construct_interaction_NoOptimize(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    sorted_index = torch.argsort(X_dense, dim=-1).to(dtype)
    results = []
    for i in range(n_spots):
        results.append(torch.sum(sorted_index[i] == sorted_index, dim=-1).cpu().numpy())
    results = torch.from_numpy(np.array(results)).to(device).to(dtype)

    order = torch.full((n_spots, n_spots), float('-inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]

    # x=order
    # xm = x.to(torch.float64).masked_fill(torch.isneginf(x), float('nan'))
    # var = torch.nanvar(xm, dim=1, unbiased=False, dtype=torch.float64).to(x.dtype)
    # print(var)
    #
    # print([row[~torch.isneginf(row)].tolist() for row in x])
    # exit()

    adj_3, _ = retain_top3(order, ke)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(results, k=3, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()

def construct_interaction_cos_transcription(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    # ------------------------------------------------------------
    eps = torch.finfo(X_dense.dtype).eps
    X_dense_normalized = F.normalize(X_dense, p=2, dim=1, eps=eps)
    tsc = X_dense_normalized @ X_dense_normalized.T
    results = tsc

    order = torch.full((n_spots, n_spots), float('-inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]

    # x = order
    # xm = x.to(torch.float64).masked_fill(torch.isneginf(x), float('nan'))
    # var = torch.nanmean((xm - torch.nanmean(xm, dim=1, keepdim=True)).pow(2), dim=1)
    # print(var)
    # exit()

    adj_3, _ = retain_top3(order, ke)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # _,max_index=retain_top3(order,1)  # shape=(n, 1)
    # max_index=max_index.flatten()

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)
    # smallest_1_index = retain_top3(order, 1)[1]  # shape=(n, 1)
    # smallest_1_index = smallest_1_index.flatten().to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        # col_indices = max_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(results, k=3, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()

def construct_interaction_corrcoef_transcription(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    # ------------------------------------------------------------
    results = torch.corrcoef(X_dense)

    order = torch.full((n_spots, n_spots), float('-inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]
    adj_3, _ = retain_top3(order, ke)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # _,max_index=retain_top3(order,1)  # shape=(n, 1)
    # max_index=max_index.flatten()

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)
    # smallest_1_index = retain_top3(order, 1)[1]  # shape=(n, 1)
    # smallest_1_index = smallest_1_index.flatten().to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        # col_indices = max_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(results, k=3, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()

def construct_interaction_Spearman(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    order = torch.argsort(X_dense, dim=1)  # (n, d)
    ranks = torch.argsort(order, dim=1).to(torch.float32)
    ranks = ranks - ranks.mean(dim=1, keepdim=True)
    ranks = F.normalize(ranks, dim=1)

    # SS within spatial neighbors: (n, ks)
    SS_local = torch.sum(ranks.unsqueeze(1) * ranks[col_indices], dim=-1)

    order = torch.full((n_spots, n_spots), float('-inf'), dtype=dtype, device=device)
    order[row_indices, indices_5] = SS_local

    # x = order
    # xm = x.to(torch.float64).masked_fill(torch.isneginf(x), float('nan'))
    # var = torch.nanmean((xm - torch.nanmean(xm, dim=1, keepdim=True)).pow(2), dim=1)
    # print(var)
    # print(SS_local)
    # exit()

    adj_3, _ = retain_top3(order, ke)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # _,max_index=retain_top3(order,1)  # shape=(n, 1)
    # max_index=max_index.flatten()

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)
    # smallest_1_index = retain_top3(order, 1)[1]  # shape=(n, 1)
    # smallest_1_index = smallest_1_index.flatten().to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        # col_indices = max_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(ranks @ ranks.t(), k=ke, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
    print(torch.sum(remote_3 == indices))

def construct_interaction_OnlySpatial(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    coords = adata.obsm['spatial']  # shape: (n_spots, 2)
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    distance_5, indices_5 = NearestNeighbors(n_neighbors=ks).fit(coords).kneighbors()
    row_indices = torch.arange(n_spots, device=device)[:, None]
    col_indices = torch.from_numpy(indices_5).to(device)

    # ------------------------------------------------------------
    coords_t=torch.from_numpy(coords).to(device).to(dtype)
    results = torch.cdist(coords_t, coords_t)

    order = torch.full((n_spots, n_spots), float('inf'), dtype=dtype, device=device)
    order[row_indices, col_indices] = results[row_indices, col_indices]
    adj_3, _ = retain_top3(order, ke,False)

    # -------------------------------------------------------------------
    distance_5 = torch.from_numpy(distance_5).to(device).to(dtype)
    smallest_6_distance = torch.mean(distance_5[:, ks - 1])

    nbrs = NearestNeighbors(radius=smallest_6_distance.item()).fit(coords)
    neighbors = nbrs.radius_neighbors_graph()
    neighbors = neighbors + sp.eye(n_spots)
    neighbors = torch.from_numpy(neighbors.toarray()).to(device)

    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)

    adj = torch.logical_and(adj, neighbors)

    # _,max_index=retain_top3(order,1)  # shape=(n, 1)
    # max_index=max_index.flatten()

    # -----------------------------------------------------------------------------------
    smallest_1_index = NearestNeighbors(n_neighbors=1).fit(coords).kneighbors()[1]  # shape=(n, 1)
    smallest_1_index = torch.from_numpy(smallest_1_index.flatten()).to(device)
    # smallest_1_index = retain_top3(order, 1)[1]  # shape=(n, 1)
    # smallest_1_index = smallest_1_index.flatten().to(device)

    row_indices = torch.nonzero(torch.sum(adj, dim=-1) == 1).flatten()
    print(row_indices.shape[0], row_indices.shape[0] != 0)
    if row_indices.shape[0] != 0:
        col_indices = smallest_1_index[row_indices]
        # col_indices = max_index[row_indices]
        adj_3[row_indices] = adj_3[col_indices]
        adj[row_indices] = torch.logical_or(adj[row_indices], adj[col_indices])
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(results, k=ke, largest=True)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
def construct_interaction_OnlyTranscription(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    sorted_index = torch.argsort(X_dense, dim=-1).to(dtype)
    results = []
    for i in range(n_spots):
        results.append(torch.sum(sorted_index[i] == sorted_index, dim=-1).cpu().numpy())
    results = torch.from_numpy(np.array(results)).to(device).to(dtype)
    # results = torch.corrcoef(X_dense)
    results.fill_diagonal_(float('-inf'))
    adj_3, _ = retain_top3(results, ke, largest=True)
    # adj_3, _ = retain_top3(results/3000*torch.corrcoef(X_dense), ke)

    # -------------------------------------------------------------------
    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # _,remote_3 = retain_top3(results, ke,largest=True)
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
def construct_interaction_OnlyTranscription_Euclidean(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    results = torch.cdist(X_dense, X_dense)
    results.fill_diagonal_(float('inf'))
    adj_3, _ = retain_top3(results, ke, largest=False)

    # -------------------------------------------------------------------
    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # _,remote_3 = retain_top3(results, ke,largest=True)
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
def construct_interaction_OnlyTranscription_Cosine(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    eps = torch.finfo(X_dense.dtype).eps
    X_dense_normalized = F.normalize(X_dense, p=2, dim=1, eps=eps)
    tsc = X_dense_normalized @ X_dense_normalized.T
    results = tsc
    results.fill_diagonal_(float('-inf'))
    adj_3, _ = retain_top3(results, ke, largest=True)

    # -------------------------------------------------------------------
    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # _,remote_3 = retain_top3(results, ke,largest=True)
    adata.obsm['remote_3'] = remote_3.cpu().numpy()
def construct_interaction_OnlyTranscription_Pearson(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    results = torch.corrcoef(X_dense)
    results.fill_diagonal_(float('-inf'))
    adj_3, _ = retain_top3(results, ke, largest=True)

    # -------------------------------------------------------------------
    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # _,remote_3 = retain_top3(results, ke,largest=True)
    adata.obsm['remote_3'] = remote_3.cpu().numpy()

def construct_interaction_OnlyTranscription_Spearman(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)

    order = torch.argsort(X_dense, dim=1)  # (n, d)
    ranks = torch.argsort(order, dim=1).to(torch.float32)
    ranks = ranks - ranks.mean(dim=1, keepdim=True)
    ranks = F.normalize(ranks, dim=1)

    results = ranks @ ranks.t()

    results.fill_diagonal_(float('-inf'))
    adj_3, _ = retain_top3(results, ke)

    # -------------------------------------------------------------------
    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # remote_3 = torch.topk(results, k=3, largest=False)[1]
    adata.obsm['remote_3'] = remote_3.cpu().numpy()

def construct_interaction_OnlyTranscription_Kendall(adata, ks=6, ke=3, device='cpu', dtype=torch.float32):
    n_spots = adata.n_obs

    X_dense = torch.from_numpy(adata.X).to(device)
    row_indices = torch.arange(n_spots, device=device)[:, None]

    results = torch.load(r"D:/JetBrains/PyCharm Programs/SJT/docs/DLPFC/Ablation Analysis/Adjacency Matrix/Kendall/151676.pt").to(device).to(dtype)
    results.fill_diagonal_(float('inf'))
    adj_3, _ = retain_top3(results, ke, largest=False)

    # -------------------------------------------------------------------
    adj = torch.logical_or(adj_3, adj_3.t()) + torch.eye(n_spots, device=device, dtype=dtype)
    # -------------------------------------------------------------------

    adata.obsm['adj'] = adj.cpu().numpy()

    indices = torch.where(adj_3 == 1)[1].reshape(-1, ke)
    adata.obsm['nearest_3'] = indices.cpu().numpy()

    X_ = F.normalize(X_dense, dim=-1)
    similarity = X_ @ X_.t()
    remote_3 = torch.topk(similarity, k=ke, largest=False)[1]
    # _, remote_3 = retain_top3(results, ke, largest=False)
    adata.obsm['remote_3'] = remote_3.cpu().numpy()


def calculate_row_sum(adata):
    """
    Calculating the Row-wise Sum of `adata.X`
    """
    if isinstance(adata.X, np.ndarray):
        row_sums = adata.X.sum(axis=1)
    elif sp.issparse(adata.X):
        row_sums = np.asarray(adata.X.sum(axis=1)).flatten()
    else:
        raise TypeError(
            f"adata.X is of an unsupported type: {type(adata.X)}. "
            "Expected NumPy ndarray or SciPy sparse matrix."
        )
    return row_sums


def get_order_of_magnitude_float(number):
    """
    Determining the Order of Magnitude of a Number
    """
    if number <= 0:
        print("number <= 0")
        exit()
    # For negative numbers, the order of magnitude is based on their absolute value
    abs_number = abs(number)

    exponent = math.floor(math.log10(abs_number))

    return 10.0 ** (exponent + 1)


def preprocess(adata, n_top_genes, genes_of_interest=None):
    adata.layers["counts"] = adata.X.copy()

    selection = adata.X.shape[1] > n_top_genes
    if selection:
        sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
        adata.uns["highly_variable"] = np.flatnonzero(adata.var["highly_variable"].to_numpy())
    # sc.pp.normalize_total(adata, target_sum=1e3)
    sc.pp.normalize_total(adata, target_sum=get_order_of_magnitude_float(calculate_row_sum(adata).mean()))
    sc.pp.log1p(adata)

    adata.layers["counts_normalized"] = adata.X.copy()

    if selection:
        if genes_of_interest is not None:
            hv = adata.var["highly_variable"].values
            keep = adata.var_names.isin(genes_of_interest)
            adata = adata[:, hv | keep].copy()
        else:
            adata = adata[:, adata.var['highly_variable']]
    return adata


def process_X(adata):
    adata_copy = adata.copy()
    if sp.issparse(adata.X):
        adata_copy.X = adata.X.toarray()
    return adata_copy


def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False

    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def combine_adj_diag(adata, adata_other, device):
    A = torch.from_numpy(adata.obsm['adj']).to(device)
    B = torch.from_numpy(adata_other.obsm['adj']).to(device)

    h_A, w_A = A.shape
    h_B, w_B = B.shape

    # Initialize a zero tensor of the combined size
    # This is the most memory and computationally efficient step
    result = torch.zeros((h_A + h_B, w_A + w_B), dtype=A.dtype, device=A.device)

    # Place A and B into the correct positions without creating new tensors
    result[:h_A, :w_A] = A
    result[h_A:, w_A:] = B

    return result.cpu().numpy()
