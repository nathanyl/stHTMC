import numpy as np
import pandas as pd
from sklearn import metrics
import scanpy as sc
import ot
from sklearn.decomposition import PCA
import torch
import matplotlib.pyplot as plt
import os
import shutil
from scipy.stats import entropy

def prepare_directory(directory_path):
    if not os.path.exists(directory_path):
        # (1) Create the directory if it does not exist
        os.makedirs(directory_path)
    else:
        # (2) Clear all files and subdirectories in the directory
        for item in os.listdir(directory_path):
            item_path = os.path.join(directory_path, item)
            try:
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)  # Remove file or link
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)  # Remove subdirectory and its contents
            except Exception as e:
                print(f"Failed to delete {item_path}. Reason: {e}")


def ceil_log2(n):
    """
    $\lceil \log_{2}N \rceil$
    """
    if n < 1:
        raise ValueError("n must be a positive integer")
    return (n - 1).bit_length()


def max_SJT(x, mask):
    x_ = torch.where(mask.to(torch.bool), x, float('-inf'))
    return torch.amax(x_, dim=-1, keepdim=True)


def min_SJT(x, mask):
    x_ = torch.where(mask.to(torch.bool), x, float('inf'))
    return torch.amin(x_, dim=-1, keepdim=True)


def mean_SJT(x, mask):
    x_ = torch.where(mask.to(torch.bool), x, 0)
    return torch.sum(x_, dim=-1, keepdim=True) / torch.sum(mask, dim=-1, keepdim=True)


def softmax_(x):
    x = torch.where(x <= 0, -torch.inf, x)
    x = torch.softmax(x, dim=-1, dtype=torch.float32)
    return torch.where(torch.isnan(x), 0, x)


def softmax(x, mask):
    x = torch.where(mask.to(torch.bool), x, -torch.inf)
    # torch.sparse.mm
    x = torch.softmax(x, dim=-1, dtype=torch.float32)  # When the input value x is excessively large, `torch.softmax` uses subtracting the maximum value as its default numerical stability strategy.
    return x



def retain_top3(x, k=3, largest=True):
    # Get the indices of the top 3 elements in each row
    _, indices = torch.topk(x, k=k, dim=1, largest=largest)
    # Create a mask with 1s at the top indices
    mask = torch.zeros_like(x)
    src = torch.ones_like(indices, dtype=mask.dtype)
    mask.scatter_(1, indices, src)
    # Zero out elements not in the top 3
    return mask, indices


def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='feature_pca', random_seed=2020):
    """\
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """

    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library("mclust")

    import rpy2.robjects.numpy2ri
    rpy2.robjects.numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']

    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata


def clustering(adata, n_clusters=7, radius=50, key='emb', method='mclust', start=0.1, end=2.0, increment=0.01, refinement=False):
    """\
    Spatial clustering based the learned representation.

    Parameters
    ----------
    adata : anndata
        AnnData object of scanpy package.
    n_clusters : int, optional
        The number of clusters. The default is 7.
    radius : int, optional
        The number of neighbors considered during refinement. The default is 50.
    key : string, optional
        The key of the learned representation in adata.obsm. The default is 'emb'.
    method : string, optional
        The tool for clustering. Supported tools include 'mclust', 'leiden', and 'louvain'. The default is 'mclust'.
    start : float
        The start value for searching. The default is 0.1.
    end : float
        The end value for searching. The default is 3.0.
    increment : float
        The step size to increase. The default is 0.01.
    refinement : bool, optional
        Refine the predicted labels or not. The default is False.

    Returns
    -------
    None.

    """

    pca = PCA(n_components=20, random_state=42)
    # pca = PCA(n_components=n_clusters * 2, random_state=42)
    embedding = pca.fit_transform(adata.obsm[key].copy())
    # embedding = pca.fit_transform(adata.X.copy())
    adata.obsm['feature_pca'] = embedding
    # adata.obsm['feature_pca'] = adata.obsm['emb'].copy()
    # adata.obsm['feature_pca'] = adata.X.toarray().copy()

    res=None
    if method == 'mclust':
        adata = mclust_R(adata, used_obsm='feature_pca', num_cluster=n_clusters)
        adata.obs['domain'] = adata.obs['mclust']
    elif method == 'leiden':
        res = search_res(adata, n_clusters, use_rep='feature_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.leiden(adata, random_state=0, resolution=res)
        adata.obs['domain'] = adata.obs['leiden']
    elif method == 'louvain':
        res = search_res(adata, n_clusters, use_rep='feature_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.louvain(adata, random_state=0, resolution=res)
        adata.obs['domain'] = adata.obs['louvain']

    if refinement:
        new_type = refine_label(adata, radius, key='domain')
        adata.obs['domain'] = new_type
    return res

def refine_label(adata, radius=50, key='label'):
    n_neigh = radius
    new_type = []
    old_type = adata.obs[key].values

    # calculate distance
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')

    n_cell = distance.shape[0]

    for i in range(n_cell):
        vec = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh + 1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)

    new_type = [str(i) for i in list(new_type)]
    # adata.obs['label_refined'] = np.array(new_type)

    return new_type


def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):
    '''\
    Searching corresponding resolution according to given cluster number

    Parameters
    ----------
    adata : anndata
        AnnData object of spatial data.
    n_clusters : int
        Targetting number of clusters.
    method : string
        Tool for clustering. Supported tools include 'leiden' and 'louvain'. The default is 'leiden'.
    use_rep : string
        The indicated representation for clustering.
    start : float
        The start value for searching.
    end : float
        The end value for searching.
    increment : float
        The step size to increase.

    Returns
    -------
    res : float
        Resolution.

    '''
    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
            sc.tl.leiden(adata, random_state=0, resolution=res)
            count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
            print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
            sc.tl.louvain(adata, random_state=0, resolution=res)
            count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique())
            print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique <= n_clusters:
            label = 1
            break

    assert label == 1, "Resolution is not found. Please try bigger range or smaller step!."

    return res
