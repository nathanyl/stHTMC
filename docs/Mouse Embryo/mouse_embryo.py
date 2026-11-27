import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import numpy as np
import matplotlib.pyplot as plt
from stHTMC import stHTMC
from sklearn.decomposition import PCA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'
n_clusters = 22

model_name = 'stHTMC'

sample = 'E9.5_E1S1'
# sample = 'E9.5_E2S1'
# sample = 'E9.5_E2S2'
# sample = 'E9.5_E2S3'
# sample = 'E9.5_E2S4'
# sample = 'E10.5_E1S1'

adata_path=f"./{sample}_adata_{model_name}.h5ad"
# ===========================================================================
# ===========================================================================
file_path = 'D:/JetBrains/PyCharm Programs/Data/Mouse_Embryo/' + sample + '.MOSTA/'  #please replace 'file_path' with the download path
adata_ = sc.read_h5ad(file_path + sample + '.MOSTA.h5ad')
adata_.var_names_make_unique()
adata = adata_.copy()
adata.X = adata_.layers['count']

model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_clusters=n_clusters, data_path=file_path)
adata = model.train()

adata.write(adata_path, compression='gzip')
# exit()
# ===========================================================================
# ===========================================================================

adata = sc.read_h5ad(adata_path)
# print(adata)
# exit()
adata.obsm["emb"] = adata.obsm[f"imp_{model_name}"]

# n_clusters=len(adata.obs["annotation"].unique())
# resolution=-1

title = f"{model_name}"

tool = 'mclust'  # mclust, leiden, and louvain
tool = 'louvain'  # mclust, leiden, and louvain
from stHTMC.utils import *

if tool == 'mclust':
    clustering(adata, n_clusters, method=tool)
elif tool in ['leiden', 'louvain']:
    resolution = clustering(adata, n_clusters, method=tool, start=0.1, end=2.5, increment=0.01)
adata.obs[model_name] = adata.obs["domain"]
# sc.tl.umap(adata)

# calculate metric ARI
ARI = metrics.adjusted_rand_score(adata.obs[model_name], adata.obs['annotation'])
adata.uns['ARI'] = ARI
adata.uns[f'ARI_{model_name}'] = ARI
# adata.write(adata_path, compression='gzip')

import matplotlib.pyplot as plt

adata.obsm['spatial'][:, 1] = -1 * adata.obsm['spatial'][:, 1]

plot_color = ["#F56867", "#556B2F", "#C798EE", "#59BE86", "#006400", "#8470FF",
              "#CD69C9", "#EE7621", "#B22222", "#FFD700", "#CD5555", "#DB4C6C",
              "#8B658B", "#1E90FF", "#AF5F3C", "#CAFF70", "#F9BD3F", "#DAB370",
              "#877F6C", "#268785", '#82EF2D', '#B4EEB4']
import colorcet as cc
import seaborn as sns

rgb_values = sns.color_palette(cc.glasbey, len(adata.obs[model_name].unique()))
# rgb_values = sns.color_palette('Set3', len(adata.obs['domain'].unique()))
color_fine = dict(zip(list(adata.obs[model_name].unique()), rgb_values))

fig, ax = plt.subplots(figsize=(4.3, 4))  # Ground truth
# fig, ax = plt.subplots(figsize=(3, 4))  # Ground truth
sc.pl.embedding(adata, basis="spatial",
                color=model_name,
                s=42,
                show=False,
                # palette=color_fine,
                palette=plot_color,
                # legend_loc='none',
                frameon=False,
                title=title+f"\nARI={adata.uns[f'ARI_{model_name}']:0.4f}",
                ax=ax)

ax.set_title(ax.get_title(), fontsize=20)
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_xticks([])
ax.set_yticks([])
plt.tight_layout()
plt.savefig(
    f'./cluster_{resolution}.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)

# sc.pl.umap(adata, color=["annotation", model_name], title=["Ground Truth", model_name],show=False)
# plt.savefig(
#     f'./umap_{resolution}.tif',
#     bbox_inches='tight',
#     dpi=600,
#     pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
# )
