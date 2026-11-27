import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import matplotlib.pyplot as plt
import multiprocessing as mp
from stHTMC import stHTMC
import numpy as np

import matplotlib as mpl
mpl.rcParams['font.family'] = 'Arial'  # Or 'Helvetica', 'Times New Roman', etc.

# Run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# the location of R, which is necessary for mclust algorithm. Please replace the path below with local R installation path
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'

# the number of clusters
n_clusters = 10
model_name='stHTMC'
adata_path = f'./adata_{model_name}.h5ad'

# ============================================================================================
# ============================================================================================
file_fold = 'D:/JetBrains/PyCharm Programs/Data/Mouse_olfactory_bulb/10x Visium/'
adata = sc.read_visium(file_fold, count_file='Visium_Mouse_Olfactory_Bulb_filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()
adata.obsm['spatial']=adata.obsm['spatial'].astype('int')[:,[1,0]]

model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_clusters=n_clusters, data_path=file_fold)
adata = model.train()

adata.write(adata_path, compression='gzip')
# exit()
# ============================================================================================
# ============================================================================================

pre_label = f'emb_{model_name}'
adata = sc.read_h5ad(adata_path)

# ============================================================================
# ============================================================================
from stHTMC.utils import *
clustering(adata, n_clusters, key=pre_label,method='mclust')
adata.obs[pre_label]=adata.obs['domain']

# =========================================================
import scanpy as sc
from stHTMC.metrics import davies_bouldin, cophenetic_correlation

# Extract data and cluster labels
X = adata.obsm[pre_label]
# X = adata.X.toarray()
# labels = adata.obs['domain'].astype(int)
labels = adata.obs[pre_label].astype(int)

# Calculate Davies–Bouldin Index
db_score = davies_bouldin(X, labels)
print("Davies–Bouldin Index:", db_score)

# Cophenetic Correlation Coefficient (Ward dendrogram on Euclidean distances of X)
c = cophenetic_correlation(X)
print("Cophenetic Correlation Coefficient:", c)

adata.uns[f'DB_{pre_label}'] = db_score
adata.uns[f'CCC_{pre_label}'] = c

# ===============================================================
fig, ax = plt.subplots(1, 1, figsize=(4, 3))
import seaborn as sns

# rgb_values = sns.color_palette('Set3', n_clusters)

title_str = f'{model_name}\nDB={db_score:.3f}\nCCC={c:.3f}'
sc.pl.spatial(adata, img_key=None,color=pre_label, spot_size=120, show=False, ax=ax, title=title_str)

# ax.invert_yaxis()
title_object = ax.title
title_object.set_verticalalignment('top')
title_object.set_position([0.5, 0])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.set_xlabel('')
ax.set_ylabel('')

plt.tight_layout()
plt.savefig(
    f'./cluster.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)
# adata.write(adata_path, compression='gzip')
