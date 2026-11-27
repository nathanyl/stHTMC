import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import multiprocessing as mp
import matplotlib.pyplot as plt
from stHTMC import stHTMC
import numpy as np

import matplotlib as mpl

mpl.rcParams['font.family'] = 'Arial'  # Or 'Helvetica', 'Times New Roman', etc.

# Run device，by default, the package is implemented on 'cpu'. We recommend using GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# the location of R, which is necessary for mclust algorithm. Please replace it with local R installation path
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'

n_clusters = 10
model_name='stHTMC'
adata_path=f'./adata_{model_name}.h5ad'

# ============================================================================================
# ============================================================================================
file_path = 'D:/JetBrains/PyCharm Programs/Data/Mouse_olfactory_bulb/Slide-seqV2/'
if not os.path.exists(file_path + 'Slide-seqV2.h5ad'):
    counts = pd.read_csv(file_path + 'Puck_200127_15.digital_expression.txt', sep='\t', index_col=0).T
    adata = sc.AnnData(counts)
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32)

    df_pos = pd.read_csv(file_path + 'Puck_200127_15_bead_locations.csv', sep=',', index_col=0)
    adata.obsm['spatial'] = df_pos[['xcoord', 'ycoord']].values

    adata.write(file_path + 'Slide-seqV2.h5ad')
else:
    adata = sc.read_h5ad(file_path + 'Slide-seqV2.h5ad')
adata.var_names_make_unique()

# can be downloaded from https://drive.google.com/drive/folders/10lhz5VY7YfvHrtV40MwaqLmWz56U9eBP?usp=sharing
used_barcode = pd.read_csv(file_path + 'used_barcodes.txt', sep='\t', header=None)
used_barcode = used_barcode[0]
adata = adata[used_barcode,]

genes_of_interest = ['Pcp4', 'Gad1', 'Apod', 'Kctd12', 'Gabra1', 'Shisa3', 'Doc2g', 'Cck', 'Calb2', 'Slc6a11', 'Nrgn', 'Penk', 'Mbp', 'Sox11', 'Top2a', 'Mki67', "Gfap"]
genes_of_interest = None

model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_top_genes=10000, n_clusters=n_clusters, data_path=file_path, genes_of_interest=genes_of_interest)
adata = model.train()
adata.write(adata_path, compression='gzip')
# exit()
# ============================================================================================
# ============================================================================================

adata = sc.read_h5ad(adata_path)

pre_label = f'emb_{model_name}'

# ============================================================================
# ============================================================================
from stHTMC.utils import *
clustering(adata, n_clusters, key=pre_label, method='mclust')
adata.obs[pre_label]=adata.obs['domain']


# ============================================================================
# ============================================================================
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

adata.write(adata_path, compression='gzip')
# =========================================================================

fig, ax = plt.subplots(1, 1, figsize=(4, 3))
import seaborn as sns

# rgb_values = sns.color_palette('Set3', n_clusters)

title_str = f'{model_name}\nDB={db_score:.3f}\nCCC={c:.3f}'
sc.pl.spatial(adata, color=pre_label, spot_size=40, show=False, ax=ax, title=title_str)
# sc.pl.spatial(adata, color=model_name, spot_size=40, show=False, ax=ax, title=title_str, legend_loc=None)

ax.invert_yaxis()
title_object = ax.title
title_object.set_verticalalignment('top')
title_object.set_position([0.5, 0])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.set_xlabel('')
ax.set_ylabel('')

# plt.rcParams.update({
#     # 'axes.titlesize': 20,
#     # 'axes.titleweight': 'bold',
#     'font.family': 'sans-serif',  # Example global font family
#     'font.sans-serif': ['Times New Roman'],  # Specify preferred sans-serif fonts
# })
plt.tight_layout()
plt.savefig(
    f'./cluster_{pre_label}.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)
