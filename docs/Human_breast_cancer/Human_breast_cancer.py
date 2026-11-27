import os
import shutil

import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import matplotlib.pyplot as plt
from stHTMC import stHTMC

import matplotlib as mpl

mpl.rcParams['font.family'] = 'Arial'  # Or 'Helvetica', 'Times New Roman', etc.

# Run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# the location of R, which is necessary for mclust algorithm. Please replace the path below with local R installation path
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'

# the number of clusters
n_clusters = 20
model_name = 'stHTMC'
adata_path = f'./adata_{model_name}.h5ad'

# ==================================================================================
# ==================================================================================
file_fold = 'D:/JetBrains/PyCharm Programs/Data/Human_breast_cancer/'
adata = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()

df_meta = pd.read_csv(file_fold + '/metadata.tsv', sep='\t')
df_meta_layer = df_meta['ground_truth']
adata.obs['ground_truth'] = df_meta_layer.values
adata = adata[~pd.isnull(adata.obs['ground_truth'])]

model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_clusters=n_clusters, data_path=file_fold)
adata = model.train()
adata.write(adata_path, compression='gzip')
# exit()
# ==================================================================================
# ==================================================================================

adata = sc.read_h5ad(adata_path)
# print(adata)

title=f"{model_name} (emb)"
pre_label=f'emb_{model_name}'
# title=f"{model_name} (rec)"
# pre_label=f'imp_{model_name}'

from stHTMC.utils import clustering
clustering(adata, n_clusters, radius=25, method='mclust', refinement=True, key=pre_label)
adata.obs[pre_label] = adata.obs['domain']
ARI = metrics.adjusted_rand_score(adata.obs['ground_truth'], adata.obs[pre_label])
AMI = metrics.adjusted_mutual_info_score(adata.obs['ground_truth'], adata.obs[pre_label])
# V_measure = metrics.v_measure_score(adata.obs['ground_truth'], adata.obs[pre_label])
# SC = metrics.silhouette_score(adata.obsm['feature_pca'], adata.obs[pre_label])
adata.uns['ARI_' + model_name] = ARI
adata.uns['AMI_' + model_name] = AMI
# adata.uns['V_' + model_name] = V_measure
# adata.uns['SC_' + model_name] = SC

# # **********************************************************************************
# from sklearn.metrics import davies_bouldin_score
# from scipy.cluster.hierarchy import linkage, cophenet
# from scipy.spatial.distance import pdist
#
# # Extract data and cluster labels
# X = adata.obsm[pre_label]
# labels = adata.obs[pre_label].astype(int)
# db_score = davies_bouldin_score(X, labels)
#
# # --- Cophenetic Correlation Coefficient ---
# # Compute distance matrix
# distance_matrix = pdist(X)  # Euclidean distance on gene expression
# # Perform hierarchical clustering
# Z = linkage(distance_matrix, method='ward')  # 'ward' or other methods
# # Calculate Cophenetic Correlation Coefficient
# c, coph_dists = cophenet(Z, distance_matrix)
# adata.uns[f'DB_{model_name}'] = db_score
# adata.uns[f'CCC_{model_name}'] = c
# # **********************************************************************************


print(adata.uns['ARI_' + model_name])
print(adata.uns['AMI_' + model_name])
# print(adata.uns['V_' + model_name])
# print(adata.uns['SC_' + model_name])

lib = list(adata.uns["spatial"].keys())[0]
sf = adata.uns["spatial"][lib]["scalefactors"]["tissue_hires_scalef"]
adata.uns["raw_spatial"]=adata.obsm["spatial"]
adata.obsm["spatial"] = adata.obsm["spatial"] * sf

# fig, ax = plt.subplots(figsize=(4, 4))  # Ground truth
# sc.pl.spatial(adata,
#               img_key="hires",
#               ax=ax,
#               color="ground_truth",
#               title="Manual annotation",
#               # legend_loc="none",
#               # legend_loc="on data",
#               # scale_factor=1,
#               # spot_size=20,
#               # legend_fontsize=5,
#               # legend_fontoutline=2,  # Make legend text more readable
#               frameon=False,
#               show=False)
fig, ax = plt.subplots(figsize=(4, 4))
sc.pl.spatial(adata,
              img_key="hires",
              library_id=lib,
              scale_factor=1,  # make sure spots & labels land in the right pixel space
              spot_size=20,
              color=pre_label,
              ax=ax,
              title=f"{model_name} (ARI=%.3f)" % adata.uns['ARI_' + model_name],
              frameon=False,
              # legend_loc=None,
              # legend_loc='on data',
              show=False)
print(adata.uns[f"{pre_label}_colors"])
ax.set_title(ax.get_title(), fontsize=16)
plt.tight_layout()
plt.savefig(
    f'./cluster_{pre_label}_{n_clusters}.tif',
    # f'./Manual annotation.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)
# adata.obsm["spatial"]=adata.uns["raw_spatial"]
# adata.write(adata_path, compression='gzip')