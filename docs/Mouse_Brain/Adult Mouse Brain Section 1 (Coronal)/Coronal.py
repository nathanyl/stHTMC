import os
import shutil

import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import multiprocessing as mp
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

mpl.rcParams['font.family'] = 'Arial'  # Or 'Helvetica', 'Times New Roman', etc.
# You can also set other properties like font size if needed
# mpl.rcParams['font.size'] = 12
# ===========================================================

# Run device, by default, the package is implemented on 'cpu'. We recommend using GPU.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# the location of R, which is necessary for mclust algorithm. Please replace the path below with local R installation path
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'

n_clusters = 23

model_name = 'stHTMC'
adata_path=f'./adata_{model_name}.h5ad'

# ===============================================
# ===============================================
file_fold = 'D:/JetBrains/PyCharm Programs/Data/Adult Mouse Brain Section 1 (Coronal)/'  # please replace 'file_fold' with the download path
adata = sc.read_visium(file_fold, count_file='V1_Adult_Mouse_Brain_Coronal_Section_1_filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()
adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=np.float64)


from stHTMC import stHTMC
model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_clusters=n_clusters, data_path=file_fold,levels=[1,1])
adata = model.train()

adata.write(adata_path, compression='gzip')
# exit()
# ===============================================
# ===============================================

adata = sc.read_h5ad(adata_path)
# print(adata)
# exit()
# title=f"{model_name} (rec)"
# pre_label=f"imp_{model_name}"
title=f"{model_name} (emb)"
pre_label=f"emb_{model_name}"

feature_type = pre_label


sc.pp.neighbors(adata, use_rep=feature_type,random_state=41)
sc.tl.umap(adata,random_state=41)

lib = list(adata.uns["spatial"].keys())[0]
sf = adata.uns["spatial"][lib]["scalefactors"]["tissue_hires_scalef"]
adata.uns["raw_spatial"]=adata.obsm["spatial"]
adata.obsm["spatial"] = adata.obsm["spatial"] * sf


start, end, increment = 0, 1.3, 0.01
for res in sorted(list(np.arange(start, end, increment)), reverse=True):
    sc.tl.louvain(adata, resolution=res, key_added=pre_label,random_state=41)
    count_unique = len(np.unique(adata.obs[pre_label]))
    print('resolution={}, cluster number={}'.format(res, count_unique))
    if count_unique <= n_clusters:
        resolution = res
        break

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
)
ax.set_title(ax.get_title(), fontsize=20)

plt.tight_layout()
plt.savefig(
    f'./cluster_{feature_type}_{resolution}.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)
# adata.obsm["spatial"]=adata.uns["raw_spatial"]
# adata.write(adata_path, compression='gzip')
