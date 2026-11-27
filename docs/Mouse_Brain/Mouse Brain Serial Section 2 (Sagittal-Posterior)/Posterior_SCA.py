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

n_clusters = 25

model_name = 'stHTMC'

# adata_path= f'./adata_{model_name}_SCA_add_genes.h5ad'
adata_path= f'./adata_{model_name}_SCA.h5ad'
# adata_path= f'./adata_{model_name}_no_att.h5ad'

# ===============================================
# ===============================================
file_fold = 'D:/JetBrains/PyCharm Programs/Data/Mouse Brain Serial Section 2 (Sagittal-Posterior)/'  # please replace 'file_fold' with the download path
adata = sc.read_visium(file_fold, count_file='V1_Mouse_Brain_Sagittal_Posterior_Section_2_filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()
adata.obsm["spatial"] = np.asarray(adata.obsm["spatial"], dtype=np.float64)


from stHTMC import stHTMC
# ==================================================
# To run the no-att version, please comment out the two lines `z_hidden = torch.matmul(att, z_hidden)` in "model.py".
# ==================================================

genes = ["Prox1", "Dsp", "Tdo2", "Calb1", "C1ql2", "Lrrtm4", "Lct", "Gsg1l", "Cpne7", "Wfs1", "Fibcd1", "Hpca", "Itpka", "Bcl11b", "Ctip2", "Neurod6", "Satb2", "Man1a", "Lrmp", "Ndst4", "Nov", "Ccn3", "Mpped1", "Pvrl3", "Nectin-3", "Cpne4", "Nptx1", "Ly6h", "Dock10", "Cck", "Pcp4", "Amigo2", "RGS14", "STEP", "Ptpn5", "Cacng5", "Avpr1b", "Ntf3", "Actn2", "Cabp7", "Fn1", "S100b", "Dlk1", "Tpbg", "Nts", "Gpc3", "Cbln4", "Ly6g6e", "Nr4a2", "Teddm3", "Tle4", "Ttr", "Folr1", "Prlr", "Aqp1", "Otx2", "Kcnj13", "Foxj1", "Ccdc153", "Rarres2", "Pifo", "Tmem212", "Cd24a", "Vim", "Lef1", "Pcp2", "Car8", "Calb1", "Ppp1r17", "Gabra6", "Neurod1", "Zic1", "Itpr1", "Grid2", "Aldolase C", "Aldoc", "Grm1", "mGluR1", "Lhx1", "Lhx5", "Rgs8", "Cbln1", "Cbln3", "Pvalb", "Gad1", "Gad2", "Homer3", "Slc1a6", "Hpca", "Cck", "Nrgn", "Mbp", "Plp1", "Mobp", "Mag", "Mog", "Cnp", "Olig2", "Trf", "Nefl", "Nefm", "Nefh", "Ttr", "Folr1", "Car12", "Prlr", "Foxj1", "Clic6", "Kcnj13", "Aqp1", "Otx2", "Cux1", "Cux2", "Rorb", "Ctip2", "Bcl11b", "Tbr1", "Foxp2", "Fezf2", "Satb2", "Mef2c", "Sox5", "Etv1", "Lamp5", "Sst", "Vip", "Ndnf", "Reln", "Tcf7l2", "Gbx2", "Rora", "Prox1", "Lef1", "Foxp2", "Nr4a2", "Slc17a6", "Vglut2", "Pou3f1", "Irx3", "Tbr2", "Eomes", "Lmx1a", "Atoh1", "Ptf1a", "Pou4f1", "Barhl1", "Spp1", "Cck", "trigeminal", "Mafb", "Fn1", "Tac1", "Tac2", "Calb2", "Camk2a", "Kcng4", "Pde1c", "Zbtb16", "Baiap3", "Irx2", "Gm11549", "Hs3st2", "C1ql2", "Penk", "Adcy1", "Grin2c", "Nrep"]
genes = ["Grid2", "Homer3", "Ppp1r17", "Calb1", "Car8"]
genes = list(dict.fromkeys(genes))
genes = None
model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_clusters=n_clusters, data_path=file_fold,levels=[2,2], genes_of_interest=genes)
adata = model.train()

adata.write(adata_path)
# exit()
# ===============================================
# ===============================================

adata = sc.read_h5ad(adata_path)
# print(adata)
# exit()

# title=f"{model_name} (SCA, rec)"
# pre_label=f'imp_{model_name}'
title=f"{model_name} (SCA, emb)"
pre_label=f'emb_{model_name}'
feature_type = pre_label

sc.pp.neighbors(adata, use_rep=feature_type, random_state=42)
sc.tl.umap(adata, random_state=42)

lib = list(adata.uns["spatial"].keys())[0]
sf = adata.uns["spatial"][lib]["scalefactors"]["tissue_hires_scalef"]
adata.uns["raw_spatial"]=adata.obsm["spatial"]
adata.obsm["spatial"] = adata.obsm["spatial"] * sf

start, end, increment = 0, 2.5, 0.01
for res in sorted(list(np.arange(start, end, increment)), reverse=True):
    sc.tl.louvain(adata, resolution=res, key_added=pre_label, random_state=42)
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
    f'./SCA_cluster_{feature_type}_{resolution}.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)
# adata.obsm["spatial"]=adata.uns["raw_spatial"]
# adata.write(adata_path, compression='gzip')


