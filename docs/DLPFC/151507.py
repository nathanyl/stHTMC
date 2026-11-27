import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import multiprocessing as mp
from stHTMC import stHTMC
from stHTMC.utils import *

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
os.environ['R_HOME'] = r'D:\miniconda3\envs\SEDR\Lib\R'

dataset = '151673'
n_clusters = 5 if dataset in ['151669', '151670', '151671', '151672'] else 7
model_name='stHTMC'
adata_path=f"./{dataset}_adata_{model_name}.h5ad"

# read data
file_fold = 'D:/JetBrains/PyCharm Programs/Data/DLPFC/' + str(dataset)  # please replace 'file_fold' with the download path
adata = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()


model = stHTMC.stHTMC(adata, device=device, epochs=3000, n_clusters=n_clusters, data_path=file_fold,levels=[1,1])
adata = model.train()

clustering(adata, n_clusters, radius=25, method='mclust', refinement=True)  # For DLPFC dataset, we use optional refinement step.
adata.obs[model_name] = adata.obs["domain"]

df_meta = pd.read_csv(file_fold + '/metadata.tsv', sep='\t')
df_meta_layer = df_meta['layer_guess']
adata.obs['ground_truth'] = df_meta_layer.values
adata_copy = adata[~pd.isnull(adata.obs['ground_truth'])]

ARI = metrics.adjusted_rand_score(adata_copy.obs[model_name], adata_copy.obs['ground_truth'])
adata.uns['ARI'] = ARI
adata.uns[f'ARI_{model_name}'] = ARI
print('Dataset:', dataset)
print('ARI:', ARI)

adata.write(adata_path, compression='gzip')

# ======================================
fig, ax = plt.subplots(figsize=(4, 4))
sc.pl.spatial(adata,
              img_key="hires",
              spot_size=20,
              color=model_name,
              ax=ax,
              title=f"{model_name} (ARI=%.3f)" % adata.uns['ARI_' + model_name],
              frameon=False,
              # legend_loc=None,
              # legend_loc='on data',
              show=False)
ax.set_title(ax.get_title(), fontsize=16)

plt.tight_layout()
plt.savefig(
    f'./{dataset}_cluster.tif',
    bbox_inches='tight',
    dpi=600,
    pil_kwargs={'compression': 'tiff_lzw'}  # or 'tiff_adobe_deflate'
)
