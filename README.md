# stHTMC

Source code of the paper *stHTMC identifies spatial domains using cell-type-modulated contrastive learning on hierarchical spatio-transcriptional graphs* (Genome Research). A snapshot of this repository is the paper's Supplemental Code.

![stHTMC](./stHTMC.jpg)

## Overview

stHTMC is a graph autoencoder that identifies spatial domains in spatially resolved transcriptomics data.

- **Hierarchical spatial-transcriptional graph**: spatial distance selects the candidate neighbors of each spot, and expression similarity keeps only the most similar of them; the graph adapts to the local spot density.
- **Type-modulated contrastive learning**: the contrastive loss acts on learnable per-spot modulation vectors, not on the embeddings. The vectors adjust how the features of each spot are updated and how its neighbors are weighted.
- **Strict Concordance Attention (SCA)**, optional: aggregation is restricted to neighbors that are highly concordant with the spot, preserving the boundaries between thin adjacent layers.

Spatial domains are obtained by clustering the learned representation (mclust or Louvain).

## Installation

```bash
conda env create -f environment.yml
conda activate stHTMC
```

`environment.yml` is the exact environment used for the paper, built on Windows: Python 3.10, PyTorch 2.2.2 (CUDA 11.8), Scanpy 1.9.3, anndata 0.11.4, R 4.0.3 and rpy2 3.5.13. On other systems, install the same versions with the commands in `environment.txt`.

mclust clustering also needs the R package mclust (`install.packages("mclust")` in that R), and `R_HOME` at the top of each script must point to that R installation. A CUDA GPU is recommended; the scripts fall back to the CPU.

## Repository layout

```
stHTMC/              the method
    preprocess.py    preprocessing and the hierarchical spatial-transcriptional graph
    model.py         graph autoencoder
    stHTMC.py        training; levels=[2, 2] trains stHTMC-SCA
    utils.py         clustering (mclust, Louvain, Leiden)
    metrics.py       evaluation metrics of the paper
docs/                one script per dataset, and the analysis folders listed under Usage
```

## Usage

**Dataset scripts** (e.g. `docs/DLPFC/151507.py`) train stHTMC on one dataset, cluster the learned representation and plot the spatial domains. Set the data path (`file_fold` or `file_path`) and `R_HOME` at the top of the script, then run it from its own folder with the repository root on `PYTHONPATH`:

```bash
cd docs/DLPFC
PYTHONPATH=../.. python 151507.py
```


**Analysis folders** read only the files placed in the folder and write only into it; the docstring at the top of each script lists the files it needs. The outputs of the comparison methods (STAGATE, SEDR, GraphST, stDCL) were produced with their own software and are not part of this repository.

| Folder | Computes | Figure |
|---|---|---|
| `docs/Mouse_Brain/evaluation_metrics/` | 15 metrics without annotations, six methods, two mouse brain sections | Fig. 4C,D; Supplemental Fig. S5C,D |
| `docs/Mouse_Brain/entropy_heatmap/` | attention entropy of every spot, stHTMC vs. stHTMC-SCA | Fig. 4E |
| `docs/Mouse_olfactory_bulb/evaluation_metrics/` | 15 metrics without annotations, five methods, three olfactory bulb datasets | Supplemental Figs. S7–S9 |
| `docs/Mouse Embryo/region_recovery/` | union and single-domain F1 scores of every annotated region; AGM maps | Fig. 6C,D |

## Data availability

All datasets are publicly available:

| Dataset | Platform | Source | Scripts |
|---|---|---|---|
| Human dorsolateral prefrontal cortex (DLPFC), 12 sections | 10x Visium | [spatialLIBD](http://research.libd.org/spatialLIBD/) | `docs/DLPFC/` |
| Adult Mouse Brain Section 1 (Coronal) | 10x Visium | [10x Genomics](https://www.10xgenomics.com/datasets/adult-mouse-brain-section-1-coronal-stains-dapi-anti-neu-n-1-standard-1-1-0) | `docs/Mouse_Brain/` |
| Mouse Brain Serial Section 2 (Sagittal-Posterior) | 10x Visium | [10x Genomics](https://www.10xgenomics.com/datasets/mouse-brain-serial-section-2-sagittal-posterior-1-standard) | `docs/Mouse_Brain/` |
| Mouse olfactory bulb | Stereo-seq | [SEDR analyses repository](https://github.com/JinmiaoChenLab/SEDR_analyses) | `docs/Mouse_olfactory_bulb/` |
| Mouse olfactory bulb | Slide-seqV2 | [Broad Institute Single Cell Portal, SCP815](https://singlecell.broadinstitute.org/single_cell/study/SCP815/highly-sensitive-spatial-transcriptomics-at-near-cellular-resolution-with-slide-seqv2#study-summary) | `docs/Mouse_olfactory_bulb/` |
| Mouse olfactory bulb | 10x Visium | [10x Genomics](https://www.10xgenomics.com/datasets/adult-mouse-olfactory-bulb-1-standard-1) | `docs/Mouse_olfactory_bulb/` |
| Mouse embryo, six sections (E9.5, E10.5) | Stereo-seq | [MOSTA](https://db.cngb.org/stomics/mosta/) | `docs/Mouse Embryo/` |
| Human breast cancer (Block A Section 1) | 10x Visium | [10x Genomics](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0) | `docs/Human_breast_cancer/` |

## Citation

Lin Yuan, Jinting Sha, Qingxiang Wang, Lan Ye, Chun-Hou Zheng, De-Shuang Huang. stHTMC identifies spatial domains using cell-type-modulated contrastive learning on hierarchical spatio-transcriptional graphs. *Genome Research*.

## License

MIT License; see [LICENSE](./LICENSE).
