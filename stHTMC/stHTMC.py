import math

import torch
from .preprocess import *
import time
import random
import numpy as np
from .model import *
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import pandas as pd


class stHTMC():
    def __init__(self,
                 adata,
                 n_clusters=None,
                 device=torch.device('cpu'),
                 learning_rate=0.001,
                 learning_rate_sc=0.01,
                 weight_decay=0.00,
                 epochs=600,
                 hidden_dim=128,
                 dim_output=32,
                 random_seed=7887,
                 n_top_genes=3000,
                 data_path=None,
                 levels=[1, 1],
                 process=True,
                 genes_of_interest=None,
                 ks=6,
                 ke=3
                 ):
        self.adata = adata.copy()
        self.n_clusters = n_clusters
        self.device = device
        self.learning_rate = learning_rate
        self.learning_rate_sc = learning_rate_sc
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.random_seed = random_seed
        self.n_top_genes = n_top_genes
        self.data_path = data_path
        self.levels = levels
        self.process = process
        self.genes_of_interest=genes_of_interest
        self.ks = ks
        self.ke = ke

        fix_seed(self.random_seed)
        if self.process:
            self.adata = preprocess(self.adata, self.n_top_genes,self.genes_of_interest)
        self.adata=process_X(self.adata)

        construct_interaction(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_Kendall(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_NoOptimize(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_cos_transcription(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_corrcoef_transcription(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_Euclidean(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_Spearman(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlySpatial(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlyTranscription(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlyTranscription_Euclidean(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlyTranscription_Cosine(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlyTranscription_Pearson(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlyTranscription_Spearman(self.adata, device=self.device,ks=self.ks,ke=self.ke)
        # construct_interaction_OnlyTranscription_Kendall(self.adata, device=self.device,ks=self.ks,ke=self.ke)

        self.features = torch.FloatTensor(self.adata.X).to(self.device)
        self.adj = torch.FloatTensor(self.adata.obsm['adj']).to(self.device)
        self.nearest_3 = torch.IntTensor(self.adata.obsm['nearest_3']).to(self.device)
        self.remote_3 = torch.IntTensor(self.adata.obsm['remote_3']).to(self.device)

        self.dim_input = self.features.shape[1]
        self.dim_output = dim_output
        self.hidden_dim = hidden_dim

        self.model_name='stHTMC'

    def train(self):
        self.model = stHTMC_module(self.dim_input, self.hidden_dim, self.dim_output, self.adata.n_obs, self.n_clusters, self.levels).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate, weight_decay=self.weight_decay)

        self.model.train()

        for epoch in tqdm(range(self.epochs)):
            self.model.train()

            self.loss_w3, self.loss_resi2, self.rec, self.emb = self.model(self.features, self.adj, self.nearest_3, self.remote_3)

            self.loss_rec = F.mse_loss(self.features, self.rec)

            loss = self.loss_rec + self.loss_w3 + self.loss_resi2

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        print(self.loss_w3, self.loss_resi2, self.loss_rec)

        with torch.no_grad():
            self.model.eval()
            self.rec = self.model(self.features, self.adj, self.nearest_3, self.remote_3)[-2].detach().cpu().numpy()
            self.emb = self.model(self.features, self.adj, self.nearest_3, self.remote_3)[-1].detach().cpu().numpy()

            self.adata.obsm['emb'] = self.emb
            self.adata.obsm[f'emb_{self.model_name}'] = self.emb
            self.adata.obsm[f'imp_{self.model_name}'] = self.rec

        return self.adata

    def eval_result(self, num):
        self.model.eval()
        emb = self.model(self.features, self.adj, self.nearest_3, self.remote_3)[num].detach().cpu()
        self.model.train()
        return emb

    def compute_attention_entropy(self):
        with torch.no_grad():
            self.model.eval()
            self.model(self.features, self.adj, self.nearest_3, self.remote_3)
            entropies = []
            for att in (self.model._att_stage1, self.model._att_stage2):
                log_att = torch.where(att > 0, torch.log(att), torch.zeros_like(att))
                entropies.append(-(att * log_att).sum(dim=-1))
            mean_entropy = torch.stack(entropies).mean(dim=0).cpu().numpy()
        self.adata.obs['attention_entropy'] = mean_entropy
        return mean_entropy
