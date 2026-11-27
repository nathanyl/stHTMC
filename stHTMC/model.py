import math

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from .utils import *


class stHTMC_module(Module):
    def __init__(self, in_features, hidden_dim, out_features, n_spots, n_clusters, levels=[1, 1], dropout=0.1):
        super(stHTMC_module, self).__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.out_features = out_features
        self.n_spots = n_spots
        self.n_clusters = n_clusters
        self.levels = levels
        self.dropout = dropout

        self.w1 = Parameter(torch.FloatTensor(self.in_features, self.hidden_dim))
        self.w3 = Parameter(torch.FloatTensor(self.n_spots, self.hidden_dim))
        self.w4 = Parameter(torch.FloatTensor(self.hidden_dim, self.out_features))

        self.aaaa1 = Parameter(torch.ones(self.n_spots, 1))

        self.w11 = Parameter(torch.FloatTensor(self.hidden_dim, self.in_features))

        self.resi1 = Parameter(torch.FloatTensor(self.hidden_dim, self.hidden_dim))
        self.resi2 = Parameter(torch.ones((self.n_spots, self.hidden_dim)))

        self.query = Parameter(torch.FloatTensor(self.hidden_dim, self.out_features))

        self.reset_parameters()

        get_atts = [self.compute_att0, self.compute_att1, self.compute_att2]
        self.get_att1 = get_atts[levels[0]]
        self.get_att2 = get_atts[levels[1]]

        self.count = 0

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.w1, gain=1.414)
        torch.nn.init.ones_(self.w3)
        torch.nn.init.xavier_uniform_(self.w4, gain=1.414)

        torch.nn.init.xavier_uniform_(self.w11, gain=1.414)

        torch.nn.init.xavier_uniform_(self.resi1, gain=1.414)

        torch.nn.init.xavier_uniform_(self.query, gain=1.414)

    def forward(self, feat, adj, nearest_3, remote_3):
        feat = F.dropout(feat, self.dropout, self.training)

        z_hidden = F.elu(torch.matmul(feat, self.w1)) + 1

        temp = (self.resi2.unsqueeze(1) * self.resi2[nearest_3]).sum(dim=-1)
        target_p = torch.ones_like(temp)
        loss_resi2 = F.mse_loss(temp, target_p)

        temp = (self.resi2.unsqueeze(1) * self.resi2[remote_3]).sum(dim=-1)
        target = torch.zeros_like(temp)
        loss_resi2 = loss_resi2 + F.mse_loss(temp, target)
        z_hidden = z_hidden + self.aaaa1 * torch.matmul(z_hidden, self.resi1) * self.resi2

        temp = (self.w3.unsqueeze(1) * self.w3[nearest_3]).sum(dim=-1)
        loss_w3 = F.mse_loss(temp, target_p)

        temp = (self.w3.unsqueeze(1) * self.w3[remote_3]).sum(dim=-1)
        loss_w3 = loss_w3 + F.mse_loss(temp, target)

        q = z_hidden * self.w3
        att = self.get_att1(q, adj)
        if not self.training:
            self._att_stage1 = att
        z_hidden = torch.matmul(att, z_hidden)

        z = torch.matmul(z_hidden, self.w4)
        z_hidden = torch.matmul(z, self.w4.t())

        q = z_hidden * self.w3
        att = self.get_att2(q, adj)
        if not self.training:
            self._att_stage2 = att
        z_hidden = torch.matmul(att, z_hidden)

        h = F.elu(torch.matmul(z_hidden, self.w11)) + 1

        return loss_w3, loss_resi2, h, z_hidden

    def compute_att0(self, q, adj):
        q = F.normalize(q, dim=-1)
        similarity = torch.matmul(q, q.t())
        return softmax(similarity, adj)

    def compute_att1(self, q, adj):
        eps = torch.finfo(q.dtype).eps
        norms = torch.pow(torch.norm(q, p=2, dim=-1, keepdim=True), 2)
        similarity = torch.matmul(q, q.t())
        similarity = similarity / norms
        # similarity = similarity / (norms+eps)

        return softmax(similarity, adj)

    # SCA
    def compute_att2(self, q, adj):
        eps=torch.finfo(q.dtype).eps
        Q = F.normalize(torch.matmul(q, self.query), p=2, dim=1, eps=eps)
        cosineQ=Q@Q.T
        a,b=torch.matmul(q, q.t()),cosineQ
        prod=a*b
        similarity =  torch.where((a<0)&(b<0),-prod,prod)



        return softmax(similarity, adj)

