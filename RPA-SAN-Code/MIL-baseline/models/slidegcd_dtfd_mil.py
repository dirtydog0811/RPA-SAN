import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from torch_scatter import scatter_mean
import torch_cluster
from torch_geometric.nn.conv import HypergraphConv
from torch_geometric.nn import GraphNorm

from .dtfd_mil import Attention_Gated, Classifier_1fc, Attention_with_Classifier, DimReduction


class AdaptiveGraphGenerator(nn.Module):
    def __init__(self, k=4, feat_dim=512):
        super(AdaptiveGraphGenerator, self).__init__()
        self.k = k

        self.fc = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.LeakyReLU(),
            nn.Linear(feat_dim // 2, feat_dim),
            nn.LeakyReLU()
        )

    def forward(self, x):
        x = self.fc(x)

        batch = torch.zeros(x.shape[0], dtype=torch.long).to(x.device)
        edge_index = self.graph_edge(x=x, k=self.k, batch=batch, cosine=True)
        edge_attr = scatter_mean(src=x[edge_index[0]], index=edge_index[1], dim=0)

        return edge_index, edge_attr

    def graph_edge(self, x: torch.Tensor, k: int, batch: Optional[torch.Tensor] = None, cosine: bool = False):
        edge_index = torch_cluster.knn(x, x, k, batch_x=batch, batch_y=batch, cosine=cosine)

        row, col = edge_index[1], edge_index[0]

        return torch.stack([row, col], dim=0)


class SlideGCN(torch.nn.Module):
    def __init__(self, feat_dim, num_node, out_dim):
        super().__init__()
        self.feat_dim = feat_dim
        self.num_node = num_node
        self.out_dim = out_dim
        self.hid_dim = self.feat_dim // 2

        self.hgc1 = HypergraphConv(self.feat_dim, self.feat_dim, use_attention=True)
        self.hgc2 = HypergraphConv(self.feat_dim, self.feat_dim, use_attention=True)

        self.norm1 = GraphNorm(self.feat_dim)
        self.norm2 = GraphNorm(self.feat_dim)

        self.fc1 = nn.Sequential(nn.Linear(self.feat_dim, self.hid_dim),
                                 nn.LeakyReLU())
        self.fc2 = nn.Sequential(nn.Linear(self.feat_dim, self.hid_dim),
                                 nn.LeakyReLU())

        self.attention = nn.Sequential(
            nn.Linear(self.num_node, self.num_node),
            nn.ReLU(),
            nn.Linear(self.num_node, 1)
        )

        self.classifier = nn.Sequential(nn.Linear(self.feat_dim + self.hid_dim * 2, self.out_dim))

    def forward(self, x, edge_index, edge_attr, return_feat=False):
        _x = self.hgc1(x, edge_index, hyperedge_attr=edge_attr)
        _x = self.norm1(_x)
        _x = F.leaky_relu(_x)
        out_1 = self.fc1(_x)

        _x = self.hgc2(_x, edge_index, hyperedge_attr=edge_attr)
        _x = self.norm2(_x)
        _x = F.leaky_relu(_x)
        out_2 = self.fc2(_x)

        out = torch.cat([x, out_1, out_2], dim=1)
        attn_score = self.attention(out.T)
        attn_score = torch.sigmoid(attn_score)
        attn_score = torch.squeeze(attn_score) - torch.mean(attn_score)

        out = torch.einsum('ij,j->ij', out, attn_score)
        logits = self.classifier(out)

        if return_feat:
            return logits, out
        else:
            return logits


class SlideGCD_DTFDMIL(nn.Module):
    def __init__(self, feat_dim=1024, num_classes=2, k=4, buffer_size=32, batch_size=1,
                 total_instance=1000, num_group=4, distill_type='AFS', numLayer_Res=0, droprate=0.):
        super().__init__()

        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.droprate = droprate
        self.total_instance = total_instance
        self.num_group = num_group
        self.distill_type = distill_type

        self.hidden_dim = self.feat_dim
        self.k = k
        self.buffer_size = buffer_size
        self.batch_size = batch_size

        self.dimReduction = DimReduction(self.feat_dim, self.feat_dim, numLayer_Res=numLayer_Res)
        self.attention = Attention_Gated(self.feat_dim)
        self.subClassifier = Classifier_1fc(self.feat_dim, self.num_classes, droprate=self.droprate)
        self.attCls = Attention_with_Classifier(L=self.feat_dim, num_cls=self.num_classes, droprate=self.droprate)

        self.register_buffer('rehearsal', torch.rand(self.buffer_size, self.hidden_dim))

        self.agg = AdaptiveGraphGenerator(feat_dim=self.hidden_dim, k=self.k)

        self.max_length = self.batch_size + self.buffer_size
        self.gcn = SlideGCN(self.hidden_dim, out_dim=self.num_classes, num_node=self.max_length)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0)

        batch_size = x.shape[0]

        feat_index = list(range(x.shape[1]))
        random.shuffle(feat_index)
        index_chunk_list = np.array_split(np.array(feat_index), self.num_group)
        index_chunk_list = [sst.tolist() for sst in index_chunk_list]

        pseudo_feat = []
        sub_preds = []
        for tindex in index_chunk_list:
            subFeat = torch.index_select(x, dim=1, index=torch.LongTensor(tindex).to(x.device))

            tmidFeat = self.dimReduction(subFeat)
            tAA = self.attention(tmidFeat).squeeze(-2)
            tattFeats = torch.einsum('bns,bn->bns', tmidFeat, tAA)
            af_inst_feat = torch.sum(tattFeats, dim=-2)
            tPredict = self.subClassifier(af_inst_feat)
            sub_preds.append(tPredict)
            if self.distill_type == 'AFS':
                pseudo_feat.append(torch.unsqueeze(af_inst_feat, dim=1))

        slide_pseudo_feat = torch.cat(pseudo_feat, dim=1)
        logits_mlp, slide_embeddings = self.attCls(slide_pseudo_feat)

        x_concat = torch.cat([slide_embeddings, self.rehearsal.view((-1, slide_embeddings.shape[1]))])
        edge_index, edge_attr = self.agg(x_concat)
        padded_x = torch.zeros((self.max_length, self.hidden_dim)).to(x_concat.device)
        padded_x[:x_concat.shape[0]] = x_concat
        logits_graph = torch.squeeze(self.gcn(padded_x, edge_index, edge_attr))[:batch_size, :]

        if self.training:
            self.update_buffer_FIFO(x_concat)

        return {
            'logits_mlp': logits_mlp,
            'logits_graph': logits_graph,
            'logits': logits_mlp,
            'sub_preds': torch.cat(sub_preds, dim=0),
            'slide_embeddings': slide_embeddings
        }

    def update_buffer_FIFO(self, x_concat):
        with torch.no_grad():
            self.rehearsal = x_concat[:self.buffer_size]
