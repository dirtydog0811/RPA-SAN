import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random


class Classifier_1fc(nn.Module):
    def __init__(self, n_channels, n_classes, droprate=0.0):
        super(Classifier_1fc, self).__init__()
        self.fc = nn.Linear(n_channels, n_classes)
        self.droprate = droprate
        if self.droprate != 0.0:
            self.dropout = torch.nn.Dropout(p=self.droprate)

    def forward(self, x):
        if self.droprate != 0.0:
            x = self.dropout(x)
        x = self.fc(x)
        return x


class residual_block(nn.Module):
    def __init__(self, nChn=512):
        super(residual_block, self).__init__()
        self.block = nn.Sequential(
            nn.Linear(nChn, nChn, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(nChn, nChn, bias=False),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        tt = self.block(x)
        x = x + tt
        return x


class DimReduction(nn.Module):
    def __init__(self, n_channels, m_dim=512, numLayer_Res=0):
        super(DimReduction, self).__init__()
        self.fc1 = nn.Linear(n_channels, m_dim, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.numRes = numLayer_Res

        self.resBlocks = []
        for ii in range(numLayer_Res):
            self.resBlocks.append(residual_block(m_dim))
        self.resBlocks = nn.Sequential(*self.resBlocks)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)

        if self.numRes > 0:
            x = self.resBlocks(x)

        return x


class Attention_Gated(nn.Module):
    def __init__(self, L=512, D=128, K=1):
        super(Attention_Gated, self).__init__()

        self.L = L
        self.D = D
        self.K = K

        self.attention_V = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh()
        )

        self.attention_U = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Sigmoid()
        )

        self.attention_weights = nn.Linear(self.D, self.K)

    def forward(self, x, isNorm=True):
        A_V = self.attention_V(x)
        A_U = self.attention_U(x)
        A = self.attention_weights(A_V * A_U)
        A = torch.transpose(A, 1, 0)

        if isNorm:
            A = F.softmax(A, dim=1)

        return A


class Attention_with_Classifier(nn.Module):
    def __init__(self, L=512, D=128, K=1, num_cls=2, droprate=0):
        super(Attention_with_Classifier, self).__init__()
        self.attention = Attention_Gated(L, D, K)
        self.classifier = Classifier_1fc(L, num_cls, droprate)

    def forward(self, x):
        AA = self.attention(x)
        afeat = torch.mm(AA, x)
        pred = self.classifier(afeat)
        return pred


class DTFD_MIL(nn.Module):
    def __init__(self, feat_dim=1024, hidden_dim=512, n_classes=2, num_group=4,
                 numLayer_Res=0, dropout=0.25):
        super(DTFD_MIL, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_group = num_group
        self.n_classes = n_classes

        self.dimReduction = DimReduction(feat_dim, hidden_dim, numLayer_Res)
        self.attention = Attention_Gated(hidden_dim)
        self.classifier = Classifier_1fc(hidden_dim, n_classes, dropout)
        self.instance_classifier = Attention_with_Classifier(
            L=hidden_dim,
            num_cls=n_classes,
            droprate=dropout
        )

    def forward(self, h):
        midFeat = self.dimReduction(h)

        A = self.attention(midFeat)
        slide_feat = torch.mm(A, midFeat)

        logits = self.classifier(slide_feat)

        instance_logits = self.instance_classifier(midFeat)

        return {
            'logits': logits,
            'instance_logits': instance_logits,
            'attention': A,
            'patch_features': midFeat,
            'slide_feat': slide_feat
        }

    def generate_pseudo_bags(self, h, num_group=None, distill_type='AFS', instance_per_group=1):
        if num_group is None:
            num_group = self.num_group

        self.eval()
        with torch.no_grad():
            midFeat = self.dimReduction(h)

            AA = self.attention(midFeat, isNorm=False).squeeze(0)

            N = h.shape[0]
            feat_index = list(range(N))
            random.shuffle(feat_index)
            index_chunk_list = np.array_split(np.array(feat_index), num_group)
            index_chunk_list = [sst.tolist() for sst in index_chunk_list]

            slide_pseudo_bags = []
            slide_sub_preds = []
            slide_sub_labels = []

            for tindex in index_chunk_list:
                idx_tensor = torch.LongTensor(tindex).to(h.device)
                tmidFeat = midFeat.index_select(dim=0, index=idx_tensor)

                tAA = AA.index_select(dim=0, index=idx_tensor)
                tAA = torch.softmax(tAA, dim=0)
                tattFeats = torch.einsum('ns,n->ns', tmidFeat, tAA)
                tattFeat_tensor = torch.sum(tattFeats, dim=0).unsqueeze(0)

                tPredict = self.classifier(tattFeat_tensor)
                slide_sub_preds.append(tPredict)

                patch_pred_logits = self.classifier.fc(tattFeats)
                patch_pred_softmax = torch.softmax(patch_pred_logits, dim=1)

                _, sort_idx = torch.sort(patch_pred_softmax[:, -1], descending=True)

                if distill_type == 'MaxMinS':
                    topk_idx_max = sort_idx[:instance_per_group].long()
                    topk_idx_min = sort_idx[-instance_per_group:].long()
                    topk_idx = torch.cat([topk_idx_max, topk_idx_min], dim=0)
                    d_inst_feat = tmidFeat.index_select(dim=0, index=topk_idx)
                elif distill_type == 'MaxS':
                    topk_idx_max = sort_idx[:instance_per_group].long()
                    d_inst_feat = tmidFeat.index_select(dim=0, index=topk_idx_max)
                elif distill_type == 'AFS':
                    d_inst_feat = tattFeat_tensor
                else:
                    d_inst_feat = tattFeat_tensor

                slide_pseudo_bags.append(d_inst_feat)

            slide_pseudo_bags = torch.cat(slide_pseudo_bags, dim=0)
            slide_sub_preds = torch.cat(slide_sub_preds, dim=0)

            gSlidePred = self.instance_classifier(slide_pseudo_bags)

            return {
                'pseudo_bags': slide_pseudo_bags,
                'sub_preds': slide_sub_preds,
                'slide_pred': gSlidePred,
                'num_groups': num_group
            }
