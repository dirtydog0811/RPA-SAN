"""
MIL_fc模型定义
"""

import torch
import torch.nn as nn


class MIL_fc(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=512, n_classes=2, dropout=0.25):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(hidden_dim, n_classes)

    def extract_patch_features(self, h):
        """提取patch特征"""
        return self.fc(h)

    def forward(self, h):
        patch_features = self.extract_patch_features(h)
        logits = self.classifier(patch_features.mean(dim=0, keepdim=True))
        return {
            'patch_features': patch_features,
            'logits': logits
        }
