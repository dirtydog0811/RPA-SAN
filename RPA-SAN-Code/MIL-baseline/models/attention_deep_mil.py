import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, L=512, D=128, K=1):
        super(Attention, self).__init__()
        self.L = L
        self.D = D
        self.K = K

        self.attention = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh(),
            nn.Linear(self.D, self.K)
        )

    def forward(self, H):
        A = self.attention(H)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)
        return A


class GatedAttention(nn.Module):
    def __init__(self, L=512, D=128, K=1):
        super(GatedAttention, self).__init__()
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

        self.attention_w = nn.Linear(self.D, self.K)

    def forward(self, H):
        A_V = self.attention_V(H)
        A_U = self.attention_U(H)
        A = self.attention_w(A_V * A_U)
        A = torch.transpose(A, 1, 0)
        A = F.softmax(A, dim=1)
        return A


class AttentionDeepMIL(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=512, n_classes=2,
                 dropout=0.25, gated=False, attention_dim=128):
        super(AttentionDeepMIL, self).__init__()

        self.L = hidden_dim
        self.D = attention_dim
        self.K = 1
        self.n_classes = n_classes
        self.gated = gated

        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if gated:
            self.attention = GatedAttention(self.L, self.D, self.K)
        else:
            self.attention = Attention(self.L, self.D, self.K)

        self.classifier = nn.Sequential(
            nn.Linear(self.L * self.K, n_classes)
        )

    def forward(self, h):
        H = self.feature_extractor(h)

        A = self.attention(H)

        M = torch.mm(A, H)

        logits = self.classifier(M)
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(Y_prob, dim=1)

        return {
            'logits': logits,
            'Y_prob': Y_prob,
            'Y_hat': Y_hat,
            'attention': A,
            'patch_features': H,
            'aggregated_features': M
        }

    def calculate_objective(self, h, Y):
        outputs = self.forward(h)
        Y_prob = outputs['Y_prob']
        A = outputs['attention']

        Y_prob = torch.clamp(Y_prob, min=1e-5, max=1. - 1e-5)

        if self.n_classes == 2:
            Y = Y.float()
            neg_log_likelihood = -1. * (Y * torch.log(Y_prob[:, 1]) + (1. - Y) * torch.log(Y_prob[:, 0]))
        else:
            Y = Y.long()
            neg_log_likelihood = F.cross_entropy(outputs['logits'], Y)

        return neg_log_likelihood, A

    def calculate_classification_error(self, h, Y):
        outputs = self.forward(h)
        Y_hat = outputs['Y_hat']
        error = 1. - Y_hat.eq(Y).cpu().float().mean().item()
        return error, Y_hat


class MultiHeadAttentionDeepMIL(nn.Module):
    def __init__(self, embed_dim=1024, hidden_dim=512, n_classes=2,
                 dropout=0.25, gated=False, attention_dim=128, num_heads=1):
        super(MultiHeadAttentionDeepMIL, self).__init__()

        self.L = hidden_dim
        self.D = attention_dim
        self.K = num_heads
        self.n_classes = n_classes
        self.gated = gated

        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if gated:
            self.attention = GatedAttention(self.L, self.D, self.K)
        else:
            self.attention = Attention(self.L, self.D, self.K)

        self.classifier = nn.Sequential(
            nn.Linear(self.L * self.K, n_classes)
        )

    def forward(self, h):
        H = self.feature_extractor(h)

        A = self.attention(H)

        M = torch.mm(A, H)

        logits = self.classifier(M)
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.argmax(Y_prob, dim=1)

        return {
            'logits': logits,
            'Y_prob': Y_prob,
            'Y_hat': Y_hat,
            'attention': A,
            'patch_features': H,
            'aggregated_features': M
        }
