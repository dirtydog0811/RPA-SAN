import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import opt_einsum as oe

_c2r = torch.view_as_real
_r2c = torch.view_as_complex


class DropoutNd(nn.Module):
    def __init__(self, p: float = 0.5, tie=True, transposed=True):
        super().__init__()
        if p < 0 or p >= 1:
            raise ValueError("dropout probability has to be in [0, 1), but got {}".format(p))
        self.p = p
        self.tie = tie
        self.transposed = transposed
        self.binomial = torch.distributions.binomial.Binomial(probs=1 - self.p)

    def forward(self, X):
        if self.training:
            if not self.transposed:
                X = rearrange(X, 'b d ... -> b ... d')
            mask_shape = X.shape[:2] + (1,) * (X.ndim - 2) if self.tie else X.shape
            mask = torch.rand(*mask_shape, device=X.device) < 1. - self.p
            X = X * mask * (1.0 / (1 - self.p))
            if not self.transposed:
                X = rearrange(X, 'b ... d -> b d ...')
            return X
        return X


class S4DKernel(nn.Module):
    def __init__(self, d_model, N=64, dt_min=0.001, dt_max=0.1, lr=None):
        super().__init__()
        H = d_model
        log_dt = torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)

        C = torch.randn(H, N // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(_c2r(C))
        self.register("log_dt", log_dt, lr)

        log_A_real = torch.log(0.5 * torch.ones(H, N // 2))
        A_imag = math.pi * repeat(torch.arange(N // 2), 'n -> h n', h=H)
        self.register("log_A_real", log_A_real, lr)
        self.register("A_imag", A_imag, lr)

    def forward(self, L):
        dt = torch.exp(self.log_dt)
        C = _r2c(self.C)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag

        dtA = A * dt.unsqueeze(-1)
        K = dtA.unsqueeze(-1) * torch.arange(L, device=A.device)
        C = C * (torch.exp(dtA) - 1.) / A
        K = 2 * torch.einsum('hn, hnl -> hl', C, torch.exp(K)).real

        return K

    def register(self, name, tensor, lr=None):
        if lr == 0.0:
            self.register_buffer(name, tensor)
        else:
            self.register_parameter(name, nn.Parameter(tensor))

            optim = {"weight_decay": 0.0}
            if lr is not None:
                optim["lr"] = lr
            setattr(getattr(self, name), "_optim", optim)


class S4D(nn.Module):

    def __init__(self, d_model, d_state=64, dropout=0.0, transposed=True, **kernel_args):
        super().__init__()

        self.h = d_model
        self.n = d_state
        self.d_output = self.h
        self.transposed = transposed

        self.D = nn.Parameter(torch.randn(self.h))

        self.kernel = S4DKernel(self.h, N=self.n, **kernel_args)

        self.activation = nn.GELU()
        dropout_fn = DropoutNd
        self.dropout = dropout_fn(dropout) if dropout > 0.0 else nn.Identity()

        self.output_linear = nn.Sequential(
            nn.Conv1d(self.h, 2 * self.h, kernel_size=1),
            nn.GLU(dim=-2),
        )

    def forward(self, u, **kwargs):
        if not self.transposed:
            u = u.transpose(-1, -2)
        L = u.size(-1)

        k = self.kernel(L=L)

        k_f = torch.fft.rfft(k, n=2 * L)
        u_f = torch.fft.rfft(u.to(torch.float32), n=2 * L)
        y = torch.fft.irfft(u_f * k_f, n=2 * L)[..., :L]

        y = y + u * self.D.unsqueeze(-1)

        y = self.dropout(self.activation(y))
        y = self.output_linear(y)
        if not self.transposed:
            y = y.transpose(-1, -2)
        return y


class S4Model(nn.Module):
    def __init__(self, feat_dim=1024, hidden_dim=512, n_classes=2, state_dim=64, dropout=0.25):
        super(S4Model, self).__init__()
        self.model_dim = hidden_dim
        self.state_dim = state_dim
        self.n_classes = n_classes

        self.fc1 = nn.Sequential(
            nn.Linear(feat_dim, self.model_dim),
            nn.ReLU()
        )
        self.s4_block = nn.Sequential(
            nn.LayerNorm(self.model_dim),
            S4D(d_model=self.model_dim, d_state=self.state_dim, transposed=False)
        )
        self.fc2 = nn.Linear(self.model_dim, self.n_classes)
        self.importance_proj = nn.Linear(self.model_dim, 1)

    def forward(self, h):
        if h.dim() == 2:
            h = h.unsqueeze(0)

        x = self.fc1(h)
        x = self.s4_block(x)

        patch_features = x.squeeze(0)
        patch_importance = self.importance_proj(patch_features).squeeze(-1)

        slide_feature = torch.max(x, dim=1).values

        logits = self.fc2(slide_feature)
        Y_hat = torch.argmax(logits, dim=1)
        Y_prob = torch.softmax(logits, dim=1)

        results_dict = {
            'logits': logits,
            'Y_hat': Y_hat,
            'Y_prob': Y_prob,
            'patch_features': patch_features,
            'patch_importance': patch_importance
        }
        return results_dict
