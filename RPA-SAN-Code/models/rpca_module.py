import torch
import torch.nn as nn
import torch.nn.functional as F


class RPCAModule(nn.Module):
    def __init__(self, region_channels=256, patch_channels=256, out_channels=256):
        super(RPCAModule, self).__init__()

        self.query_conv = nn.Conv2d(patch_channels, out_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(region_channels, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(region_channels, out_channels, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, region_feat, patch_feat):
        B, C_p, H_p, W_p = patch_feat.size()

        if region_feat.size(2) != H_p or region_feat.size(3) != W_p:
            region_feat = F.interpolate(region_feat, size=(H_p, W_p), mode='bilinear', align_corners=True)

        query = self.query_conv(patch_feat).view(B, -1, H_p * W_p).permute(0, 2, 1)
        key = self.key_conv(region_feat).view(B, -1, H_p * W_p)
        value = self.value_conv(region_feat).view(B, -1, H_p * W_p)

        attention = self.softmax(torch.bmm(query, key))
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(B, C_p, H_p, W_p)

        out = self.gamma * out + patch_feat

        return out


if __name__ == '__main__':
    rpca = RPCAModule(region_channels=256, patch_channels=256, out_channels=256)

    region_feat = torch.randn(4, 256, 360, 360)
    patch_feat = torch.randn(4, 256, 180, 180)

    out = rpca(region_feat, patch_feat)

    print(f"Region feature shape: {region_feat.shape}")
    print(f"Patch feature shape: {patch_feat.shape}")
    print(f"Output shape: {out.shape}")
