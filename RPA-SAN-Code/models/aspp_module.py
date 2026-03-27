import torch
import torch.nn as nn
import torch.nn.functional as F


class ASPPModule(nn.Module):
    def __init__(self, in_channels=512, out_channels=256, dilations=[1, 6, 12, 18]):
        super(ASPPModule, self).__init__()

        self.aspp_blocks = nn.ModuleList()
        for dilation in dilations:
            self.aspp_blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3,
                             padding=dilation, dilation=dilation, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )

        self.global_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        total_channels = out_channels * (len(dilations) + 2)

        self.conv1x1 = nn.Sequential(
            nn.Conv2d(total_channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, H, W = x.size()

        aspp_outs = []
        for aspp_block in self.aspp_blocks:
            aspp_outs.append(aspp_block(x))

        global_feat = self.global_avg_pool(x)
        global_feat = F.interpolate(global_feat, size=(H, W), mode='bilinear', align_corners=True)
        aspp_outs.append(global_feat)

        image_feat = nn.Conv2d(C, aspp_outs[0].size(1), kernel_size=1, bias=False).to(x.device)(x)
        aspp_outs.append(image_feat)

        concat_feat = torch.cat(aspp_outs, dim=1)

        out = self.conv1x1(concat_feat)

        return out


if __name__ == '__main__':
    aspp = ASPPModule(in_channels=512, out_channels=256)

    x = torch.randn(4, 512, 180, 180)
    out = aspp(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Output range: [{out.min():.4f}, {out.max():.4f}]")
