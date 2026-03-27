import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from .eca_module import ECALayer
from .rpca_module import RPCAModule
from .aspp_module import ASPPModule
from .roi_attention import ROISoftAttention


class RPASAN(nn.Module):
    def __init__(self, num_classes=7, pretrained=True, use_roi_attention=True):
        super(RPASAN, self).__init__()

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)

        self.region_conv1 = resnet.conv1
        self.region_bn1 = resnet.bn1
        self.region_relu = resnet.relu
        self.region_maxpool = resnet.maxpool

        self.patch_conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.patch_bn1 = nn.BatchNorm2d(64)
        self.patch_relu = nn.ReLU(inplace=True)
        self.patch_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.region_layer1 = resnet.layer1
        self.region_layer2 = resnet.layer2
        self.region_layer3 = resnet.layer3

        self.patch_layer1 = self._copy_layer(resnet.layer1)
        self.patch_layer2 = self._copy_layer(resnet.layer2)
        self.patch_layer3 = self._copy_layer(resnet.layer3)
        self.patch_layer4 = resnet.layer4

        self.eca_region_layer1 = ECALayer(channels=256)
        self.eca_region_layer2 = ECALayer(channels=512)
        self.eca_region_layer3 = ECALayer(channels=1024)

        self.eca_patch_layer1 = ECALayer(channels=256)
        self.eca_patch_layer2 = ECALayer(channels=512)
        self.eca_patch_layer3 = ECALayer(channels=1024)

        self.upsample_region_layer2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.upsample_region_layer3 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

        self.upsample_patch_layer2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.upsample_patch_layer3 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

        self.conv_reduce_region_layer2 = nn.Conv2d(512, 128, kernel_size=1)
        self.conv_reduce_region_layer3 = nn.Conv2d(1024, 256, kernel_size=1)

        self.conv_reduce_patch_layer2 = nn.Conv2d(512, 128, kernel_size=1)
        self.conv_reduce_patch_layer3 = nn.Conv2d(1024, 256, kernel_size=1)

        self.upsample_patch_layer4 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.conv_reduce_patch_layer4 = nn.Conv2d(2048, 512, kernel_size=1)

        self.aspp = ASPPModule(in_channels=512, out_channels=256)

        self.rpca = RPCAModule(region_channels=256, patch_channels=256, out_channels=256)

        self.conv_fusion = nn.Conv2d(512, 512, kernel_size=1)
        self.upsample_fusion = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.use_roi_attention = use_roi_attention
        if self.use_roi_attention:
            self.roi_attention = ROISoftAttention(
                in_channels=512,
                hidden_channels=256,
                output_size=(90, 90)
            )

        self.conv_final = nn.Conv2d(512, 1, kernel_size=1, stride=2)

        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_head = nn.Conv2d(512, 128, kernel_size=1)
        self.relu_head = nn.ReLU(inplace=True)
        self.fc = nn.Linear(128, num_classes)

    def _copy_layer(self, layer):
        import copy
        return copy.deepcopy(layer)

    def forward(self, region_img, patch_img):
        region_x = self.region_conv1(region_img)
        region_x = self.region_bn1(region_x)
        region_x = self.region_relu(region_x)
        region_x = self.region_maxpool(region_x)

        patch_x = self.patch_conv1(patch_img)
        patch_x = self.patch_bn1(patch_x)
        patch_x = self.patch_relu(patch_x)
        patch_x = self.patch_maxpool(patch_x)

        region_layer1 = self.region_layer1(region_x)
        region_layer1 = self.eca_region_layer1(region_layer1)

        patch_layer1 = self.patch_layer1(patch_x)
        patch_layer1 = self.eca_patch_layer1(patch_layer1)

        region_layer2 = self.region_layer2(region_layer1)
        region_layer2 = self.eca_region_layer2(region_layer2)
        region_layer2_up = self.upsample_region_layer2(self.conv_reduce_region_layer2(region_layer2))

        patch_layer2 = self.patch_layer2(patch_layer1)
        patch_layer2 = self.eca_patch_layer2(patch_layer2)
        patch_layer2_up = self.upsample_patch_layer2(self.conv_reduce_patch_layer2(patch_layer2))

        region_layer3 = self.region_layer3(region_layer2)
        region_layer3 = self.eca_region_layer3(region_layer3)
        region_layer3_up = self.upsample_region_layer3(self.conv_reduce_region_layer3(region_layer3))

        patch_layer3 = self.patch_layer3(patch_layer2)
        patch_layer3 = self.eca_patch_layer3(patch_layer3)
        patch_layer3_up = self.upsample_patch_layer3(self.conv_reduce_patch_layer3(patch_layer3))

        patch_fusion = torch.cat([patch_layer2_up, patch_layer3_up], dim=1)
        patch_fusion_up = F.interpolate(patch_fusion, scale_factor=2, mode='bilinear', align_corners=True)

        patch_layer4 = self.patch_layer4(patch_layer3)
        patch_layer4_up = self.upsample_patch_layer4(self.conv_reduce_patch_layer4(patch_layer4))

        aspp_out = self.aspp(patch_layer4_up)

        rpca_out = self.rpca(region_layer3_up, patch_layer3_up)

        rpca_sigmoid = torch.sigmoid(rpca_out)

        region_patch_fusion = torch.cat([region_layer3_up, rpca_out], dim=1)

        fusion_out = self.conv_fusion(region_patch_fusion)

        if self.use_roi_attention:
            roi_attention_map, fusion_out = self.roi_attention(fusion_out)
        else:
            roi_attention_map = None

        fusion_up = self.upsample_fusion(fusion_out)

        final_map = self.conv_final(fusion_up)

        pooled_feat = self.adaptive_pool(fusion_out)
        head_feat = self.conv_head(pooled_feat)
        head_feat = self.relu_head(head_feat)
        head_feat = head_feat.view(head_feat.size(0), -1)

        logits = self.fc(head_feat)

        attention_output = roi_attention_map if self.use_roi_attention else final_map

        return logits, attention_output


if __name__ == '__main__':
    model = RPASAN(num_classes=7, pretrained=False)

    region_img = torch.randn(4, 3, 720, 720)
    patch_img = torch.randn(4, 3, 360, 360)

    logits, attention_map = model(region_img, patch_img)

    print(f"Region image shape: {region_img.shape}")
    print(f"Patch image shape: {patch_img.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Attention map shape: {attention_map.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
