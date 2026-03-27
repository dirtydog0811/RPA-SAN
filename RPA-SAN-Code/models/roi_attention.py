import torch
import torch.nn as nn
import torch.nn.functional as F


class ROISoftAttention(nn.Module):

    def __init__(
        self,
        in_channels: int = 512,
        hidden_channels: int = 256,
        output_size: tuple = (90, 90)
    ):
        super(ROISoftAttention, self).__init__()

        self.output_size = output_size

        self.attention_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True)
        )

        self.attention_conv2 = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels // 2),
            nn.ReLU(inplace=True)
        )

        self.attention_conv3 = nn.Sequential(
            nn.Conv2d(hidden_channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, features):
        x = self.attention_conv1(features)
        x = self.attention_conv2(x)
        attention_map = self.attention_conv3(x)

        if attention_map.shape[2:] != self.output_size:
            attention_map = F.interpolate(
                attention_map,
                size=self.output_size,
                mode='bilinear',
                align_corners=True
            )

        weighted_features = features * attention_map

        return attention_map, weighted_features


class DiceLoss(nn.Module):

    def __init__(self, smooth: float = 1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        loss = 1.0 - dice.mean()

        return loss


class CombinedLoss(nn.Module):

    def __init__(
        self,
        num_classes: int = 7,
        classification_weight: float = 1.0,
        dice_weight: float = 0.5,
        bce_weight: float = 0.3
    ):
        super(CombinedLoss, self).__init__()

        self.classification_weight = classification_weight
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCELoss()

    def forward(self, logits, attention_map, labels, roi_mask):
        cls_loss = self.ce_loss(logits, labels)

        if roi_mask.shape != attention_map.shape:
            roi_mask = F.interpolate(
                roi_mask.float(),
                size=attention_map.shape[2:],
                mode='bilinear',
                align_corners=True
            )

        dice_loss = self.dice_loss(attention_map, roi_mask)
        bce_loss = self.bce_loss(attention_map, roi_mask)

        total_loss = (
            self.classification_weight * cls_loss +
            self.dice_weight * dice_loss +
            self.bce_weight * bce_loss
        )

        loss_dict = {
            'total': total_loss.item(),
            'classification': cls_loss.item(),
            'dice': dice_loss.item(),
            'bce': bce_loss.item()
        }

        return total_loss, loss_dict


if __name__ == '__main__':
    print("Testing ROI soft attention module...")
    roi_attention = ROISoftAttention(in_channels=512, hidden_channels=256, output_size=(90, 90))

    features = torch.randn(4, 512, 45, 45)
    attention_map, weighted_features = roi_attention(features)

    print(f"Input features: {features.shape}")
    print(f"Attention map: {attention_map.shape}")
    print(f"Weighted features: {weighted_features.shape}")

    print("\nTesting combined loss...")
    criterion = CombinedLoss(num_classes=7)

    logits = torch.randn(4, 7)
    attention_map = torch.rand(4, 1, 90, 90)
    labels = torch.randint(0, 7, (4,))
    roi_mask = torch.rand(4, 1, 90, 90)

    loss, loss_dict = criterion(logits, attention_map, labels, roi_mask)

    print(f"Total loss: {loss.item():.4f}")
    print(f"Loss breakdown: {loss_dict}")
