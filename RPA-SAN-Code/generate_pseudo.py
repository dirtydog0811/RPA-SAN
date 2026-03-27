import os
import sys
import argparse
import torch
import pandas as pd
import json
import numpy as np
import cv2
from tqdm import tqdm
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'MIL-baseline'))

from models.dtfd_mil import DTFD_MIL
from models.clam import CLAM
from models.attention_deep_mil import AttentionDeepMIL
from models.pegtb_mil import PEGTBMIL
from models.transmil import TransMIL
from models.s4 import S4Model
from models.slidegcd_dtfd_mil import SlideGCD_DTFDMIL


def load_mil_model(model_type, checkpoint_path, n_classes, device):
    """
    加载MIL模型

    支持的模型类型:
    - clam: CLAM (SB/MB)
    - dtfd_mil: DTFD-MIL
    - attention_deep_mil / abmil: AttentionDeepMIL
    - pegtb_mil: PEGTB-MIL
    - transmil: TransMIL
    - s4: S4 Model
    - slidegcd_dtfd_mil: SlideGCD+DTFD-MIL
    """
    print(f"Loading MIL model: {model_type}")
    print(f"Checkpoint: {checkpoint_path}")

    if model_type == 'clam':
        model = CLAM(
            embed_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            dropout=0.25,
            model_type='sb'
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    elif model_type == 'dtfd_mil':
        model = DTFD_MIL(
            feat_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            num_group=4,
            numLayer_Res=0,
            dropout=0.25
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and 'dim_reduction' in checkpoint:
            model.dimReduction.load_state_dict(checkpoint['dim_reduction'])
            model.attention.load_state_dict(checkpoint['attention'])
            model.classifier.load_state_dict(checkpoint['classifier'])
            model.instance_classifier.load_state_dict(checkpoint['att_classifier'])
        elif 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    elif model_type in ['attention_deep_mil', 'abmil']:
        model = AttentionDeepMIL(
            embed_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            dropout=0.25,
            gated=True
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    elif model_type == 'pegtb_mil':
        model = PEGTBMIL(
            n_classes=n_classes,
            feat_dim=1024,
            pos_dim=128,
            later_dim=512,
            mask_ratio=0.25,
            return_attn=False
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    elif model_type == 'transmil':
        model = TransMIL(
            n_classes=n_classes,
            feat_dim=1024,
            hidden_dim=512,
            dropout=0.25
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    elif model_type == 's4':
        model = S4Model(
            feat_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            state_dim=64,
            dropout=0.25
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    elif model_type == 'slidegcd_dtfd_mil':
        model = SlideGCD_DTFDMIL(
            feat_dim=1024,
            num_classes=n_classes,
            k=4,
            buffer_size=32,
            batch_size=1,
            num_group=4,
            distill_type='AFS',
            numLayer_Res=0,
            droprate=0.25
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = model.to(device)
    model.eval()

    print(f"✓ Model loaded successfully")
    return model


def extract_pseudo_labels_unified(model, model_type, features, coordinates, wsi_label,
                                  top_k_ratio=0.3, bottom_k_ratio=0.3, device='cuda'):
    """
    统一的伪标签提取接口

    Args:
        model: MIL模型
        model_type: 模型类型
        features: patch特征 [N, feat_dim]
        coordinates: patch坐标 [N, 2] (可选，用于PEGTB-MIL)
        wsi_label: WSI标签 (0或1)
        top_k_ratio: Top-K比例
        bottom_k_ratio: Bottom-K比例
        device: 设备

    Returns:
        dict: {
            'patch_labels': [N] 伪标签 (0或1),
            'patch_scores': [N] 置信度/分数,
            'slide_pred': slide预测,
            'slide_prob': slide概率
        }
    """
    features = features.to(device)
    if coordinates is not None:
        coordinates = coordinates.to(device)

    model.eval()

    with torch.no_grad():
        if model_type == 'clam':
            outputs = model(features)
            attention = outputs['attention'].squeeze(0)
            logits = outputs['logits']

            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            N = len(attention)
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                patch_scores = 1.0 - attention
            else:
                k = max(1, int(N * top_k_ratio))
                top_k_indices = torch.topk(attention, k)[1]
                pseudo_labels[top_k_indices] = 1
                patch_scores = attention

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': patch_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        elif model_type in ['attention_deep_mil', 'abmil']:
            outputs = model(features)
            attention = outputs['attention'].squeeze(0)
            logits = outputs['logits']

            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            N = len(attention)
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                patch_scores = 1.0 - attention
            else:
                top_k = max(1, int(N * top_k_ratio))
                bottom_k = max(1, int(N * bottom_k_ratio))

                top_k_indices = torch.topk(attention, top_k)[1]
                bottom_k_indices = torch.topk(attention, bottom_k, largest=False)[1]

                pseudo_labels[top_k_indices] = 1
                pseudo_labels[bottom_k_indices] = 0
                patch_scores = attention

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': patch_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        elif model_type == 'dtfd_mil':
            outputs = model(features)
            instance_logits = outputs['instance_logits']
            logits = outputs['logits']

            instance_probs = torch.softmax(instance_logits, dim=1)
            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            N = instance_probs.shape[0]
            pos_scores = instance_probs[:, 1]

            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                patch_scores = instance_probs[:, 0]
            else:
                k = max(1, int(N * top_k_ratio))
                top_k_indices = torch.topk(pos_scores, k)[1]
                pseudo_labels[top_k_indices] = 1
                patch_scores = pos_scores

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': patch_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        elif model_type == 'pegtb_mil':
            if features.dim() == 2:
                features = features.unsqueeze(0)

            if coordinates is None:
                B, N, _ = features.shape
                coordinates = torch.zeros((B, N, 2), device=features.device)
            elif coordinates.dim() == 2:
                coordinates = coordinates.unsqueeze(0)

            outputs = model(features, coordinates)
            patch_responses = outputs['patch_responses']
            logits = outputs['logits']

            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            N = len(patch_responses)
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            patch_scores_norm = (patch_responses - patch_responses.min()) / (patch_responses.max() - patch_responses.min() + 1e-8)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                final_scores = 1.0 - patch_scores_norm
            else:
                k = max(1, int(N * top_k_ratio))
                top_k_indices = torch.topk(patch_responses, k)[1]
                pseudo_labels[top_k_indices] = 1
                final_scores = patch_scores_norm

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': final_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        elif model_type == 'transmil':
            outputs = model(features)
            patch_features = outputs['patch_features']
            logits = outputs['logits']

            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            patch_importance = torch.norm(patch_features, dim=1)

            N = len(patch_importance)
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            patch_scores_norm = (patch_importance - patch_importance.min()) / (patch_importance.max() - patch_importance.min() + 1e-8)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                final_scores = 1.0 - patch_scores_norm
            else:
                k = max(1, int(N * top_k_ratio))
                top_k_indices = torch.topk(patch_importance, k)[1]
                pseudo_labels[top_k_indices] = 1
                final_scores = patch_scores_norm

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': final_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        elif model_type == 's4':
            outputs = model(features)
            patch_importance = outputs['patch_importance']
            logits = outputs['logits']

            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            N = len(patch_importance)
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            patch_scores_norm = (patch_importance - patch_importance.min()) / (patch_importance.max() - patch_importance.min() + 1e-8)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                final_scores = 1.0 - patch_scores_norm
            else:
                k = max(1, int(N * top_k_ratio))
                top_k_indices = torch.topk(patch_importance, k)[1]
                pseudo_labels[top_k_indices] = 1
                final_scores = patch_scores_norm

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': final_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        elif model_type == 'slidegcd_dtfd_mil':
            outputs = model(features)
            logits_mlp = outputs['logits_mlp']
            logits_graph = outputs.get('logits_graph', logits_mlp)

            logits = (logits_mlp + logits_graph) / 2

            slide_prob = torch.softmax(logits, dim=1)[0]
            slide_pred = torch.argmax(logits, dim=1).item()

            sub_preds = outputs.get('sub_preds', None)
            if sub_preds is not None:
                sub_probs = torch.softmax(sub_preds, dim=1)
                pos_scores = sub_probs[:, 1]
            else:
                N = features.shape[0]
                pos_scores = torch.ones(N, device=device) * 0.5

            N = len(pos_scores)
            pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)

            if wsi_label == 0:
                pseudo_labels = torch.zeros(N, dtype=torch.long, device=device)
                patch_scores = 1.0 - pos_scores
            else:
                k = max(1, int(N * top_k_ratio))
                top_k_indices = torch.topk(pos_scores, k)[1]
                pseudo_labels[top_k_indices] = 1
                patch_scores = pos_scores

            return {
                'patch_labels': pseudo_labels.cpu().numpy(),
                'patch_scores': patch_scores.cpu().numpy(),
                'slide_pred': slide_pred,
                'slide_prob': slide_prob.cpu().numpy()
            }

        else:
            raise ValueError(f"未知的模型类型: {model_type}")


def create_connected_mask(patch_labels, patch_coords, mask_size=(180, 180), connectivity_threshold=2):
    """
    创建连通化的pseudo-ROI mask

    Args:
        patch_labels: patch标签数组 [N], 1=正, 0=负, -1=未标注
        patch_coords: patch坐标 [N, 2] (x, y)
        mask_size: 单个patch的mask大小
        connectivity_threshold: 连通性阈值,相邻patch数量

    Returns:
        masks: dict {patch_id: mask}
    """
    masks = {}

    positive_indices = np.where(patch_labels == 1)[0]

    if len(positive_indices) == 0:
        for i in range(len(patch_labels)):
            if patch_labels[i] == 0:
                masks[i] = np.zeros(mask_size, dtype=np.uint8)
            else:
                masks[i] = np.ones(mask_size, dtype=np.uint8) * 255
        return masks

    positive_coords = patch_coords[positive_indices]

    grid_size = int(np.sqrt(len(patch_labels))) + 1
    grid = np.zeros((grid_size, grid_size), dtype=np.int32)

    for idx in positive_indices:
        x, y = patch_coords[idx]
        grid_x = int(x / mask_size[0])
        grid_y = int(y / mask_size[1])
        if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
            grid[grid_y, grid_x] = 1

    structure = np.ones((3, 3))
    labeled_grid, num_features = ndimage.label(grid, structure=structure)

    for i in range(len(patch_labels)):
        if patch_labels[i] == 1:
            x, y = patch_coords[i]
            grid_x = int(x / mask_size[0])
            grid_y = int(y / mask_size[1])

            if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                component_id = labeled_grid[grid_y, grid_x]
                component_size = np.sum(labeled_grid == component_id)

                if component_size >= connectivity_threshold:
                    masks[i] = np.ones(mask_size, dtype=np.uint8) * 255
                else:
                    center_mask = np.zeros(mask_size, dtype=np.uint8)
                    center = (mask_size[0] // 2, mask_size[1] // 2)
                    radius = min(mask_size) // 3
                    cv2.circle(center_mask, center, radius, 255, -1)
                    masks[i] = center_mask
            else:
                masks[i] = np.ones(mask_size, dtype=np.uint8) * 255
        elif patch_labels[i] == 0:
            masks[i] = np.zeros(mask_size, dtype=np.uint8)
        else:
            masks[i] = np.ones(mask_size, dtype=np.uint8) * 128

    return masks


def extract_pseudo_labels_for_wsi(model, model_type, wsi_path, wsi_id, wsi_label, device, args):
    """为单个WSI提取伪标签"""

    feature_file = os.path.join(wsi_path, 'features.pt')
    if not os.path.exists(feature_file):
        print(f"Warning: features.pt not found for {wsi_id}")
        return None

    metadata_file = os.path.join(wsi_path, 'metadata.json')
    if not os.path.exists(metadata_file):
        print(f"Warning: metadata.json not found for {wsi_id}")
        return None

    features = torch.load(feature_file)
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)

    patch_coords = np.array(metadata['coordinates'])

    coordinates_file = os.path.join(wsi_path, 'coordinates.pt')
    if os.path.exists(coordinates_file):
        coordinates = torch.load(coordinates_file)
    else:
        coordinates = torch.from_numpy(patch_coords).float()

    result = extract_pseudo_labels_unified(
        model=model,
        model_type=model_type,
        features=features,
        coordinates=coordinates,
        wsi_label=wsi_label,
        top_k_ratio=args.top_k_ratio,
        bottom_k_ratio=args.bottom_k_ratio,
        device=device
    )

    patch_labels = result['patch_labels']
    patch_scores = result['patch_scores']

    if args.create_masks:
        masks = create_connected_mask(
            patch_labels,
            patch_coords,
            mask_size=(args.patch_size, args.patch_size),
            connectivity_threshold=args.connectivity_threshold
        )

        mask_dir = os.path.join(wsi_path, 'pseudo_masks')
        os.makedirs(mask_dir, exist_ok=True)

        for patch_id, mask in masks.items():
            mask_file = os.path.join(mask_dir, f'patch_{patch_id}.png')
            cv2.imwrite(mask_file, mask)

    pseudo_label_file = os.path.join(wsi_path, 'pseudo_labels.json')
    with open(pseudo_label_file, 'w') as f:
        json.dump({
            'patch_labels': patch_labels.tolist(),
            'patch_scores': patch_scores.tolist(),
            'slide_pred': result['slide_pred'],
            'slide_prob': result['slide_prob'].tolist(),
            'wsi_label': wsi_label,
            'model_type': model_type,
            'top_k_ratio': args.top_k_ratio
        }, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser(description='Generate pseudo labels using MIL models')
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['clam', 'dtfd_mil', 'attention_deep_mil', 'abmil',
                               'pegtb_mil', 'transmil', 's4', 'slidegcd_dtfd_mil'],
                       help='MIL model type')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing WSI features')
    parser.add_argument('--label_file', type=str, required=True,
                       help='CSV file with WSI labels (columns: wsi_id, label)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for pseudo labels')
    parser.add_argument('--n_classes', type=int, default=2,
                       help='Number of classes')
    parser.add_argument('--top_k_ratio', type=float, default=0.3,
                       help='Top-K ratio for positive patches')
    parser.add_argument('--bottom_k_ratio', type=float, default=0.3,
                       help='Bottom-K ratio for negative patches (for ABMIL)')
    parser.add_argument('--create_masks', action='store_true',
                       help='Create pseudo-ROI masks')
    parser.add_argument('--patch_size', type=int, default=180,
                       help='Patch size for mask creation')
    parser.add_argument('--connectivity_threshold', type=int, default=2,
                       help='Connectivity threshold for mask creation')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.data_dir

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = load_mil_model(args.model_type, args.checkpoint, args.n_classes, device)

    label_df = pd.read_csv(args.label_file)
    print(f"Loaded {len(label_df)} WSI labels")

    results = []

    for idx, row in tqdm(label_df.iterrows(), total=len(label_df), desc='Processing WSIs'):
        wsi_id = row['wsi_id']
        wsi_label = int(row['label'])

        wsi_path = os.path.join(args.data_dir, wsi_id)
        if not os.path.exists(wsi_path):
            print(f"Warning: WSI directory not found: {wsi_path}")
            continue

        result = extract_pseudo_labels_for_wsi(
            model=model,
            model_type=args.model_type,
            wsi_path=wsi_path,
            wsi_id=wsi_id,
            wsi_label=wsi_label,
            device=device,
            args=args
        )

        if result is not None:
            results.append({
                'wsi_id': wsi_id,
                'wsi_label': wsi_label,
                'slide_pred': result['slide_pred'],
                'slide_prob_0': result['slide_prob'][0],
                'slide_prob_1': result['slide_prob'][1],
                'num_positive_patches': int(np.sum(result['patch_labels'] == 1)),
                'num_negative_patches': int(np.sum(result['patch_labels'] == 0))
            })

    results_df = pd.DataFrame(results)
    results_file = os.path.join(args.output_dir, f'pseudo_label_results_{args.model_type}.csv')
    results_df.to_csv(results_file, index=False)
    print(f"\nResults saved to: {results_file}")

    accuracy = (results_df['wsi_label'] == results_df['slide_pred']).mean()
    print(f"\nSlide-level accuracy: {accuracy:.4f}")
    print(f"Average positive patches: {results_df['num_positive_patches'].mean():.2f}")
    print(f"Average negative patches: {results_df['num_negative_patches'].mean():.2f}")


if __name__ == '__main__':
    main()
