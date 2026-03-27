import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
import json
import cv2

from models import RPASAN
from preprocessing import RPASANDataset, create_dataloaders


def load_model(checkpoint_path, num_classes=2, use_roi_attention=True, device='cuda'):
    model = RPASAN(
        num_classes=num_classes,
        pretrained=False,
        use_roi_attention=use_roi_attention
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model loaded from: {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Best AUC: {checkpoint.get('best_auc', 'N/A'):.4f}")

    return model


def predict(model, data_loader, device, save_attention_maps=False, output_dir=None):
    model.eval()

    all_results = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Predicting"):
            region_img = batch['region_img'].to(device)
            patch_img = batch['patch_img'].to(device)
            patch_ids = batch['patch_id']
            region_ids = batch['region_id']
            true_labels = batch['true_label'].cpu().numpy()

            logits, attention_map = model(region_img, patch_img)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            probs_np = probs.cpu().numpy()
            preds_np = preds.cpu().numpy()
            attention_np = attention_map.cpu().numpy()

            for i in range(len(patch_ids)):
                result = {
                    'patch_id': patch_ids[i],
                    'region_id': region_ids[i],
                    'predicted_label': int(preds_np[i]),
                    'true_label': int(true_labels[i]),
                    'probabilities': probs_np[i].tolist(),
                    'confidence': float(np.max(probs_np[i]))
                }

                all_results.append(result)

                if save_attention_maps and output_dir:
                    attention_dir = os.path.join(output_dir, 'attention_maps')
                    os.makedirs(attention_dir, exist_ok=True)

                    attention_img = attention_np[i, 0]
                    attention_img = (attention_img * 255).astype(np.uint8)
                    attention_img = cv2.applyColorMap(attention_img, cv2.COLORMAP_JET)

                    save_path = os.path.join(attention_dir, f"{patch_ids[i]}_attention.png")
                    cv2.imwrite(save_path, attention_img)

    return all_results


def calculate_metrics(results):
    y_true = np.array([r['true_label'] for r in results])
    y_pred = np.array([r['predicted_label'] for r in results])

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    metrics = {
        'accuracy': float(acc),
        'classification_report': report,
        'confusion_matrix': cm.tolist()
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description='RPA-SAN Inference Script')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='./predictions',
                        help='Directory to save predictions')

    parser.add_argument('--test_split', type=str, default=None,
                        help='Path to test split JSON file')
    parser.add_argument('--mode', type=str, default='supervised',
                        choices=['supervised', 'weakly_supervised'],
                        help='Data loading mode')

    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classes')
    parser.add_argument('--use_roi_attention', action='store_true',
                        help='Use ROI attention module')

    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    parser.add_argument('--save_attention_maps', action='store_true',
                        help='Save attention maps')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    model = load_model(
        args.checkpoint,
        num_classes=args.num_classes,
        use_roi_attention=args.use_roi_attention,
        device=device
    )

    _, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        mode=args.mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split_file_train=None,
        split_file_test=args.test_split
    )

    print("\nRunning inference...")
    results = predict(
        model,
        test_loader,
        device,
        save_attention_maps=args.save_attention_maps,
        output_dir=args.output_dir
    )

    print(f"\nTotal predictions: {len(results)}")

    results_path = os.path.join(args.output_dir, 'predictions.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Predictions saved to: {results_path}")

    metrics = calculate_metrics(results)

    print("\nEvaluation Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")

    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    print("\nInference completed!")


if __name__ == '__main__':
    main()
