import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json
import random

from models import RPASAN, CombinedLoss
from preprocessing import RPASANDataset, create_dataloaders
from evaluator import Evaluator


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, train_loader, criterion, optimizer, device, mode='supervised'):
    model.train()

    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_true_labels = []

    for batch in tqdm(train_loader, desc="Training"):
        region_img = batch['region_img'].to(device)
        patch_img = batch['patch_img'].to(device)
        roi_mask = batch['roi_mask'].to(device)
        labels = batch['label'].to(device)
        true_labels = batch['true_label'].to(device)

        optimizer.zero_grad()

        logits, attention_map = model(region_img, patch_img)

        loss, loss_dict = criterion(logits, attention_map, labels, roi_mask)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_true_labels.extend(true_labels.cpu().numpy())

    avg_loss = total_loss / len(train_loader)

    if mode == 'supervised':
        acc = np.mean(np.array(all_preds) == np.array(all_labels))
    else:
        acc = np.mean(np.array(all_preds) == np.array(all_true_labels))

    return avg_loss, acc


def evaluate_model(model, test_loader, criterion, device, evaluator, mode='supervised'):
    model.eval()

    total_loss = 0.0
    all_preds = []
    all_probs = []
    all_labels = []
    all_true_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            region_img = batch['region_img'].to(device)
            patch_img = batch['patch_img'].to(device)
            roi_mask = batch['roi_mask'].to(device)
            labels = batch['label'].to(device)
            true_labels = batch['true_label'].to(device)

            logits, attention_map = model(region_img, patch_img)

            loss, loss_dict = criterion(logits, attention_map, labels, roi_mask)

            total_loss += loss.item()

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_true_labels.extend(true_labels.cpu().numpy())

    avg_loss = total_loss / len(test_loader)

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_true_labels = np.array(all_true_labels)

    if mode == 'supervised':
        metrics = evaluator.evaluate(all_preds, all_labels, all_probs)
    else:
        metrics = evaluator.evaluate(all_preds, all_true_labels, all_probs)

    metrics['loss'] = avg_loss

    return metrics


def train_single_seed(args, seed):
    print(f"\n{'='*80}")
    print(f"Training with seed: {seed}")
    print(f"{'='*80}")

    set_seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        mode=args.mode,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        split_file_train=args.train_split,
        split_file_test=args.test_split
    )

    model = RPASAN(
        num_classes=args.num_classes,
        pretrained=True,
        use_roi_attention=args.use_roi_attention
    ).to(device)

    criterion = CombinedLoss(
        cls_weight=args.cls_weight,
        dice_weight=args.dice_weight,
        bce_weight=args.bce_weight
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)

    evaluator = Evaluator(mode=args.mode, num_classes=args.num_classes)

    best_auc = 0.0
    best_epoch = 0

    save_dir = os.path.join(args.save_dir, f'seed_{seed}')
    os.makedirs(save_dir, exist_ok=True)

    history = {
        'train_loss': [],
        'train_acc': [],
        'test_metrics': []
    }

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 80)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, args.mode
        )

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")

        test_metrics = evaluate_model(
            model, test_loader, criterion, device, evaluator, args.mode
        )

        print(f"Test Loss: {test_metrics['loss']:.4f}")
        print(f"Test Metrics: {json.dumps({k: v for k, v in test_metrics.items() if k != 'confusion_matrix'}, indent=2)}")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_metrics'].append(test_metrics)

        if test_metrics['auc'] > best_auc:
            best_auc = test_metrics['auc']
            best_epoch = epoch

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_auc': best_auc,
                'metrics': test_metrics
            }, os.path.join(save_dir, 'best_model.pth'))

            print(f"✓ Best model saved (AUC: {best_auc:.4f})")

        scheduler.step()

    print(f"\n{'='*80}")
    print(f"Training completed for seed {seed}")
    print(f"Best AUC: {best_auc:.4f} at epoch {best_epoch}")
    print(f"{'='*80}")

    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    return best_auc, history


def main():
    parser = argparse.ArgumentParser(description='RPA-SAN Training Script')

    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to processed data directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--mode', type=str, default='supervised',
                        choices=['supervised', 'weakly_supervised'],
                        help='Training mode')

    parser.add_argument('--train_split', type=str, default=None,
                        help='Path to train split JSON file')
    parser.add_argument('--test_split', type=str, default=None,
                        help='Path to test split JSON file')

    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classes')
    parser.add_argument('--use_roi_attention', action='store_true',
                        help='Use ROI attention module')

    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--step_size', type=int, default=10,
                        help='Learning rate scheduler step size')
    parser.add_argument('--gamma', type=float, default=0.5,
                        help='Learning rate scheduler gamma')

    parser.add_argument('--cls_weight', type=float, default=1.0,
                        help='Classification loss weight')
    parser.add_argument('--dice_weight', type=float, default=0.5,
                        help='Dice loss weight')
    parser.add_argument('--bce_weight', type=float, default=0.5,
                        help='BCE loss weight')

    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--multi_seed', action='store_true',
                        help='Train with multiple seeds')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 456, 789, 2024],
                        help='List of seeds for multi-seed training')

    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    with open(os.path.join(args.save_dir, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    if args.multi_seed:
        print(f"Multi-seed training with seeds: {args.seeds}")
        all_aucs = []

        for seed in args.seeds:
            best_auc, history = train_single_seed(args, seed)
            all_aucs.append(best_auc)

        mean_auc = np.mean(all_aucs)
        std_auc = np.std(all_aucs)

        print(f"\n{'='*80}")
        print(f"Multi-seed Training Results")
        print(f"{'='*80}")
        print(f"Seeds: {args.seeds}")
        print(f"AUCs: {[f'{auc:.4f}' for auc in all_aucs]}")
        print(f"Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
        print(f"{'='*80}")

        with open(os.path.join(args.save_dir, 'multi_seed_results.json'), 'w') as f:
            json.dump({
                'seeds': args.seeds,
                'aucs': all_aucs,
                'mean_auc': mean_auc,
                'std_auc': std_auc
            }, f, indent=2)
    else:
        train_single_seed(args, args.seed)


if __name__ == '__main__':
    main()
