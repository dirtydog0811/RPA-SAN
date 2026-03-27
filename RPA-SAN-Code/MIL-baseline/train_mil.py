import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from tqdm import tqdm
import json
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
import random

sys.path.insert(0, os.path.dirname(__file__))

from models.clam import CLAM
from models.dtfd_mil import DTFD_MIL
from models.attention_deep_mil import AttentionDeepMIL
from models.pegtb_mil import PEGTBMIL
from models.transmil import TransMIL
from models.s4 import S4Model
from models.slidegcd_dtfd_mil import SlideGCD_DTFDMIL


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MILDataset(Dataset):
    def __init__(self, data_dir, label_file, split='train', use_precomputed_features=True):
        self.data_dir = data_dir
        self.split = split
        self.use_precomputed_features = use_precomputed_features
        
        df = pd.read_csv(label_file)
        self.samples = []
        
        for _, row in df.iterrows():
            wsi_id = row['wsi_id']
            label = int(row['label'])
            
            wsi_path = os.path.join(data_dir, wsi_id)
            if not os.path.exists(wsi_path):
                continue
            
            metadata_path = os.path.join(wsi_path, 'metadata.json')
            if not os.path.exists(metadata_path):
                continue
            
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            patch_ids = []
            coordinates = []
            
            if isinstance(metadata, list):
                for region_meta in metadata:
                    for patch_info in region_meta.get('patches', []):
                        patch_ids.append(patch_info['patch_id'])
                        if 'position' in patch_info:
                            coordinates.append(patch_info['position'])
                        elif 'coordinate' in patch_info:
                            coordinates.append(patch_info['coordinate'])
            
            if len(patch_ids) > 0:
                self.samples.append({
                    'wsi_id': wsi_id,
                    'label': label,
                    'patch_ids': patch_ids,
                    'coordinates': coordinates if len(coordinates) == len(patch_ids) else None
                })
        
        print(f"Loaded {len(self.samples)} WSIs for {split}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        wsi_id = sample['wsi_id']
        label = sample['label']
        patch_ids = sample['patch_ids']
        coordinates = sample['coordinates']
        
        wsi_path = os.path.join(self.data_dir, wsi_id)
        
        if self.use_precomputed_features:
            features_file = os.path.join(wsi_path, 'patch_features.npy')
            if os.path.exists(features_file):
                features_array = np.load(features_file)
                features = torch.from_numpy(features_array).float()
                
                coords = torch.tensor(coordinates).float() if coordinates is not None else None
                
                return {
                    'features': features,
                    'coordinates': coords,
                    'label': torch.tensor(label, dtype=torch.long),
                    'wsi_id': wsi_id
                }
        
        features_list = []
        coords_list = []
        
        for i, patch_id in enumerate(patch_ids):
            patch_dir = os.path.join(wsi_path, 'patches')
            patch_path = os.path.join(patch_dir, f'{patch_id}.jpg')
            
            if os.path.exists(patch_path):
                from torchvision import transforms
                from PIL import Image
                
                img = Image.open(patch_path).convert('RGB')
                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                img_tensor = transform(img)
                features_list.append(img_tensor)
                
                if coordinates is not None:
                    coords_list.append(coordinates[i])
        
        if len(features_list) == 0:
            features = torch.zeros(1, 3, 224, 224)
            coords = None
        else:
            features = torch.stack(features_list)
            coords = torch.tensor(coords_list) if len(coords_list) > 0 else None
        
        return {
            'features': features,
            'coordinates': coords,
            'label': torch.tensor(label, dtype=torch.long),
            'wsi_id': wsi_id
        }


def collate_fn(batch):
    features = [item['features'] for item in batch]
    coordinates = [item['coordinates'] for item in batch]
    labels = torch.stack([item['label'] for item in batch])
    wsi_ids = [item['wsi_id'] for item in batch]
    
    return {
        'features': features,
        'coordinates': coordinates,
        'labels': labels,
        'wsi_ids': wsi_ids
    }


def create_model(model_type, n_classes, device):
    if model_type == 'clam':
        model = CLAM(
            embed_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            dropout=0.25,
            model_type='sb'
        )
    
    elif model_type == 'dtfd_mil':
        model = DTFD_MIL(
            feat_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            num_group=4,
            numLayer_Res=0,
            dropout=0.25
        )
    
    elif model_type in ['attention_deep_mil', 'abmil']:
        model = AttentionDeepMIL(
            embed_dim=1024,
            hidden_dim=512,
            n_classes=n_classes,
            dropout=0.25,
            gated=True
        )
    
    elif model_type == 'pegtb_mil':
        model = PEGTBMIL(
            n_classes=n_classes,
            feat_dim=1024,
            pos_dim=128,
            later_dim=512,
            mask_ratio=0.25,
            return_attn=False
        )
    
    elif model_type == 'transmil':
        model = TransMIL(
            n_classes=n_classes,
            embed_dim=512
        )
    
    elif model_type == 's4':
        model = S4Model(
            n_classes=n_classes,
            input_dim=1024,
            model_dim=256,
            state_dim=64,
            num_layers=4
        )
    
    elif model_type == 'slidegcd_dtfd_mil':
        model = SlideGCD_DTFDMIL(
            n_classes=n_classes,
            feat_dim=1024,
            hidden_dim=512,
            num_group=4,
            dropout=0.25
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model.to(device)


def extract_features_with_resnet(images, feature_extractor):
    with torch.no_grad():
        features = feature_extractor(images)
    return features


def train_one_epoch(model, train_loader, criterion, optimizer, device, feature_extractor, model_type, use_precomputed_features=True):
    model.train()
    if feature_extractor is not None:
        feature_extractor.eval()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(train_loader, desc="Training"):
        features_list = batch['features']
        coordinates_list = batch['coordinates']
        labels = batch['labels'].to(device)
        
        batch_loss = 0.0
        batch_preds = []
        
        for i in range(len(features_list)):
            feat_or_images = features_list[i].to(device)
            coords = coordinates_list[i]
            label = labels[i:i+1]
            
            if feat_or_images.shape[0] == 0:
                continue
            
            if use_precomputed_features and feat_or_images.dim() == 2:
                features = feat_or_images
            else:
                features = extract_features_with_resnet(feat_or_images, feature_extractor)
                features = features.squeeze(-1).squeeze(-1)
            
            if coords is not None:
                coords = coords.to(device).unsqueeze(0)
            
            optimizer.zero_grad()
            
            if model_type == 'clam':
                output = model(features)
                logits = output['logits']
            
            elif model_type == 'dtfd_mil':
                output = model(features)
                logits = output['logits']
            
            elif model_type in ['attention_deep_mil', 'abmil']:
                output = model(features)
                logits = output['logits']
            
            elif model_type == 'pegtb_mil':
                if coords is not None:
                    output = model(features, coords.squeeze(0) if coords.dim() > 2 else coords)
                else:
                    output = model(features)
                logits = output['logits']
            
            elif model_type == 'transmil':
                output = model(features)
                logits = output['logits']
            
            elif model_type == 's4':
                output = model(features)
                logits = output['logits']
            
            elif model_type == 'slidegcd_dtfd_mil':
                output = model(features)
                logits = output['logits']
            
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            
            batch_loss += loss.item()
            
            pred = torch.argmax(logits, dim=1)
            batch_preds.append(pred.item())
        
        total_loss += batch_loss / len(features_list)
        all_preds.extend(batch_preds)
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(train_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device, feature_extractor, model_type, use_precomputed_features=True):
    model.eval()
    if feature_extractor is not None:
        feature_extractor.eval()
    
    total_loss = 0.0
    all_preds = []
    all_probs = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            features_list = batch['features']
            coordinates_list = batch['coordinates']
            labels = batch['labels'].to(device)
            
            batch_loss = 0.0
            batch_preds = []
            batch_probs = []
            
            for i in range(len(features_list)):
                feat_or_images = features_list[i].to(device)
                coords = coordinates_list[i]
                label = labels[i:i+1]
                
                if feat_or_images.shape[0] == 0:
                    continue
                
                if use_precomputed_features and feat_or_images.dim() == 2:
                    features = feat_or_images
                else:
                    features = extract_features_with_resnet(feat_or_images, feature_extractor)
                    features = features.squeeze(-1).squeeze(-1)
                
                if coords is not None:
                    coords = coords.to(device)
                    if coords.dim() == 1:
                        coords = coords.unsqueeze(0)
                
                if model_type == 'clam':
                    output = model(features)
                    logits = output['logits']
                
                elif model_type == 'dtfd_mil':
                    output = model(features)
                    logits = output['logits']
                
                elif model_type in ['attention_deep_mil', 'abmil']:
                    output = model(features)
                    logits = output['logits']
                
                elif model_type == 'pegtb_mil':
                    if coords is not None:
                        output = model(features, coords.squeeze(0) if coords.dim() > 2 else coords)
                    else:
                        output = model(features)
                    logits = output['logits']
                
                elif model_type == 'transmil':
                    output = model(features)
                    logits = output['logits']
                
                elif model_type == 's4':
                    output = model(features)
                    logits = output['logits']
                
                elif model_type == 'slidegcd_dtfd_mil':
                    output = model(features)
                    logits = output['logits']
                
                loss = criterion(logits, label)
                batch_loss += loss.item()
                
                probs = torch.softmax(logits, dim=1)
                pred = torch.argmax(logits, dim=1)
                
                batch_preds.append(pred.item())
                batch_probs.append(probs.cpu().numpy())
            
            total_loss += batch_loss / len(features_list)
            all_preds.extend(batch_preds)
            all_probs.extend(batch_probs)
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(test_loader)
    accuracy = accuracy_score(all_labels, all_preds)
    
    all_probs = np.vstack(all_probs)
    if all_probs.shape[1] == 2:
        auc = roc_auc_score(all_labels, all_probs[:, 1])
    else:
        auc = 0.0
    
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return avg_loss, accuracy, auc, f1


def main():
    parser = argparse.ArgumentParser(description='Train MIL models')
    parser.add_argument('--model', type=str, required=True,
                       choices=['clam', 'dtfd_mil', 'attention_deep_mil', 'abmil',
                               'pegtb_mil', 'transmil', 's4', 'slidegcd_dtfd_mil'],
                       help='MIL model type')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing WSI data')
    parser.add_argument('--label_file', type=str, required=True,
                       help='CSV file with labels (columns: wsi_id, label)')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--n_classes', type=int, default=2,
                       help='Number of classes')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size (number of WSIs)')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--num_workers', type=int, default=0,
                       help='Number of workers for data loading')
    parser.add_argument('--use_precomputed_features', action='store_true',
                       help='Use precomputed features (patch_features.npy) instead of extracting from images')
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    print(f"\nLoading data from {args.data_dir}")
    train_dataset = MILDataset(args.data_dir, args.label_file, split='train', 
                               use_precomputed_features=args.use_precomputed_features)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn
    )
    
    print(f"\nCreating {args.model} model")
    model = create_model(args.model, args.n_classes, device)
    
    feature_extractor = None
    if not args.use_precomputed_features:
        from torchvision.models import resnet50, ResNet50_Weights
        feature_extractor = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        feature_extractor = nn.Sequential(*list(feature_extractor.children())[:-1])
        feature_extractor = feature_extractor.to(device)
        feature_extractor.eval()
        print("Using ResNet50 for feature extraction")
    else:
        print("Using precomputed features from patch_features.npy")
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    best_acc = 0.0
    
    print(f"\nStarting training for {args.epochs} epochs")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, feature_extractor, args.model,
            use_precomputed_features=args.use_precomputed_features
        )
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        
        if train_acc > best_acc:
            best_acc = train_acc
            checkpoint_path = os.path.join(args.save_dir, f'{args.model}_best.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_acc': train_acc,
                'train_loss': train_loss,
            }, checkpoint_path)
            print(f"Saved best model to {checkpoint_path}")
    
    final_checkpoint_path = os.path.join(args.save_dir, f'{args.model}_final.pth')
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, final_checkpoint_path)
    print(f"\nTraining completed! Final model saved to {final_checkpoint_path}")


if __name__ == '__main__':
    main()
