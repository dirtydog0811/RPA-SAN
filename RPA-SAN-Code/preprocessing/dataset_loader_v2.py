import os
import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import List, Dict, Tuple, Optional
import random


class RPASANDataset(Dataset):

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        mode: str = 'supervised',
        region_size: int = 720,
        patch_size: int = 180,
        roi_size: Tuple[int, int] = (90, 90),
        transform_region=None,
        transform_patch=None,
        split_file: Optional[str] = None
    ):
        self.data_dir = data_dir
        self.split = split
        self.mode = mode
        self.region_size = region_size
        self.patch_size = patch_size
        self.roi_size = roi_size
        self.transform_region = transform_region
        self.transform_patch = transform_patch
        self.split_file = split_file

        self.samples = self._load_samples()

        print(f"Loading {split} dataset ({mode} mode):")
        print(f"  Number of samples: {len(self.samples)}")

    def _load_samples(self) -> List[Dict]:
        samples = []

        if self.split_file and os.path.exists(self.split_file):
            with open(self.split_file, 'r') as f:
                split_data = json.load(f)

            for sample_info in split_data:
                wsi_id = sample_info['wsi_id']
                region_id = sample_info['region_id']
                patch_id = sample_info['patch_id']
                true_label = sample_info.get('class', 0)

                wsi_path = os.path.join(self.data_dir, wsi_id)

                region_img_path = os.path.join(wsi_path, 'regions', f"{region_id}.jpg")
                patch_img_path = os.path.join(wsi_path, 'patches', f"{patch_id}.jpg")

                if not os.path.exists(region_img_path) or not os.path.exists(patch_img_path):
                    continue

                sample = {
                    'wsi_id': wsi_id,
                    'region_id': region_id,
                    'patch_id': patch_id,
                    'region_img_path': region_img_path,
                    'patch_img_path': patch_img_path,
                    'true_label': true_label
                }

                if self.mode == 'supervised':
                    mask_path = os.path.join(wsi_path, 'patches', f"{patch_id}_mask.png")
                    sample['mask_path'] = mask_path if os.path.exists(mask_path) else None
                    sample['label'] = true_label

                elif self.mode == 'weakly_supervised':
                    pseudo_labels_json = os.path.join(wsi_path, 'pseudo_labels.json')
                    if os.path.exists(pseudo_labels_json):
                        if not hasattr(self, '_pseudo_labels_cache'):
                            self._pseudo_labels_cache = {}

                        if wsi_id not in self._pseudo_labels_cache:
                            with open(pseudo_labels_json, 'r') as f:
                                self._pseudo_labels_cache[wsi_id] = json.load(f)

                        pseudo_data = self._pseudo_labels_cache[wsi_id]
                        patch_labels = pseudo_data['patch_labels']

                        metadata_path = os.path.join(wsi_path, 'metadata.json')
                        if os.path.exists(metadata_path):
                            with open(metadata_path, 'r') as f:
                                metadata = json.load(f)

                            patch_index = 0
                            found = False
                            if isinstance(metadata, list):
                                for region_meta in metadata:
                                    for i, patch_info in enumerate(region_meta.get('patches', [])):
                                        if patch_info['patch_id'] == patch_id:
                                            found = True
                                            break
                                        patch_index += 1
                                    if found:
                                        break

                            if patch_index < len(patch_labels):
                                pseudo_label = patch_labels[patch_index]
                            else:
                                pseudo_label = 0

                            pseudo_mask_path = os.path.join(wsi_path, 'pseudo_masks', f'patch_{patch_index}.png')
                        else:
                            pseudo_label = 0
                            pseudo_mask_path = None
                    else:
                        pseudo_mask_path = os.path.join(wsi_path, 'patches', f"{patch_id}_pseudo_mask.png")
                        pseudo_label_file = os.path.join(wsi_path, 'patches', f"{patch_id}_pseudo_label.txt")

                        if os.path.exists(pseudo_label_file):
                            with open(pseudo_label_file, 'r') as f:
                                pseudo_label = int(f.read().strip())
                        else:
                            pseudo_label = 0

                    sample['mask_path'] = pseudo_mask_path if pseudo_mask_path and os.path.exists(pseudo_mask_path) else None
                    sample['label'] = pseudo_label
                    sample['pseudo_label'] = pseudo_label

                samples.append(sample)

            return samples

        for wsi_dir in os.listdir(self.data_dir):
            wsi_path = os.path.join(self.data_dir, wsi_dir)
            if not os.path.isdir(wsi_path):
                continue

            metadata_path = os.path.join(wsi_path, 'metadata.json')
            if not os.path.exists(metadata_path):
                continue

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            for region_meta in metadata:
                region_id = region_meta['region_id']

                region_img_path = os.path.join(wsi_path, 'regions', f"{region_id}.jpg")

                if not os.path.exists(region_img_path):
                    continue

                for patch_info in region_meta['patches']:
                    patch_id = patch_info['patch_id']
                    true_label = patch_info.get('label', 0)

                    patch_img_path = os.path.join(wsi_path, 'patches', f"{patch_id}.jpg")

                    if not os.path.exists(patch_img_path):
                        continue

                    sample = {
                        'wsi_id': wsi_dir,
                        'region_id': region_id,
                        'patch_id': patch_id,
                        'region_img_path': region_img_path,
                        'patch_img_path': patch_img_path,
                        'true_label': true_label
                    }

                    if self.mode == 'supervised':
                        mask_path = os.path.join(wsi_path, 'patches', f"{patch_id}_mask.png")
                        sample['mask_path'] = mask_path if os.path.exists(mask_path) else None
                        sample['label'] = true_label

                    elif self.mode == 'weakly_supervised':
                        pseudo_labels_json = os.path.join(wsi_path, 'pseudo_labels.json')
                        if os.path.exists(pseudo_labels_json):
                            if not hasattr(self, '_pseudo_labels_cache'):
                                self._pseudo_labels_cache = {}

                            if wsi_dir not in self._pseudo_labels_cache:
                                with open(pseudo_labels_json, 'r') as f:
                                    self._pseudo_labels_cache[wsi_dir] = json.load(f)

                            pseudo_data = self._pseudo_labels_cache[wsi_dir]
                            patch_labels = pseudo_data['patch_labels']

                            patch_index = len([s for s in samples if s.get('wsi_id') == wsi_dir])
                            if patch_index < len(patch_labels):
                                pseudo_label = patch_labels[patch_index]
                            else:
                                pseudo_label = 0

                            pseudo_mask_path = os.path.join(wsi_path, 'pseudo_masks', f'patch_{patch_index}.png')
                        else:
                            pseudo_mask_path = os.path.join(wsi_path, 'patches', f"{patch_id}_pseudo_mask.png")
                            pseudo_label_file = os.path.join(wsi_path, 'patches', f"{patch_id}_pseudo_label.txt")

                            if os.path.exists(pseudo_label_file):
                                with open(pseudo_label_file, 'r') as f:
                                    pseudo_label = int(f.read().strip())
                            else:
                                pseudo_label = 0

                        sample['mask_path'] = pseudo_mask_path if os.path.exists(pseudo_mask_path) else None
                        sample['label'] = pseudo_label
                        sample['pseudo_label'] = pseudo_label

                    samples.append(sample)

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        region_img = cv2.imread(sample['region_img_path'])
        region_img = cv2.cvtColor(region_img, cv2.COLOR_BGR2RGB)
        region_img = cv2.resize(region_img, (self.region_size, self.region_size))

        patch_img = cv2.imread(sample['patch_img_path'])
        patch_img = cv2.cvtColor(patch_img, cv2.COLOR_BGR2RGB)
        patch_img = cv2.resize(patch_img, (self.patch_size, self.patch_size))

        if sample['mask_path'] and os.path.exists(sample['mask_path']):
            roi_mask = cv2.imread(sample['mask_path'], cv2.IMREAD_GRAYSCALE)
            roi_mask = cv2.resize(roi_mask, self.roi_size, interpolation=cv2.INTER_NEAREST)
            roi_mask = (roi_mask > 0).astype(np.float32)
        else:
            roi_mask = np.zeros(self.roi_size, dtype=np.float32)

        if self.transform_region:
            region_img = self.transform_region(region_img)
        else:
            region_img = torch.from_numpy(region_img).permute(2, 0, 1).float() / 255.0

        if self.transform_patch:
            patch_img = self.transform_patch(patch_img)
        else:
            patch_img = torch.from_numpy(patch_img).permute(2, 0, 1).float() / 255.0

        roi_mask = torch.from_numpy(roi_mask).unsqueeze(0)

        label = torch.tensor(sample['label'], dtype=torch.long)
        true_label = torch.tensor(sample['true_label'], dtype=torch.long)

        return {
            'region_img': region_img,
            'patch_img': patch_img,
            'roi_mask': roi_mask,
            'label': label,
            'true_label': true_label,
            'patch_id': sample['patch_id'],
            'region_id': sample['region_id']
        }


def get_transforms(split='train'):
    if split == 'train':
        transform_region = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        transform_patch = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform_region = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        transform_patch = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    return transform_region, transform_patch


def create_dataloaders(
    data_dir: str,
    mode: str = 'supervised',
    batch_size: int = 4,
    num_workers: int = 4,
    region_size: int = 720,
    patch_size: int = 180,
    roi_size: Tuple[int, int] = (90, 90),
    train_split_file: Optional[str] = None,
    test_split_file: Optional[str] = None
):
    transform_train_region, transform_train_patch = get_transforms(split='train')
    transform_test_region, transform_test_patch = get_transforms(split='test')

    if train_split_file is None:
        train_split_file = os.path.join(data_dir, 'train_split.json')
    if test_split_file is None:
        test_split_file = os.path.join(data_dir, 'test_split.json')

    train_dataset = RPASANDataset(
        data_dir=data_dir,
        split='train',
        mode=mode,
        region_size=region_size,
        patch_size=patch_size,
        roi_size=roi_size,
        transform_region=transform_train_region,
        transform_patch=transform_train_patch,
        split_file=train_split_file if os.path.exists(train_split_file) else None
    )

    test_dataset = RPASANDataset(
        data_dir=data_dir,
        split='test',
        mode=mode,
        region_size=region_size,
        patch_size=patch_size,
        roi_size=roi_size,
        transform_region=transform_test_region,
        transform_patch=transform_test_patch,
        split_file=test_split_file if os.path.exists(test_split_file) else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


if __name__ == '__main__':
    train_loader, test_loader = create_dataloaders(
        data_dir='./processed_data',
        mode='supervised',
        batch_size=2
    )

    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")

    for batch in train_loader:
        print(f"Region shape: {batch['region_img'].shape}")
        print(f"Patch shape: {batch['patch_img'].shape}")
        print(f"Mask shape: {batch['roi_mask'].shape}")
        print(f"Label shape: {batch['label'].shape}")
        print(f"True label shape: {batch['true_label'].shape}")
        break
