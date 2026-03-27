import os
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
from typing import List, Dict, Tuple, Optional
import json
from tqdm import tqdm
import argparse
from torchvision import models, transforms

try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    OPENSLIDE_AVAILABLE = False
    print("Warning: openslide-python not installed.")


class FeatureExtractor:

    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device

        resnet = models.resnet50(pretrained=True)
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model = self.model.to(device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])

        print(f"Feature extractor initialized on {device}")

    def extract_features(self, img: np.ndarray) -> np.ndarray:
        if img.shape[2] == 4:
            img = img[:, :, :3]

        img_pil = Image.fromarray(img)
        img_tensor = self.transform(img_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model(img_tensor)

        features = features.squeeze().cpu().numpy()
        return features


class WeaklySupervisedPreprocessor:

    def __init__(
        self,
        region_size: int = 720,
        patch_size: int = 180,
        patch_stride: int = 90,
        min_tissue_ratio: float = 0.1,
        extract_features: bool = True,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.region_size = region_size
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.min_tissue_ratio = min_tissue_ratio
        self.extract_features = extract_features

        if extract_features:
            self.feature_extractor = FeatureExtractor(device=device)
        else:
            self.feature_extractor = None

        print(f"Weakly Supervised Preprocessor initialized:")
        print(f"  Region size: {region_size}")
        print(f"  Patch size: {patch_size}")
        print(f"  Patch stride: {patch_stride}")
        print(f"  Extract features: {extract_features}")

    def process_wsi(
        self,
        wsi_path: str,
        wsi_id: str,
        wsi_label: int,
        output_dir: str
    ) -> Dict:
        os.makedirs(output_dir, exist_ok=True)

        wsi_output_dir = os.path.join(output_dir, wsi_id)
        regions_dir = os.path.join(wsi_output_dir, 'regions')
        patches_dir = os.path.join(wsi_output_dir, 'patches')
        os.makedirs(regions_dir, exist_ok=True)
        os.makedirs(patches_dir, exist_ok=True)

        if OPENSLIDE_AVAILABLE and wsi_path.endswith(('.svs', '.tif', '.tiff', '.ndpi')):
            slide = openslide.OpenSlide(wsi_path)
            wsi_width, wsi_height = slide.dimensions
            print(f"Processing WSI with OpenSlide: {wsi_id} ({wsi_width}x{wsi_height})")
        else:
            wsi_img = cv2.imread(wsi_path)
            if wsi_img is None:
                wsi_img = np.array(Image.open(wsi_path).convert('RGB'))
            wsi_height, wsi_width = wsi_img.shape[:2]
            print(f"Processing WSI with OpenCV: {wsi_id} ({wsi_width}x{wsi_height})")

        n_rows = wsi_height // self.region_size
        n_cols = wsi_width // self.region_size

        print(f"Extracting regions: {n_rows}x{n_cols} = {n_rows * n_cols}")

        metadata = []
        all_features = []
        all_patch_names = []
        total_patches = 0

        for row in tqdm(range(n_rows), desc="Processing regions"):
            for col in range(n_cols):
                region_y = row * self.region_size
                region_x = col * self.region_size

                region_id = f"{wsi_id}_region_{row:04d}_{col:04d}"

                if OPENSLIDE_AVAILABLE and wsi_path.endswith(('.svs', '.tif', '.tiff', '.ndpi')):
                    region_img = slide.read_region(
                        (region_x, region_y),
                        0,
                        (self.region_size, self.region_size)
                    ).convert('RGB')
                    region_img = np.array(region_img)
                else:
                    region_img = wsi_img[
                        region_y:region_y+self.region_size,
                        region_x:region_x+self.region_size
                    ]

                if region_img.shape[0] != self.region_size or region_img.shape[1] != self.region_size:
                    continue

                tissue_ratio = np.sum(region_img.mean(axis=2) < 230) / region_img.size * 3
                if tissue_ratio < self.min_tissue_ratio:
                    continue

                region_img_path = os.path.join(regions_dir, f"{region_id}.jpg")
                cv2.imwrite(region_img_path, cv2.cvtColor(region_img, cv2.COLOR_RGB2BGR))

                patches_info, patch_features = self._extract_patches_from_region(
                    region_img,
                    region_id,
                    patches_dir
                )

                if len(patches_info) > 0:
                    region_meta = {
                        'wsi_id': wsi_id,
                        'region_id': region_id,
                        'region_position': [region_x, region_y],
                        'n_patches': len(patches_info),
                        'patches': patches_info
                    }
                    metadata.append(region_meta)
                    total_patches += len(patches_info)

                    if self.extract_features and patch_features is not None:
                        all_features.extend(patch_features)
                        all_patch_names.extend([p['patch_id'] for p in patches_info])

        metadata_path = os.path.join(wsi_output_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        with open(os.path.join(wsi_output_dir, 'wsi_label.txt'), 'w') as f:
            f.write(str(wsi_label))

        if self.extract_features and len(all_features) > 0:
            features_array = np.array(all_features)
            np.save(os.path.join(wsi_output_dir, 'patch_features.npy'), features_array)

            with open(os.path.join(wsi_output_dir, 'patch_names.json'), 'w') as f:
                json.dump(all_patch_names, f, indent=2)

            print(f"Saved features: {features_array.shape}")

        print(f"Completed: {len(metadata)} regions, {total_patches} patches")

        if OPENSLIDE_AVAILABLE and wsi_path.endswith(('.svs', '.tif', '.tiff', '.ndpi')):
            slide.close()

        return {
            'wsi_id': wsi_id,
            'wsi_label': wsi_label,
            'n_regions': len(metadata),
            'n_patches': total_patches
        }

    def _extract_patches_from_region(
        self,
        region_img: np.ndarray,
        region_id: str,
        patches_dir: str
    ) -> Tuple[List[Dict], Optional[List[np.ndarray]]]:
        patches_info = []
        patch_features = [] if self.extract_features else None

        patch_idx = 0
        for y in range(0, self.region_size - self.patch_size + 1, self.patch_stride):
            for x in range(0, self.region_size - self.patch_size + 1, self.patch_stride):
                patch_img = region_img[y:y+self.patch_size, x:x+self.patch_size]

                tissue_ratio = np.sum(patch_img.mean(axis=2) < 230) / patch_img.size * 3
                if tissue_ratio < self.min_tissue_ratio:
                    continue

                patch_id = f"{region_id}_patch_{patch_idx:04d}"

                patch_img_path = os.path.join(patches_dir, f"{patch_id}.jpg")
                cv2.imwrite(patch_img_path, cv2.cvtColor(patch_img, cv2.COLOR_RGB2BGR))

                patches_info.append({
                    'patch_id': patch_id,
                    'position': [x, y]
                })

                if self.extract_features:
                    features = self.feature_extractor.extract_features(patch_img)
                    patch_features.append(features)

                patch_idx += 1

        return patches_info, patch_features


def main():
    parser = argparse.ArgumentParser(description='Weakly supervised preprocessing for RPA-SAN')

    parser.add_argument('--wsi_dir', type=str, required=True, help='WSI directory')
    parser.add_argument('--wsi_labels_csv', type=str, required=True, help='WSI labels CSV file')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory')
    parser.add_argument('--region_size', type=int, default=720, help='Region size')
    parser.add_argument('--patch_size', type=int, default=180, help='Patch size')
    parser.add_argument('--patch_stride', type=int, default=90, help='Patch stride')
    parser.add_argument('--extract_features', action='store_true', help='Extract ResNet50 features')
    parser.add_argument('--device', type=str, default='cuda', help='Device for feature extraction')

    args = parser.parse_args()

    preprocessor = WeaklySupervisedPreprocessor(
        region_size=args.region_size,
        patch_size=args.patch_size,
        patch_stride=args.patch_stride,
        extract_features=args.extract_features,
        device=args.device
    )

    import pandas as pd
    wsi_labels_df = pd.read_csv(args.wsi_labels_csv)

    print(f"\nLoaded {len(wsi_labels_df)} WSI labels")

    all_stats = []

    for idx, row in tqdm(wsi_labels_df.iterrows(), total=len(wsi_labels_df), desc="Processing WSIs"):
        wsi_id = row['wsi_id']
        wsi_label = int(row['label'])

        wsi_files = [f for f in os.listdir(args.wsi_dir) if f.startswith(wsi_id)]
        if len(wsi_files) == 0:
            print(f"Warning: WSI file not found for {wsi_id}, skipping")
            continue

        wsi_path = os.path.join(args.wsi_dir, wsi_files[0])

        try:
            stats = preprocessor.process_wsi(wsi_path, wsi_id, wsi_label, args.output_dir)
            all_stats.append(stats)
        except Exception as e:
            print(f"Error processing {wsi_id}: {e}")
            import traceback
            traceback.print_exc()

    stats_path = os.path.join(args.output_dir, 'preprocessing_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(all_stats, f, indent=2)

    print(f"\nPreprocessing completed!")
    print(f"Total WSIs processed: {len(all_stats)}")
    print(f"Statistics saved to: {stats_path}")


if __name__ == '__main__':
    main()
