import os
import sys
import json
import numpy as np
import torch
from tqdm import tqdm
import argparse


def convert_wsi_features(wsi_path, wsi_id):
    """
    将preprocessing生成的格式转换为generate_pseudo.py期望的格式
    
    输入格式（preprocessing）:
    - metadata.json: [{"region_id": ..., "patches": [{"patch_id": ..., "position": [x, y]}]}]
    - patch_features.npy: numpy array of features
    
    输出格式（generate_pseudo.py）:
    - features.pt: torch tensor of features
    - metadata.json: {"coordinates": [[x, y], ...]}
    - coordinates.pt: torch tensor of coordinates
    """
    
    metadata_path = os.path.join(wsi_path, 'metadata.json')
    if not os.path.exists(metadata_path):
        print(f"  ✗ metadata.json not found")
        return False
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    coordinates = []
    patch_ids = []
    
    if isinstance(metadata, list):
        for region_meta in metadata:
            for patch_info in region_meta.get('patches', []):
                patch_ids.append(patch_info['patch_id'])
                if 'position' in patch_info:
                    coordinates.append(patch_info['position'])
                elif 'coordinate' in patch_info:
                    coordinates.append(patch_info['coordinate'])
    
    if len(coordinates) == 0:
        print(f"  ✗ No coordinates found in metadata")
        return False
    
    features_npy_path = os.path.join(wsi_path, 'patch_features.npy')
    if os.path.exists(features_npy_path):
        features_array = np.load(features_npy_path)
        features_tensor = torch.from_numpy(features_array).float()
        
        features_pt_path = os.path.join(wsi_path, 'features.pt')
        torch.save(features_tensor, features_pt_path)
        print(f"  ✓ Converted features: {features_tensor.shape}")
    else:
        print(f"  ✗ patch_features.npy not found")
        return False
    
    new_metadata = {
        'coordinates': coordinates,
        'patch_ids': patch_ids,
        'n_patches': len(patch_ids)
    }
    
    metadata_new_path = os.path.join(wsi_path, 'metadata_pseudo.json')
    with open(metadata_new_path, 'w') as f:
        json.dump(new_metadata, f, indent=2)
    
    os.replace(metadata_new_path, metadata_path)
    
    coordinates_tensor = torch.tensor(coordinates).float()
    coordinates_pt_path = os.path.join(wsi_path, 'coordinates.pt')
    torch.save(coordinates_tensor, coordinates_pt_path)
    print(f"  ✓ Saved coordinates: {coordinates_tensor.shape}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Convert preprocessing output for generate_pseudo.py')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing WSI data')
    parser.add_argument('--label_file', type=str, required=True,
                       help='CSV file with labels')
    
    args = parser.parse_args()
    
    import pandas as pd
    df = pd.read_csv(args.label_file)
    
    print(f"Converting {len(df)} WSIs...")
    
    success_count = 0
    fail_count = 0
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        wsi_id = row['wsi_id']
        wsi_path = os.path.join(args.data_dir, wsi_id)
        
        if not os.path.exists(wsi_path):
            print(f"\n✗ {wsi_id}: directory not found")
            fail_count += 1
            continue
        
        print(f"\n{wsi_id}:")
        if convert_wsi_features(wsi_path, wsi_id):
            success_count += 1
        else:
            fail_count += 1
    
    print(f"\n{'='*60}")
    print(f"Conversion completed!")
    print(f"  Success: {success_count}")
    print(f"  Failed: {fail_count}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
