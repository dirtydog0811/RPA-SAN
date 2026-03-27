"""
将 generate_pseudo.py 生成的伪标签格式转换为 train.py 期望的格式

输入格式 (generate_pseudo.py):
- {wsi_id}/pseudo_labels.json
- {wsi_id}/pseudo_masks/patch_{id}.png

输出格式 (train.py 期望):
- {wsi_id}/patches/patch_{id}_pseudo_mask.png
- {wsi_id}/patches/patch_{id}_pseudo_label.txt
"""

import os
import json
import shutil
from tqdm import tqdm
import argparse


def convert_pseudo_labels(data_dir, overwrite=False):
    """
    转换伪标签格式

    Args:
        data_dir: 数据目录
        overwrite: 是否覆盖已存在的文件
    """
    print(f"转换伪标签格式: {data_dir}")

    wsi_dirs = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]

    converted_count = 0
    skipped_count = 0

    for wsi_id in tqdm(wsi_dirs, desc="转换WSI"):
        wsi_path = os.path.join(data_dir, wsi_id)

        pseudo_label_file = os.path.join(wsi_path, 'pseudo_labels.json')
        if not os.path.exists(pseudo_label_file):
            skipped_count += 1
            continue

        with open(pseudo_label_file, 'r') as f:
            pseudo_data = json.load(f)

        patch_labels = pseudo_data['patch_labels']

        metadata_file = os.path.join(wsi_path, 'metadata.json')
        if not os.path.exists(metadata_file):
            print(f"Warning: metadata.json not found for {wsi_id}")
            skipped_count += 1
            continue

        with open(metadata_file, 'r') as f:
            metadata = json.load(f)

        patch_ids = []
        if isinstance(metadata, list):
            for region_meta in metadata:
                for patch_info in region_meta.get('patches', []):
                    patch_ids.append(patch_info['patch_id'])
        elif isinstance(metadata, dict) and 'patches' in metadata:
            for patch_info in metadata['patches']:
                patch_ids.append(patch_info['patch_id'])

        if len(patch_ids) != len(patch_labels):
            print(f"Warning: patch数量不匹配 for {wsi_id}: {len(patch_ids)} vs {len(patch_labels)}")
            skipped_count += 1
            continue

        patches_dir = os.path.join(wsi_path, 'patches')
        pseudo_masks_dir = os.path.join(wsi_path, 'pseudo_masks')

        for i, patch_id in enumerate(patch_ids):
            patch_label = patch_labels[i]

            pseudo_label_txt = os.path.join(patches_dir, f'{patch_id}_pseudo_label.txt')
            if overwrite or not os.path.exists(pseudo_label_txt):
                with open(pseudo_label_txt, 'w') as f:
                    f.write(str(patch_label))

            src_mask = os.path.join(pseudo_masks_dir, f'patch_{i}.png')
            dst_mask = os.path.join(patches_dir, f'{patch_id}_pseudo_mask.png')

            if os.path.exists(src_mask):
                if overwrite or not os.path.exists(dst_mask):
                    shutil.copy(src_mask, dst_mask)
            else:
                print(f"Warning: mask not found: {src_mask}")

        converted_count += 1

    print(f"\n转换完成:")
    print(f"  成功转换: {converted_count} WSIs")
    print(f"  跳过: {skipped_count} WSIs")


def main():
    parser = argparse.ArgumentParser(description='Convert pseudo labels format')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Data directory containing WSI folders')
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing files')

    args = parser.parse_args()

    convert_pseudo_labels(args.data_dir, args.overwrite)


if __name__ == '__main__':
    main()
