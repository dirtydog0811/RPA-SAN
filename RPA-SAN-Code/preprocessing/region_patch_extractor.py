import os
import numpy as np
import cv2
from PIL import Image
from typing import List, Tuple, Dict, Optional
import json
from tqdm import tqdm

try:
    import openslide
    OPENSLIDE_AVAILABLE = True
except ImportError:
    OPENSLIDE_AVAILABLE = False
    print("Warning: openslide-python not installed. Large WSI support disabled.")
    print("Install with: pip install openslide-python")


class RegionPatchExtractor:
    """
    Region和Patch提取器

    支持两种模式:
    1. 内存模式: 适用于小图像（<10000×10000）
    2. 分块模式: 适用于超大WSI（使用OpenSlide）

    根据论文要求:
    1. Region: 720×720像素，互不重叠
    2. Patch: 180×180像素，步长90像素（50%重叠）
    3. 类别平衡采样策略
    """

    def __init__(
        self,
        region_size: int = 720,
        patch_size: int = 180,
        patch_stride: int = 90,
        high_prevalence_classes: List[int] = [0, 1],
        low_prevalence_classes: List[int] = [2, 3, 4, 5, 6],
        downsample_ratio: float = 0.3,
        min_roi_ratio: float = 0.1,
        use_openslide: bool = True
    ):
        """
        Args:
            region_size: Region大小（720×720）
            patch_size: Patch大小（180×180）
            patch_stride: Patch裁剪步长（90像素）
            high_prevalence_classes: 高流行度类别（需要下采样）
            low_prevalence_classes: 低流行度类别（完整保留）
            downsample_ratio: 高流行度类别的保留比例
            min_roi_ratio: Region中有效ROI的最小占比阈值
            use_openslide: 是否使用OpenSlide处理大WSI
        """
        self.region_size = region_size
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.high_prevalence_classes = high_prevalence_classes
        self.low_prevalence_classes = low_prevalence_classes
        self.downsample_ratio = downsample_ratio
        self.min_roi_ratio = min_roi_ratio
        self.use_openslide = use_openslide and OPENSLIDE_AVAILABLE

    def extract_regions_from_wsi_file(
        self,
        wsi_path: str,
        roi_mask_path: str,
        wsi_id: str,
        output_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        从WSI文件中提取Region-Patch对（支持超大WSI）

        Args:
            wsi_path: WSI文件路径
            roi_mask_path: ROI掩膜文件路径
            wsi_id: WSI标识符
            output_dir: 输出目录（如果提供，则增量保存）

        Returns:
            region_patch_pairs: Region-Patch配对列表
        """
        if self.use_openslide and wsi_path.endswith(('.svs', '.tif', '.tiff', '.ndpi')):
            return self._extract_with_openslide(wsi_path, roi_mask_path, wsi_id, output_dir)
        else:
            return self._extract_with_opencv(wsi_path, roi_mask_path, wsi_id)

    def _extract_with_openslide(
        self,
        wsi_path: str,
        roi_mask_path: str,
        wsi_id: str,
        output_dir: Optional[str] = None
    ) -> List[Dict]:
        """
        使用OpenSlide处理超大WSI（分块读取）
        """
        print(f"\n使用OpenSlide处理WSI: {wsi_id}")

        slide = openslide.OpenSlide(wsi_path)
        width, height = slide.dimensions

        print(f"WSI尺寸: {width}×{height}")

        roi_slide = None
        roi_is_image = False

        if roi_mask_path.endswith(('.svs', '.tif', '.tiff', '.ndpi')):
            roi_slide = openslide.OpenSlide(roi_mask_path)
        else:
            roi_mask_full = cv2.imread(roi_mask_path, cv2.IMREAD_GRAYSCALE)
            roi_is_image = True

        n_rows = height // self.region_size
        n_cols = width // self.region_size

        print(f"可裁剪Region数量: {n_rows}×{n_cols} = {n_rows * n_cols}")

        if output_dir:
            os.makedirs(os.path.join(output_dir, 'regions'), exist_ok=True)
            os.makedirs(os.path.join(output_dir, 'patches'), exist_ok=True)

        region_patch_pairs = []
        metadata = []

        pbar = tqdm(total=n_rows * n_cols, desc="处理Region")

        for i in range(n_rows):
            for j in range(n_cols):
                x = j * self.region_size
                y = i * self.region_size

                region_img = slide.read_region(
                    (x, y), 0, (self.region_size, self.region_size)
                )
                region_img = np.array(region_img.convert('RGB'))

                if roi_is_image:
                    region_mask = roi_mask_full[y:y+self.region_size, x:x+self.region_size]
                else:
                    roi_region = roi_slide.read_region(
                        (x, y), 0, (self.region_size, self.region_size)
                    )
                    region_mask = np.array(roi_region.convert('L'))

                roi_pixels = np.sum(region_mask > 0)
                total_pixels = self.region_size * self.region_size
                roi_ratio = roi_pixels / total_pixels

                if roi_ratio < self.min_roi_ratio:
                    pbar.update(1)
                    continue

                unique_classes, counts = np.unique(region_mask[region_mask > 0], return_counts=True)
                if len(unique_classes) == 0:
                    pbar.update(1)
                    continue

                dominant_class = unique_classes[np.argmax(counts)]

                patches = self.extract_patches_from_region(
                    region_img, region_mask, int(dominant_class)
                )

                if len(patches) == 0:
                    pbar.update(1)
                    continue

                sampled_patches = self.apply_class_balanced_sampling(patches)

                if len(sampled_patches) == 0:
                    pbar.update(1)
                    continue

                region_id = f"{wsi_id}_region_{len(region_patch_pairs):04d}"

                pair = {
                    'wsi_id': wsi_id,
                    'region_id': region_id,
                    'region_image': region_img,
                    'region_mask': region_mask,
                    'region_position': (x, y),
                    'region_class': int(dominant_class),
                    'region_roi_ratio': float(roi_ratio),
                    'patches': sampled_patches,
                    'n_patches': len(sampled_patches)
                }

                if output_dir:
                    self._save_single_region_patch_pair(pair, output_dir)

                    metadata.append({
                        'wsi_id': wsi_id,
                        'region_id': region_id,
                        'region_position': (x, y),
                        'region_class': int(dominant_class),
                        'region_roi_ratio': float(roi_ratio),
                        'n_patches': len(sampled_patches),
                        'patches': [
                            {
                                'patch_id': f"{region_id}_patch_{idx:04d}",
                                'position': p['position'],
                                'class': p['class'],
                                'roi_ratio': p['roi_ratio']
                            }
                            for idx, p in enumerate(sampled_patches)
                        ]
                    })

                    del pair['region_image']
                    del pair['region_mask']
                    del pair['patches']

                region_patch_pairs.append(pair)
                pbar.update(1)

        pbar.close()

        slide.close()
        if roi_slide:
            roi_slide.close()

        if output_dir and metadata:
            metadata_path = os.path.join(output_dir, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"✓ 元数据已保存: {metadata_path}")

        print(f"\n总结:")
        print(f"  有效Region数量: {len(region_patch_pairs)}")
        total_patches = sum(p.get('n_patches', 0) for p in region_patch_pairs)
        print(f"  总Patch数量: {total_patches}")

        return region_patch_pairs

    def _extract_with_opencv(
        self,
        wsi_path: str,
        roi_mask_path: str,
        wsi_id: str
    ) -> List[Dict]:
        """
        使用OpenCV处理小图像（加载到内存）
        """
        print(f"\n使用OpenCV处理WSI: {wsi_id}")
        print("警告: 图像将完全加载到内存")

        wsi_image = cv2.imread(wsi_path)
        wsi_image = cv2.cvtColor(wsi_image, cv2.COLOR_BGR2RGB)

        roi_mask = cv2.imread(roi_mask_path, cv2.IMREAD_GRAYSCALE)

        return self.process_wsi(wsi_image, roi_mask, wsi_id)

    def _save_single_region_patch_pair(self, pair: Dict, output_dir: str):
        """
        保存单个Region-Patch对（增量保存）
        """
        region_id = pair['region_id']

        region_img_path = os.path.join(output_dir, 'regions', f"{region_id}.jpg")
        region_mask_path = os.path.join(output_dir, 'regions', f"{region_id}_mask.png")

        cv2.imwrite(region_img_path, cv2.cvtColor(pair['region_image'], cv2.COLOR_RGB2BGR))
        cv2.imwrite(region_mask_path, pair['region_mask'])

        for patch_idx, patch in enumerate(pair['patches']):
            patch_id = f"{region_id}_patch_{patch_idx:04d}"

            patch_img_path = os.path.join(output_dir, 'patches', f"{patch_id}.jpg")
            patch_mask_path = os.path.join(output_dir, 'patches', f"{patch_id}_mask.png")

            cv2.imwrite(patch_img_path, cv2.cvtColor(patch['image'], cv2.COLOR_RGB2BGR))
            cv2.imwrite(patch_mask_path, patch['mask'])

    def extract_regions_from_wsi(
        self,
        wsi_image: np.ndarray,
        roi_mask: np.ndarray
    ) -> List[Dict]:
        """
        从WSI中提取互不重叠的720×720 Region（内存模式）

        Args:
            wsi_image: WSI图像 [H, W, 3]
            roi_mask: ROI标注掩膜 [H, W]

        Returns:
            regions: Region列表
        """
        h, w = wsi_image.shape[:2]
        regions = []

        n_rows = h // self.region_size
        n_cols = w // self.region_size

        print(f"WSI尺寸: {h}×{w}")
        print(f"可裁剪Region数量: {n_rows}×{n_cols} = {n_rows * n_cols}")

        for i in range(n_rows):
            for j in range(n_cols):
                y_start = i * self.region_size
                x_start = j * self.region_size
                y_end = y_start + self.region_size
                x_end = x_start + self.region_size

                region_img = wsi_image[y_start:y_end, x_start:x_end]
                region_mask = roi_mask[y_start:y_end, x_start:x_end]

                roi_pixels = np.sum(region_mask > 0)
                total_pixels = self.region_size * self.region_size
                roi_ratio = roi_pixels / total_pixels

                if roi_ratio < self.min_roi_ratio:
                    continue

                unique_classes, counts = np.unique(region_mask[region_mask > 0], return_counts=True)
                if len(unique_classes) > 0:
                    dominant_class = unique_classes[np.argmax(counts)]
                else:
                    continue

                regions.append({
                    'image': region_img,
                    'mask': region_mask,
                    'position': (x_start, y_start),
                    'dominant_class': int(dominant_class),
                    'roi_ratio': float(roi_ratio)
                })

        print(f"提取到有效Region数量: {len(regions)}")
        return regions

    def extract_patches_from_region(
        self,
        region_image: np.ndarray,
        region_mask: np.ndarray,
        region_class: int
    ) -> List[Dict]:
        """
        从Region中提取180×180的重叠Patch（步长90像素）
        """
        patches = []

        n_patches_per_dim = (self.region_size - self.patch_size) // self.patch_stride + 1

        for i in range(n_patches_per_dim):
            for j in range(n_patches_per_dim):
                y_start = i * self.patch_stride
                x_start = j * self.patch_stride
                y_end = y_start + self.patch_size
                x_end = x_start + self.patch_size

                patch_img = region_image[y_start:y_end, x_start:x_end]
                patch_mask = region_mask[y_start:y_end, x_start:x_end]

                roi_pixels = np.sum(patch_mask > 0)
                total_pixels = self.patch_size * self.patch_size
                roi_ratio = roi_pixels / total_pixels

                if roi_ratio < self.min_roi_ratio:
                    continue

                unique_classes, counts = np.unique(patch_mask[patch_mask > 0], return_counts=True)
                if len(unique_classes) > 0:
                    patch_class = unique_classes[np.argmax(counts)]
                else:
                    continue

                patches.append({
                    'image': patch_img,
                    'mask': patch_mask,
                    'position': (x_start, y_start),
                    'class': int(patch_class),
                    'roi_ratio': float(roi_ratio)
                })

        return patches

    def apply_class_balanced_sampling(
        self,
        patches: List[Dict]
    ) -> List[Dict]:
        """
        应用类别平衡采样策略
        """
        sampled_patches = []

        patches_by_class = {}
        for patch in patches:
            cls = patch['class']
            if cls not in patches_by_class:
                patches_by_class[cls] = []
            patches_by_class[cls].append(patch)

        for cls, cls_patches in patches_by_class.items():
            if cls in self.high_prevalence_classes:
                n_samples = int(len(cls_patches) * self.downsample_ratio)
                indices = np.random.choice(len(cls_patches), n_samples, replace=False)
                sampled = [cls_patches[i] for i in indices]
                sampled_patches.extend(sampled)
            elif cls in self.low_prevalence_classes:
                sampled_patches.extend(cls_patches)
            else:
                sampled_patches.extend(cls_patches)

        return sampled_patches

    def process_wsi(
        self,
        wsi_image: np.ndarray,
        roi_mask: np.ndarray,
        wsi_id: str
    ) -> List[Dict]:
        """
        处理单个WSI（内存模式）
        """
        print(f"\n处理WSI: {wsi_id}")

        print("步骤1: 提取Region (720×720, 互不重叠)")
        regions = self.extract_regions_from_wsi(wsi_image, roi_mask)

        print("\n步骤2: 提取Patch (180×180, 步长90)")
        region_patch_pairs = []

        for region_idx, region in enumerate(tqdm(regions, desc="处理Region")):
            patches = self.extract_patches_from_region(
                region['image'],
                region['mask'],
                region['dominant_class']
            )

            if len(patches) == 0:
                continue

            sampled_patches = self.apply_class_balanced_sampling(patches)

            if len(sampled_patches) == 0:
                continue

            region_patch_pairs.append({
                'wsi_id': wsi_id,
                'region_id': f"{wsi_id}_region_{region_idx:04d}",
                'region_image': region['image'],
                'region_mask': region['mask'],
                'region_position': region['position'],
                'region_class': region['dominant_class'],
                'region_roi_ratio': region['roi_ratio'],
                'patches': sampled_patches,
                'n_patches': len(sampled_patches)
            })

        print(f"\n总结:")
        print(f"  有效Region数量: {len(region_patch_pairs)}")
        total_patches = sum(pair['n_patches'] for pair in region_patch_pairs)
        print(f"  总Patch数量: {total_patches}")

        return region_patch_pairs

    def save_region_patch_pairs(
        self,
        region_patch_pairs: List[Dict],
        output_dir: str
    ):
        """
        保存Region-Patch对到磁盘
        """
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'regions'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'patches'), exist_ok=True)

        metadata = []

        print(f"\n保存Region-Patch对到: {output_dir}")

        for pair in tqdm(region_patch_pairs, desc="保存数据"):
            region_id = pair['region_id']

            region_img_path = os.path.join(output_dir, 'regions', f"{region_id}.jpg")
            region_mask_path = os.path.join(output_dir, 'regions', f"{region_id}_mask.png")

            cv2.imwrite(region_img_path, cv2.cvtColor(pair['region_image'], cv2.COLOR_RGB2BGR))
            cv2.imwrite(region_mask_path, pair['region_mask'])

            patch_info = []
            for patch_idx, patch in enumerate(pair['patches']):
                patch_id = f"{region_id}_patch_{patch_idx:04d}"

                patch_img_path = os.path.join(output_dir, 'patches', f"{patch_id}.jpg")
                patch_mask_path = os.path.join(output_dir, 'patches', f"{patch_id}_mask.png")

                cv2.imwrite(patch_img_path, cv2.cvtColor(patch['image'], cv2.COLOR_RGB2BGR))
                cv2.imwrite(patch_mask_path, patch['mask'])

                patch_info.append({
                    'patch_id': patch_id,
                    'position': patch['position'],
                    'class': patch['class'],
                    'roi_ratio': patch['roi_ratio']
                })

            metadata.append({
                'wsi_id': pair['wsi_id'],
                'region_id': region_id,
                'region_position': pair['region_position'],
                'region_class': pair['region_class'],
                'region_roi_ratio': pair['region_roi_ratio'],
                'n_patches': pair['n_patches'],
                'patches': patch_info
            })

        metadata_path = os.path.join(output_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"✓ 保存完成!")
        print(f"  Region数量: {len(region_patch_pairs)}")
        print(f"  Patch总数: {sum(pair['n_patches'] for pair in region_patch_pairs)}")
        print(f"  元数据: {metadata_path}")


if __name__ == '__main__':
    extractor = RegionPatchExtractor(
        region_size=720,
        patch_size=180,
        patch_stride=90,
        high_prevalence_classes=[0, 1],
        low_prevalence_classes=[2, 3, 4, 5, 6],
        downsample_ratio=0.3,
        min_roi_ratio=0.1,
        use_openslide=True
    )
