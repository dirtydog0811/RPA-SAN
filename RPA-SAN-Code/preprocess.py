import os
import argparse
import json
from tqdm import tqdm

from preprocessing import XMLAnnotationParser, RegionPatchExtractor, WeaklySupervisedPreprocessor


def preprocess_supervised(args):
    print("\n" + "="*80)
    print("Supervised Preprocessing")
    print("="*80)

    xml_parser = XMLAnnotationParser(dataset_type=args.dataset_type)

    extractor = RegionPatchExtractor(
        region_size=args.region_size,
        patch_size=args.patch_size,
        patch_stride=args.patch_stride,
        min_roi_ratio=args.min_roi_ratio,
        use_openslide=args.use_openslide
    )

    os.makedirs(args.output_dir, exist_ok=True)

    wsi_files = []
    for wsi_file in os.listdir(args.wsi_dir):
        if wsi_file.endswith(('.svs', '.tif', '.tiff', '.ndpi', '.jpg', '.png')):
            wsi_id = os.path.splitext(wsi_file)[0]
            wsi_path = os.path.join(args.wsi_dir, wsi_file)

            xml_file = f"{wsi_id}.xml"
            xml_path = os.path.join(args.xml_dir, xml_file)

            if not os.path.exists(xml_path):
                print(f"Warning: XML not found for {wsi_id}, skipping...")
                continue

            wsi_files.append({
                'wsi_id': wsi_id,
                'wsi_path': wsi_path,
                'xml_path': xml_path
            })

    print(f"Found {len(wsi_files)} WSI files with annotations")

    total_regions = 0
    total_patches = 0

    for wsi_info in tqdm(wsi_files, desc="Processing WSIs"):
        wsi_id = wsi_info['wsi_id']
        wsi_output_dir = os.path.join(args.output_dir, wsi_id)

        try:
            annotations = xml_parser.parse_xml(wsi_info['xml_path'])

            roi_mask = xml_parser.generate_mask(
                annotations,
                wsi_path=wsi_info['wsi_path']
            )

            region_patch_pairs = extractor.extract_regions_from_wsi_file(
                wsi_info['wsi_path'],
                roi_mask,
                wsi_id,
                output_dir=wsi_output_dir
            )

            total_regions += len(region_patch_pairs)
            for pair in region_patch_pairs:
                total_patches += pair.get('n_patches', 0)

            print(f"✓ {wsi_id}: {len(region_patch_pairs)} regions processed")

        except Exception as e:
            print(f"✗ Error processing {wsi_id}: {e}")
            continue

    print("\n" + "="*80)
    print("Preprocessing Summary")
    print("="*80)
    print(f"Total WSIs: {len(wsi_files)}")
    print(f"Total Regions: {total_regions}")
    print(f"Total Patches: {total_patches}")
    print(f"Output directory: {args.output_dir}")
    print("="*80)


def preprocess_weakly_supervised(args):
    print("\n" + "="*80)
    print("Weakly Supervised Preprocessing")
    print("="*80)

    preprocessor = WeaklySupervisedPreprocessor(
        region_size=args.region_size,
        patch_size=args.patch_size,
        patch_stride=args.patch_stride,
        extract_features=args.extract_features
    )

    os.makedirs(args.output_dir, exist_ok=True)

    wsi_files = []
    for wsi_file in os.listdir(args.wsi_dir):
        if wsi_file.endswith(('.svs', '.tif', '.tiff', '.ndpi', '.jpg', '.png')):
            wsi_id = os.path.splitext(wsi_file)[0]
            wsi_path = os.path.join(args.wsi_dir, wsi_file)
            wsi_files.append({
                'wsi_id': wsi_id,
                'wsi_path': wsi_path
            })

    print(f"Found {len(wsi_files)} WSI files")

    for wsi_info in tqdm(wsi_files, desc="Processing WSIs"):
        wsi_id = wsi_info['wsi_id']
        wsi_output_dir = os.path.join(args.output_dir, wsi_id)

        try:
            preprocessor.process_wsi(
                wsi_info['wsi_path'],
                wsi_id,
                wsi_output_dir
            )

            print(f"✓ {wsi_id} processed")

        except Exception as e:
            print(f"✗ Error processing {wsi_id}: {e}")
            continue

    print("\n" + "="*80)
    print("Preprocessing completed")
    print(f"Output directory: {args.output_dir}")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(description='RPA-SAN Data Preprocessing')

    parser.add_argument('--mode', type=str, required=True,
                        choices=['supervised', 'weakly_supervised'],
                        help='Preprocessing mode')

    parser.add_argument('--wsi_dir', type=str, required=True,
                        help='Directory containing WSI images')
    parser.add_argument('--xml_dir', type=str, default=None,
                        help='Directory containing XML annotations (for supervised mode)')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for processed data')

    parser.add_argument('--dataset_type', type=str, default='camelyon16',
                        choices=['camelyon16', 'ehbh', 'tcga'],
                        help='Dataset type (for supervised mode)')

    parser.add_argument('--region_size', type=int, default=720,
                        help='Region size in pixels')
    parser.add_argument('--patch_size', type=int, default=180,
                        help='Patch size in pixels')
    parser.add_argument('--patch_stride', type=int, default=90,
                        help='Patch stride in pixels')
    parser.add_argument('--min_roi_ratio', type=float, default=0.1,
                        help='Minimum ROI ratio for region selection')

    parser.add_argument('--use_openslide', action='store_true',
                        help='Use OpenSlide for large WSI files')
    parser.add_argument('--extract_features', action='store_true',
                        help='Extract ResNet50 features (for weakly supervised mode)')

    args = parser.parse_args()

    if args.mode == 'supervised':
        if args.xml_dir is None:
            parser.error("--xml_dir is required for supervised mode")
        preprocess_supervised(args)
    else:
        preprocess_weakly_supervised(args)


if __name__ == '__main__':
    main()
