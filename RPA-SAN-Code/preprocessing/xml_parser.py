import os
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


class XMLAnnotationParser:

    def __init__(self, class_mapping: Optional[Dict[str, int]] = None):
        if class_mapping is None:
            self.class_mapping = {
                'Polygon': 0,
                'Spline': 1,
                'Rectangle': 2,
                'Ellipse': 3,
                'Point': 4,
                'PointSet': 5,
                'Polyline': 6
            }
        else:
            self.class_mapping = class_mapping

        print(f"XML Parser initialized with class mapping: {self.class_mapping}")

    def parse_xml(self, xml_path: str) -> Dict[int, List[np.ndarray]]:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        class_polygons = defaultdict(list)

        annotations = root.find('Annotations')
        if annotations is None:
            print(f"Warning: No annotations found in {xml_path}")
            return class_polygons

        for annotation in annotations.findall('Annotation'):
            annotation_type = annotation.get('Type', 'Unknown')

            class_id = self.class_mapping.get(annotation_type, 0)

            coordinates = annotation.find('Coordinates')
            if coordinates is None:
                continue

            points = []
            for coord in coordinates.findall('Coordinate'):
                x = float(coord.get('X', 0))
                y = float(coord.get('Y', 0))
                points.append([x, y])

            if len(points) > 0:
                polygon = np.array(points, dtype=np.float32)
                class_polygons[class_id].append(polygon)

        return dict(class_polygons)

    def generate_mask(
        self,
        class_polygons: Dict[int, List[np.ndarray]],
        mask_size: Tuple[int, int],
        scale: float = 1.0,
        offset: Tuple[int, int] = (0, 0)
    ) -> np.ndarray:
        height, width = mask_size
        mask = np.zeros((height, width), dtype=np.uint8)

        for class_id, polygons in class_polygons.items():
            for polygon in polygons:
                scaled_polygon = polygon * scale
                scaled_polygon[:, 0] -= offset[0]
                scaled_polygon[:, 1] -= offset[1]

                scaled_polygon = scaled_polygon.astype(np.int32)

                cv2.fillPoly(mask, [scaled_polygon], color=class_id)

        return mask

    def parse_and_generate_mask(
        self,
        xml_path: str,
        mask_size: Tuple[int, int],
        scale: float = 1.0,
        offset: Tuple[int, int] = (0, 0)
    ) -> Tuple[np.ndarray, Dict[int, List[np.ndarray]]]:
        class_polygons = self.parse_xml(xml_path)
        mask = self.generate_mask(class_polygons, mask_size, scale, offset)

        return mask, class_polygons

    def get_class_statistics(self, mask: np.ndarray) -> Dict[int, int]:
        unique, counts = np.unique(mask, return_counts=True)
        stats = dict(zip(unique.tolist(), counts.tolist()))
        return stats


def compute_patch_label_camelyon16(patch_mask: np.ndarray, threshold: float = 0.25) -> int:
    total_pixels = patch_mask.size
    positive_pixels = np.sum(patch_mask > 0)
    ratio = positive_pixels / total_pixels

    return 1 if ratio >= threshold else 0


def compute_patch_label_multiclass(patch_mask: np.ndarray) -> int:
    if patch_mask.size == 0:
        return 0

    flat_mask = patch_mask.flatten()

    if np.all(flat_mask == 0):
        return 0

    non_zero_mask = flat_mask[flat_mask > 0]
    if len(non_zero_mask) == 0:
        return 0

    label = np.bincount(non_zero_mask).argmax()
    return int(label)


if __name__ == '__main__':
    parser = XMLAnnotationParser()

    xml_path = r"D:\MIL-project\RPA-SAN\lesion_annotations-training\tumor_001.xml"

    if os.path.exists(xml_path):
        class_polygons = parser.parse_xml(xml_path)

        print(f"\nParsed {xml_path}")
        print(f"Found {len(class_polygons)} classes")
        for class_id, polygons in class_polygons.items():
            print(f"  Class {class_id}: {len(polygons)} polygons")

        mask, _ = parser.parse_and_generate_mask(
            xml_path,
            mask_size=(1000, 1000),
            scale=0.01
        )

        stats = parser.get_class_statistics(mask)
        print(f"\nMask statistics:")
        for class_id, count in stats.items():
            print(f"  Class {class_id}: {count} pixels ({count/mask.size*100:.2f}%)")
    else:
        print(f"XML file not found: {xml_path}")
