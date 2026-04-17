"""
VisDrone 标注格式 → YOLO 格式转换

VisDrone格式 (每行):
    bbox_left,bbox_top,bbox_width,bbox_height,score,category,truncation,occlusion

YOLO格式 (每行):
    class_id x_center y_center width height   (归一化到 0-1)

类别映射: VisDrone category 1-10 → YOLO class 0-9
    跳过 category=0 (ignored regions) 和 category=11 (others)
"""

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm


# VisDrone category 1-10 → YOLO class 0-9
VISDRONE_TO_YOLO = {i: i - 1 for i in range(1, 11)}

YOLO_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def convert_annotation(anno_path: str, img_path: str, out_path: str) -> dict:
    """
    将单个 VisDrone 标注文件转换为 YOLO 格式。

    Returns:
        dict with conversion stats: total, converted, skipped_category, skipped_invalid
    """
    img = Image.open(img_path)
    img_w, img_h = img.size

    stats = {"total": 0, "converted": 0, "skipped_category": 0, "skipped_invalid": 0}
    lines = []

    with open(anno_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue

            stats["total"] += 1
            bbox_left = int(parts[0])
            bbox_top = int(parts[1])
            bbox_w = int(parts[2])
            bbox_h = int(parts[3])
            # score = int(parts[4])  # 不用 score 过滤，保留所有有效类别
            category = int(parts[5])

            # 跳过 ignored(0) 和 others(11)
            if category not in VISDRONE_TO_YOLO:
                stats["skipped_category"] += 1
                continue

            # 跳过零尺寸框
            if bbox_w <= 0 or bbox_h <= 0:
                stats["skipped_invalid"] += 1
                continue

            # 转换为 YOLO 格式 (归一化)
            x_center = (bbox_left + bbox_w / 2) / img_w
            y_center = (bbox_top + bbox_h / 2) / img_h
            w_norm = bbox_w / img_w
            h_norm = bbox_h / img_h

            # Clamp to [0, 1]
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            w_norm = max(0.0, min(1.0, w_norm))
            h_norm = max(0.0, min(1.0, h_norm))

            class_id = VISDRONE_TO_YOLO[category]
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
            stats["converted"] += 1

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
        if lines:
            f.write("\n")

    return stats


def convert_split(data_dir: str, split: str) -> dict:
    """
    转换一个 VisDrone split 的所有标注文件。

    Args:
        data_dir: VisDrone 数据根目录
        split: 'train', 'val', or 'test-dev'

    Returns:
        汇总统计
    """
    base = Path(data_dir) / f"VisDrone2019-DET-{split}"
    anno_dir = base / "annotations"
    img_dir = base / "images"
    label_dir = base / "labels"

    if not anno_dir.exists():
        raise FileNotFoundError(f"Annotation directory not found: {anno_dir}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    label_dir.mkdir(parents=True, exist_ok=True)

    anno_files = sorted(anno_dir.glob("*.txt"))
    total_stats = {"total": 0, "converted": 0, "skipped_category": 0, "skipped_invalid": 0, "files": 0}

    for anno_file in tqdm(anno_files, desc=f"Converting {split}"):
        stem = anno_file.stem
        # 找对应图片 (.jpg 或 .png)
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{stem}.png"
        if not img_path.exists():
            print(f"Warning: image not found for {stem}, skipping.")
            continue

        out_path = label_dir / f"{stem}.txt"
        stats = convert_annotation(str(anno_file), str(img_path), str(out_path))

        for k in ["total", "converted", "skipped_category", "skipped_invalid"]:
            total_stats[k] += stats[k]
        total_stats["files"] += 1

    return total_stats


def convert_all(data_dir: str) -> dict:
    """转换所有 split (train, val, test-dev)。"""
    results = {}
    for split in ["train", "val", "test-dev"]:
        try:
            stats = convert_split(data_dir, split)
            results[split] = stats
            print(f"\n{split}: {stats['files']} files, "
                  f"{stats['converted']}/{stats['total']} annotations converted, "
                  f"{stats['skipped_category']} skipped (category), "
                  f"{stats['skipped_invalid']} skipped (invalid)")
        except FileNotFoundError as e:
            print(f"Warning: {e}")
    return results


def verify_conversion(data_dir: str, split: str, n_samples: int = 5):
    """验证转换结果：检查坐标范围和文件数。"""
    base = Path(data_dir) / f"VisDrone2019-DET-{split}"
    anno_dir = base / "annotations"
    label_dir = base / "labels"

    n_anno = len(list(anno_dir.glob("*.txt")))
    n_label = len(list(label_dir.glob("*.txt")))
    print(f"\n[{split}] annotations: {n_anno}, labels: {n_label}, match: {n_anno == n_label}")

    # 抽样检查坐标范围
    label_files = sorted(label_dir.glob("*.txt"))[:n_samples]
    all_valid = True
    for lf in label_files:
        with open(lf) as f:
            for i, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if not (0 <= cls_id <= 9 and all(0 <= c <= 1 for c in coords)):
                    print(f"  Invalid: {lf.name} line {i}: {line.strip()}")
                    all_valid = False
    if all_valid:
        print(f"  Sample check passed ({len(label_files)} files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert VisDrone annotations to YOLO format")
    parser.add_argument("--data-dir", type=str, default="data/VisDrone",
                        help="Path to VisDrone data directory")
    parser.add_argument("--split", type=str, default="all",
                        choices=["train", "val", "test-dev", "all"],
                        help="Which split to convert")
    parser.add_argument("--verify", action="store_true", help="Verify conversion results")
    args = parser.parse_args()

    if args.split == "all":
        convert_all(args.data_dir)
        if args.verify:
            for s in ["train", "val", "test-dev"]:
                verify_conversion(args.data_dir, s)
    else:
        convert_split(args.data_dir, args.split)
        if args.verify:
            verify_conversion(args.data_dir, args.split)
