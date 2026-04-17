"""
VisDrone & UAV123 数据集解析与统计分析工具

VisDrone annotation format (per line):
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

Categories:
    0: ignored regions, 1: pedestrian, 2: people, 3: bicycle, 4: car,
    5: van, 6: truck, 7: tricycle, 8: awning-tricycle, 9: bus, 10: motor, 11: others

Occlusion: 0=no, 1=partial, 2=heavy
Truncation: 0=no, 1=partial
"""

import os
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# VisDrone category mapping
VISDRONE_CATEGORIES = {
    0: "ignored",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}

VISDRONE_OCCLUSION = {0: "no occlusion", 1: "partial occlusion", 2: "heavy occlusion"}
VISDRONE_TRUNCATION = {0: "no truncation", 1: "partial truncation"}


def parse_visdrone_annotation(anno_path: str) -> list[dict]:
    """Parse a single VisDrone annotation file."""
    annotations = []
    with open(anno_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 8:
                continue
            annotations.append({
                "bbox_left": int(parts[0]),
                "bbox_top": int(parts[1]),
                "bbox_width": int(parts[2]),
                "bbox_height": int(parts[3]),
                "score": int(parts[4]),
                "category": int(parts[5]),
                "truncation": int(parts[6]),
                "occlusion": int(parts[7]),
            })
    return annotations


def load_visdrone_split(data_dir: str, split: str = "train") -> pd.DataFrame:
    """
    Load all annotations for a VisDrone split into a DataFrame.

    Args:
        data_dir: Path to VisDrone data directory (containing VisDrone2019-DET-{split}/)
        split: One of 'train', 'val', 'test-dev'

    Returns:
        DataFrame with columns: image_name, bbox_left, bbox_top, bbox_width, bbox_height,
                                score, category, truncation, occlusion
    """
    split_dir = Path(data_dir) / f"VisDrone2019-DET-{split}"
    anno_dir = split_dir / "annotations"
    img_dir = split_dir / "images"

    if not anno_dir.exists():
        raise FileNotFoundError(f"Annotation directory not found: {anno_dir}")

    records = []
    anno_files = sorted(anno_dir.glob("*.txt"))
    for anno_file in tqdm(anno_files, desc=f"Loading {split}"):
        image_name = anno_file.stem
        for ann in parse_visdrone_annotation(str(anno_file)):
            ann["image_name"] = image_name
            ann["split"] = split
            records.append(ann)

    df = pd.DataFrame(records)
    if not df.empty:
        df["category_name"] = df["category"].map(VISDRONE_CATEGORIES)
        df["bbox_area"] = df["bbox_width"] * df["bbox_height"]
        # Size classification (COCO-style thresholds)
        df["size_class"] = pd.cut(
            df["bbox_area"],
            bins=[0, 32**2, 96**2, float("inf")],
            labels=["small", "medium", "large"],
        )
    return df


def load_all_visdrone(data_dir: str) -> pd.DataFrame:
    """Load all VisDrone splits into a single DataFrame."""
    dfs = []
    for split in ["train", "val", "test-dev"]:
        try:
            df = load_visdrone_split(data_dir, split)
            dfs.append(df)
        except FileNotFoundError:
            print(f"Warning: {split} split not found, skipping.")
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def get_image_sizes(data_dir: str, split: str = "train", sample_n: int = 0) -> pd.DataFrame:
    """Get image dimensions for a VisDrone split."""
    img_dir = Path(data_dir) / f"VisDrone2019-DET-{split}" / "images"
    if not img_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    img_files = sorted(img_dir.glob("*.jpg"))
    if sample_n > 0 and sample_n < len(img_files):
        rng = np.random.default_rng(42)
        indices = rng.choice(len(img_files), sample_n, replace=False)
        img_files = [img_files[i] for i in sorted(indices)]

    records = []
    for img_file in tqdm(img_files, desc=f"Reading image sizes ({split})"):
        with Image.open(img_file) as img:
            w, h = img.size
        records.append({"image_name": img_file.stem, "width": w, "height": h, "split": split})

    return pd.DataFrame(records)


def visdrone_category_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Get category distribution, excluding 'ignored' regions."""
    filtered = df[df["category"] != 0]
    counts = filtered["category_name"].value_counts().reset_index()
    counts.columns = ["category", "count"]
    return counts


def objects_per_image(df: pd.DataFrame, exclude_ignored: bool = True) -> pd.Series:
    """Get distribution of number of objects per image."""
    filtered = df[df["category"] != 0] if exclude_ignored else df
    return filtered.groupby("image_name").size()


def bbox_size_distribution(df: pd.DataFrame, exclude_ignored: bool = True) -> pd.DataFrame:
    """Get bounding box size distribution."""
    filtered = df[df["category"] != 0] if exclude_ignored else df
    return filtered["size_class"].value_counts().reset_index()


def occlusion_truncation_stats(df: pd.DataFrame) -> dict:
    """Get occlusion and truncation statistics."""
    filtered = df[df["category"] != 0]
    occ_counts = filtered["occlusion"].map(VISDRONE_OCCLUSION).value_counts()
    trunc_counts = filtered["truncation"].map(VISDRONE_TRUNCATION).value_counts()
    return {"occlusion": occ_counts, "truncation": trunc_counts}


def load_uav123_metadata(config_path: str) -> pd.DataFrame:
    """Load UAV123 sequence metadata from the got-10k config JSON."""
    with open(config_path) as f:
        data = json.load(f)

    records = []
    for dataset_name, sequences in data.items():
        for seq_name, info in sequences.items():
            records.append({
                "dataset": dataset_name,
                "sequence": seq_name,
                "folder": info.get("folder_name", seq_name),
                "start_frame": info["start_frame"],
                "end_frame": info["end_frame"],
                "num_frames": info["end_frame"] - info["start_frame"] + 1,
            })
    return pd.DataFrame(records)


def print_visdrone_summary(df: pd.DataFrame):
    """Print a summary of VisDrone dataset statistics."""
    print("=" * 60)
    print("VisDrone-DET Dataset Summary")
    print("=" * 60)

    for split in df["split"].unique():
        split_df = df[df["split"] == split]
        n_images = split_df["image_name"].nunique()
        n_annos = len(split_df)
        n_valid = len(split_df[split_df["category"] != 0])
        print(f"\n--- {split} split ---")
        print(f"  Images: {n_images}")
        print(f"  Total annotations: {n_annos}")
        print(f"  Valid objects (excl. ignored): {n_valid}")
        print(f"  Avg objects/image: {n_valid / max(n_images, 1):.1f}")

    print("\n--- Category Distribution (all splits) ---")
    cat_dist = visdrone_category_distribution(df)
    for _, row in cat_dist.iterrows():
        print(f"  {row['category']:20s}: {row['count']:>7d}")

    print("\n--- Size Distribution (all splits) ---")
    size_dist = bbox_size_distribution(df)
    for _, row in size_dist.iterrows():
        print(f"  {row['size_class']:10s}: {row['count']:>7d}")

    print("\n--- Occlusion & Truncation ---")
    stats = occlusion_truncation_stats(df)
    for key, counts in stats.items():
        print(f"  {key}:")
        for label, count in counts.items():
            print(f"    {label:25s}: {count:>7d}")


if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/VisDrone"
    print(f"Loading VisDrone data from: {data_dir}")
    df = load_all_visdrone(data_dir)
    if not df.empty:
        print_visdrone_summary(df)
    else:
        print("No data found.")
