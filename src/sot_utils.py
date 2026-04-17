"""
单目标跟踪 (SOT) 评估工具

支持数据集:
- VisDrone-SOT2019: sequences/ + annotations/ 目录结构
- UAV123: data_seq/UAV123/ + anno/UAV123/ 目录结构 (保留兼容)

标注格式 (per line):
    x, y, w, h   (逗号分隔, NaN 表示目标不可见)

提供：
- 数据加载 (VisDrone-SOT / UAV123)
- OPE (One-Pass Evaluation) 指标: Success Plot / Precision Plot / Normalized Precision
- 自动属性计算 (目标大小、序列长度、运动速度)
- 跟踪结果可视化 (帧标注, 对比视频, IoU 时序图)
"""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm


# ============================================================
# 可视化颜色
# ============================================================

TRACKER_COLORS = {
    "SiamFC": (0, 180, 0),          # 绿
    "OSTrack": (180, 0, 180),       # 紫
    "YOLO+ByteTrack": (0, 0, 220),  # 红
    "YOLO+BoT-SORT": (200, 140, 0), # 橙
}
TRACKER_COLORS_PLT = {
    "SiamFC": "#2ecc71",
    "OSTrack": "#9b59b6",
    "YOLO+ByteTrack": "#e74c3c",
    "YOLO+BoT-SORT": "#e67e22",
}
GT_COLOR = (0, 0, 255)  # BGR red for GT


# ============================================================
# VisDrone-SOT 数据加载
# ============================================================

def load_visdrone_sot_sequences(data_dir: str) -> dict:
    """
    Scan VisDrone-SOT directory for sequences.

    Expected structure:
        data_dir/
        ├── sequences/
        │   ├── uav0000001_00000_s/
        │   │   ├── 0000001.jpg, 0000002.jpg, ...
        │   └── ...
        └── annotations/
            ├── uav0000001_00000_s.txt
            └── ...

    Returns:
        {seq_name: {"num_frames": int, "anno_path": str, "seq_dir": str}}
    """
    data_dir = Path(data_dir)
    seq_dir = data_dir / "sequences"
    anno_dir = data_dir / "annotations"

    if not seq_dir.exists():
        raise FileNotFoundError(f"sequences/ not found in {data_dir}")

    config = {}
    for seq_path in sorted(seq_dir.iterdir()):
        if not seq_path.is_dir():
            continue
        seq_name = seq_path.name
        frames = sorted(seq_path.glob("*.jpg"))
        if not frames:
            continue
        anno_path = anno_dir / f"{seq_name}.txt"
        config[seq_name] = {
            "num_frames": len(frames),
            "anno_path": str(anno_path) if anno_path.exists() else None,
            "seq_dir": str(seq_path),
        }

    return config


def parse_visdrone_sot_annotation(anno_path: str) -> np.ndarray:
    """
    Parse a VisDrone-SOT annotation file. One line per frame: x,y,w,h

    Same format as UAV123. Handles NaN / empty lines (target absent).

    Returns:
        np.ndarray of shape (N, 4), NaN for absent frames
    """
    boxes = []
    with open(anno_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                boxes.append([np.nan, np.nan, np.nan, np.nan])
                continue
            try:
                parts = line.replace("\t", ",").split(",")
                vals = [float(p.strip()) for p in parts[:4]]
                if any(np.isnan(vals)) or vals[2] <= 0 or vals[3] <= 0:
                    boxes.append([np.nan, np.nan, np.nan, np.nan])
                else:
                    boxes.append(vals)
            except (ValueError, IndexError):
                boxes.append([np.nan, np.nan, np.nan, np.nan])
    return np.array(boxes, dtype=np.float64)


def get_visdrone_sot_frame_paths(data_dir: str, seq_name: str) -> list:
    """
    Get sorted list of frame image paths for a VisDrone-SOT sequence.

    Frame path pattern: {data_dir}/sequences/{seq_name}/*.jpg (sorted)
    """
    seq_dir = Path(data_dir) / "sequences" / seq_name
    return sorted([str(p) for p in seq_dir.glob("*.jpg")])


# ============================================================
# VisDrone-SOT 自动属性计算
# ============================================================

def compute_visdrone_sot_attributes(ground_truths: dict) -> dict:
    """
    Automatically compute tracking attributes for VisDrone-SOT sequences.

    Attributes computed:
    - target_size: small (<1000 px²), medium (1000-5000 px²), large (>5000 px²)
    - seq_length: short (<200 frames), medium (200-500), long (>500)
    - motion_speed: slow (<5 px/frame), fast (>=5 px/frame)

    Args:
        ground_truths: {seq_name: np.ndarray (N, 4)}

    Returns:
        {attribute_name: [seq_name, ...]}
    """
    attrs = {
        "small_target": [],
        "medium_target": [],
        "large_target": [],
        "short_sequence": [],
        "medium_sequence": [],
        "long_sequence": [],
        "slow_motion": [],
        "fast_motion": [],
    }

    for seq_name, gt in ground_truths.items():
        valid_mask = ~np.any(np.isnan(gt), axis=1)
        valid_gt = gt[valid_mask]

        if len(valid_gt) == 0:
            continue

        # Target size (mean area)
        areas = valid_gt[:, 2] * valid_gt[:, 3]
        mean_area = np.mean(areas)
        if mean_area < 1000:
            attrs["small_target"].append(seq_name)
        elif mean_area < 5000:
            attrs["medium_target"].append(seq_name)
        else:
            attrs["large_target"].append(seq_name)

        # Sequence length
        n_frames = len(gt)
        if n_frames < 200:
            attrs["short_sequence"].append(seq_name)
        elif n_frames < 500:
            attrs["medium_sequence"].append(seq_name)
        else:
            attrs["long_sequence"].append(seq_name)

        # Motion speed (mean center displacement between consecutive frames)
        centers = valid_gt[:, :2] + valid_gt[:, 2:4] / 2
        if len(centers) > 1:
            displacements = np.sqrt(np.sum(np.diff(centers, axis=0) ** 2, axis=1))
            mean_speed = np.mean(displacements)
            if mean_speed < 5:
                attrs["slow_motion"].append(seq_name)
            else:
                attrs["fast_motion"].append(seq_name)

    # Remove empty attributes
    attrs = {k: v for k, v in attrs.items() if v}
    return attrs


def compute_visdrone_sot_seq_attributes(attributes: dict) -> dict:
    """
    Build reverse mapping: sequence → list of attributes.

    Args:
        attributes: {attribute_name: [seq_name, ...]}

    Returns:
        {seq_name: [attr1, attr2, ...]}
    """
    seq_attrs = {}
    for attr, seqs in attributes.items():
        for seq in seqs:
            seq_attrs.setdefault(seq, []).append(attr)
    return seq_attrs


# ============================================================
# UAV123 数据加载 (保留兼容)
# ============================================================

UAV123_ATTRIBUTES = {
    "scale_variation": [
        "bike1", "bike2", "bike3", "bird1_1", "bird1_2", "bird1_3",
        "boat1", "boat2", "boat3", "boat4", "boat5", "boat6", "boat7", "boat8", "boat9",
        "building1", "building2", "building3", "building4", "building5",
        "car1", "car2", "car3", "car4", "car5", "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car7", "car8_1", "car8_2", "car9", "car10", "car11", "car12", "car13", "car14", "car15", "car16_1", "car16_2",
        "car17", "car18",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person4_1", "person4_2",
        "person5_1", "person5_2",
        "person6", "person7_1", "person7_2",
        "person8_1", "person8_2",
        "person9", "person10", "person11", "person12_1", "person12_2",
        "person13", "person14_1", "person14_2", "person14_3",
        "person15", "person16", "person17_1", "person17_2",
        "person18", "person19_1", "person19_2", "person19_3",
        "person20", "person21", "person22", "person23",
        "truck1", "truck2", "truck3", "truck4_1", "truck4_2",
        "uav1_1", "uav1_2", "uav1_3",
        "wakeboard1", "wakeboard2", "wakeboard3", "wakeboard4", "wakeboard5",
        "wakeboard6", "wakeboard7", "wakeboard8", "wakeboard9", "wakeboard10",
    ],
    "aspect_ratio_change": [
        "bike1", "bike2", "bike3",
        "bird1_1", "bird1_2", "bird1_3",
        "car1", "car3", "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car8_1", "car8_2", "car9", "car11", "car16_1", "car16_2",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person4_1", "person4_2", "person5_1", "person5_2",
        "person6", "person7_1", "person7_2", "person8_1", "person8_2",
        "person9", "person10", "person11", "person12_1", "person12_2",
        "person13", "person14_1", "person14_2", "person14_3",
        "person15", "person16", "person17_1", "person17_2",
        "person18", "person19_1", "person19_2", "person19_3",
        "person20", "person21", "person22", "person23",
        "truck1", "truck3", "truck4_1", "truck4_2",
        "wakeboard1", "wakeboard2", "wakeboard3", "wakeboard4", "wakeboard5",
        "wakeboard6", "wakeboard7", "wakeboard8", "wakeboard9", "wakeboard10",
    ],
    "fast_motion": [
        "bike1", "bike2", "bike3",
        "bird1_1", "bird1_2", "bird1_3",
        "car1", "car2", "car4", "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car8_1", "car8_2", "car9", "car11", "car14",
        "person1", "person4_1", "person4_2",
        "person14_1", "person14_2", "person14_3",
        "truck1", "truck4_1", "truck4_2",
        "uav1_1", "uav1_2", "uav1_3",
        "wakeboard1", "wakeboard2", "wakeboard3", "wakeboard4", "wakeboard5",
        "wakeboard6", "wakeboard7", "wakeboard8", "wakeboard9", "wakeboard10",
    ],
    "full_occlusion": [
        "bird1_1", "bird1_2", "bird1_3",
        "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car11",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person2_1", "person2_2",
        "person4_1", "person4_2",
        "person5_1", "person5_2",
        "person7_1", "person7_2",
        "person12_1", "person12_2",
        "person14_1", "person14_2", "person14_3",
        "person17_1", "person17_2",
        "person19_1", "person19_2", "person19_3",
    ],
    "partial_occlusion": [
        "bike1", "bike3",
        "car1", "car3", "car5", "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car8_1", "car8_2", "car9", "car11", "car14", "car16_1", "car16_2",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person4_1", "person4_2", "person5_1", "person5_2",
        "person6", "person7_1", "person7_2",
        "person8_1", "person8_2",
        "person9", "person10", "person11", "person12_1", "person12_2",
        "person13", "person14_1", "person14_2", "person14_3",
        "person15", "person16", "person17_1", "person17_2",
        "person18", "person19_1", "person19_2", "person19_3",
        "person20", "person21", "person22", "person23",
        "truck1", "truck3", "truck4_1", "truck4_2",
    ],
    "out_of_view": [
        "bird1_1", "bird1_2", "bird1_3",
        "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car11",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "person4_1", "person4_2",
        "person14_1", "person14_2", "person14_3",
        "person19_1", "person19_2", "person19_3",
    ],
    "background_clutter": [
        "bike1", "bike3",
        "car1", "car3", "car5", "car8_1", "car8_2", "car9", "car14", "car16_1", "car16_2",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person5_1", "person5_2", "person6",
        "person7_1", "person7_2",
        "person8_1", "person8_2",
        "person9", "person10", "person11", "person12_1", "person12_2",
        "person13", "person15", "person16",
        "person17_1", "person17_2", "person18",
        "person20", "person21", "person22", "person23",
        "truck1", "truck3",
    ],
    "illumination_variation": [
        "car1", "car3", "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car8_1", "car8_2", "car16_1", "car16_2",
        "person6",
        "person14_1", "person14_2", "person14_3",
    ],
    "viewpoint_change": [
        "bike1", "bike2", "bike3",
        "bird1_1", "bird1_2", "bird1_3",
        "car1", "car2", "car3", "car4", "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car8_1", "car8_2", "car9", "car11", "car14",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person4_1", "person4_2", "person5_1", "person5_2",
        "person6", "person7_1", "person7_2",
        "person14_1", "person14_2", "person14_3",
        "truck1", "truck3", "truck4_1", "truck4_2",
        "uav1_1", "uav1_2", "uav1_3",
        "wakeboard1", "wakeboard2", "wakeboard3", "wakeboard4", "wakeboard5",
        "wakeboard6", "wakeboard7", "wakeboard8", "wakeboard9", "wakeboard10",
    ],
    "camera_motion": [
        "bike1", "bike2", "bike3",
        "bird1_1", "bird1_2", "bird1_3",
        "boat1", "boat2", "boat3", "boat4", "boat5", "boat6", "boat7", "boat8", "boat9",
        "building1", "building2", "building3", "building4", "building5",
        "car1", "car2", "car3", "car4", "car5",
        "car6_1", "car6_2", "car6_3", "car6_4", "car6_5",
        "car7", "car8_1", "car8_2", "car9", "car10", "car11", "car12", "car13", "car14", "car15",
        "car16_1", "car16_2", "car17", "car18",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person4_1", "person4_2", "person5_1", "person5_2",
        "person6", "person7_1", "person7_2",
        "person8_1", "person8_2",
        "person9", "person10", "person11", "person12_1", "person12_2",
        "person13", "person14_1", "person14_2", "person14_3",
        "person15", "person16", "person17_1", "person17_2",
        "person18", "person19_1", "person19_2", "person19_3",
        "person20", "person21", "person22", "person23",
        "truck1", "truck2", "truck3", "truck4_1", "truck4_2",
        "uav1_1", "uav1_2", "uav1_3",
        "wakeboard1", "wakeboard2", "wakeboard3", "wakeboard4", "wakeboard5",
        "wakeboard6", "wakeboard7", "wakeboard8", "wakeboard9", "wakeboard10",
    ],
    "similar_object": [
        "boat1", "boat2", "boat3", "boat4", "boat5", "boat6", "boat7", "boat8", "boat9",
        "car1", "car3", "car5", "car8_1", "car8_2", "car9", "car14", "car16_1", "car16_2",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person1", "person2_1", "person2_2", "person3",
        "person5_1", "person5_2",
        "person7_1", "person7_2",
        "person8_1", "person8_2",
        "person9", "person10", "person11", "person12_1", "person12_2",
        "person13", "person15", "person16",
        "person17_1", "person17_2", "person18",
        "person20", "person21", "person22", "person23",
        "truck1", "truck3",
    ],
    "low_resolution": [
        "bird1_1", "bird1_2", "bird1_3",
        "boat1", "boat2", "boat3", "boat4", "boat5", "boat6", "boat7", "boat8", "boat9",
        "building1", "building2", "building3", "building4", "building5",
        "car2", "car4", "car5", "car7", "car10", "car12", "car13", "car15", "car17", "car18",
        "group1_1", "group1_2", "group1_3", "group1_4",
        "group2_1", "group2_2", "group2_3",
        "group3_1", "group3_2", "group3_3", "group3_4",
        "person4_1", "person4_2",
        "person14_1", "person14_2", "person14_3",
        "person19_1", "person19_2", "person19_3",
        "truck2", "truck4_1", "truck4_2",
        "uav1_1", "uav1_2", "uav1_3",
    ],
}

# 反向映射: sequence → list of attributes (UAV123 专用)
UAV123_SEQ_ATTRIBUTES = {}
for attr, seqs in UAV123_ATTRIBUTES.items():
    for seq in seqs:
        UAV123_SEQ_ATTRIBUTES.setdefault(seq, []).append(attr)


def load_uav123_sequence_config(config_path: str) -> dict:
    """Parse UAV123 config JSON, return sequence info dict."""
    with open(config_path) as f:
        data = json.load(f)

    config = {}
    for seq_name, info in data.get("UAV123", {}).items():
        config[seq_name] = {
            "folder_name": info.get("folder_name", seq_name),
            "start_frame": info["start_frame"],
            "end_frame": info["end_frame"],
            "num_frames": info["end_frame"] - info["start_frame"] + 1,
        }
    return config


# parse_uav123_annotation is the same as parse_visdrone_sot_annotation
parse_uav123_annotation = parse_visdrone_sot_annotation


def get_uav123_frame_paths(data_dir: str, folder_name: str,
                            start_frame: int, end_frame: int) -> list:
    """Get sorted list of frame image paths for a UAV123 sequence."""
    base = Path(data_dir) / "data_seq" / "UAV123" / folder_name
    paths = []
    for i in range(start_frame, end_frame + 1):
        paths.append(str(base / f"{i:06d}.jpg"))
    return paths


# ============================================================
# IoU 计算
# ============================================================

def compute_iou_xywh(box1, box2):
    """Compute IoU between two [x, y, w, h] boxes."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def compute_ious(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Compute per-frame IoU between predicted and GT boxes."""
    n = len(pred_boxes)
    ious = np.full(n, np.nan)

    for i in range(n):
        if np.any(np.isnan(gt_boxes[i])) or np.any(np.isnan(pred_boxes[i])):
            continue
        ious[i] = compute_iou_xywh(pred_boxes[i], gt_boxes[i])

    return ious


def compute_center_distances(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """Compute per-frame center distance between predicted and GT boxes."""
    n = len(pred_boxes)
    dists = np.full(n, np.nan)

    for i in range(n):
        if np.any(np.isnan(gt_boxes[i])) or np.any(np.isnan(pred_boxes[i])):
            continue
        pred_cx = pred_boxes[i][0] + pred_boxes[i][2] / 2
        pred_cy = pred_boxes[i][1] + pred_boxes[i][3] / 2
        gt_cx = gt_boxes[i][0] + gt_boxes[i][2] / 2
        gt_cy = gt_boxes[i][1] + gt_boxes[i][3] / 2
        dists[i] = np.sqrt((pred_cx - gt_cx) ** 2 + (pred_cy - gt_cy) ** 2)

    return dists


# ============================================================
# OPE 指标
# ============================================================

def compute_success_curve(pred_boxes: np.ndarray, gt_boxes: np.ndarray,
                          thresholds: np.ndarray = None) -> np.ndarray:
    """Compute success curve: fraction of valid frames where IoU >= threshold."""
    if thresholds is None:
        thresholds = np.linspace(0, 1, 21)

    ious = compute_ious(pred_boxes, gt_boxes)
    valid = ious[~np.isnan(ious)]

    if len(valid) == 0:
        return np.zeros_like(thresholds)

    success = np.array([np.mean(valid >= t) for t in thresholds])
    return success


def compute_precision_curve(pred_boxes: np.ndarray, gt_boxes: np.ndarray,
                             thresholds: np.ndarray = None) -> np.ndarray:
    """Compute precision curve: fraction of valid frames where center_dist < threshold."""
    if thresholds is None:
        thresholds = np.arange(0, 51, dtype=np.float64)

    dists = compute_center_distances(pred_boxes, gt_boxes)
    valid = dists[~np.isnan(dists)]

    if len(valid) == 0:
        return np.zeros_like(thresholds)

    precision = np.array([np.mean(valid <= t) for t in thresholds])
    return precision


def compute_normalized_precision_curve(pred_boxes: np.ndarray, gt_boxes: np.ndarray,
                                        thresholds: np.ndarray = None) -> np.ndarray:
    """Normalized precision: center distance / GT diagonal."""
    if thresholds is None:
        thresholds = np.linspace(0, 0.5, 51)

    dists = compute_center_distances(pred_boxes, gt_boxes)
    n = len(pred_boxes)
    norm_dists = np.full(n, np.nan)

    for i in range(n):
        if np.isnan(dists[i]) or np.any(np.isnan(gt_boxes[i])):
            continue
        diag = np.sqrt(gt_boxes[i][2] ** 2 + gt_boxes[i][3] ** 2)
        if diag > 0:
            norm_dists[i] = dists[i] / diag

    valid = norm_dists[~np.isnan(norm_dists)]
    if len(valid) == 0:
        return np.zeros_like(thresholds)

    return np.array([np.mean(valid <= t) for t in thresholds])


def compute_auc(curve: np.ndarray) -> float:
    """Area Under Curve using trapezoidal rule, normalized to [0, 1]."""
    return float(np.trapz(curve, dx=1.0 / (len(curve) - 1))) if len(curve) > 1 else 0.0


# ============================================================
# 序列级 & 全量评估
# ============================================================

def evaluate_sequence(pred_boxes: np.ndarray, gt_boxes: np.ndarray) -> dict:
    """Evaluate a single sequence with all OPE metrics."""
    success = compute_success_curve(pred_boxes, gt_boxes)
    precision = compute_precision_curve(pred_boxes, gt_boxes)
    norm_prec = compute_normalized_precision_curve(pred_boxes, gt_boxes)

    ious = compute_ious(pred_boxes, gt_boxes)
    valid_ious = ious[~np.isnan(ious)]

    return {
        "success_curve": success,
        "precision_curve": precision,
        "norm_precision_curve": norm_prec,
        "auc": compute_auc(success),
        "precision_at_20": float(precision[20]) if len(precision) > 20 else 0.0,
        "norm_prec_at_20": float(norm_prec[20]) if len(norm_prec) > 20 else 0.0,
        "mean_iou": float(np.mean(valid_ious)) if len(valid_ious) > 0 else 0.0,
        "num_frames": len(pred_boxes),
        "num_valid": int(np.sum(~np.isnan(ious))),
    }


def evaluate_all_sequences(predictions: dict, ground_truths: dict,
                            seq_attributes: dict = None) -> pd.DataFrame:
    """
    Evaluate all sequences and return per-sequence metrics.

    Args:
        predictions: {seq_name: np.ndarray (N, 4)}
        ground_truths: {seq_name: np.ndarray (N, 4)}
        seq_attributes: {seq_name: [attr1, ...]} optional attribute mapping

    Returns:
        DataFrame with per-sequence metrics
    """
    if seq_attributes is None:
        seq_attributes = {}

    records = []
    for seq_name in sorted(predictions.keys()):
        if seq_name not in ground_truths:
            continue
        pred = predictions[seq_name]
        gt = ground_truths[seq_name]
        metrics = evaluate_sequence(pred, gt)
        metrics["sequence"] = seq_name
        metrics["attributes"] = ", ".join(seq_attributes.get(seq_name, []))
        records.append(metrics)

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.set_index("sequence")
    return df


def evaluate_by_attribute(per_seq_df: pd.DataFrame,
                           attributes: dict = None) -> pd.DataFrame:
    """
    Compute mean metrics per attribute.

    Args:
        per_seq_df: DataFrame from evaluate_all_sequences() (index = sequence)
        attributes: {attribute_name: [seq_name, ...]}
                    If None, uses UAV123_ATTRIBUTES for backward compatibility.

    Returns:
        DataFrame: attribute, num_sequences, mean_auc, mean_prec20
    """
    if attributes is None:
        attributes = UAV123_ATTRIBUTES

    records = []
    for attr, seqs in attributes.items():
        present = [s for s in seqs if s in per_seq_df.index]
        if not present:
            continue
        subset = per_seq_df.loc[present]
        records.append({
            "attribute": attr,
            "num_sequences": len(present),
            "mean_auc": round(subset["auc"].mean(), 4),
            "mean_prec20": round(subset["precision_at_20"].mean(), 4),
        })

    return pd.DataFrame(records).sort_values("mean_auc", ascending=False).reset_index(drop=True)


# ============================================================
# 可视化
# ============================================================

def plot_success_curve(curves: dict, title: str = "OPE Success Plot",
                       save_path: str = None):
    """Plot OPE success curves for multiple trackers."""
    thresholds = np.linspace(0, 1, 21)
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, (curve, auc) in sorted(curves.items(), key=lambda x: -x[1][1]):
        color = TRACKER_COLORS_PLT.get(name, None)
        ax.plot(thresholds, curve, label=f"{name} [{auc:.3f}]", linewidth=2, color=color)

    ax.set_xlabel("Overlap Threshold")
    ax.set_ylabel("Success Rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_precision_curve(curves: dict, title: str = "OPE Precision Plot",
                          save_path: str = None):
    """Plot OPE precision curves."""
    thresholds = np.arange(0, 51)
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, (curve, score) in sorted(curves.items(), key=lambda x: -x[1][1]):
        color = TRACKER_COLORS_PLT.get(name, None)
        ax.plot(thresholds, curve, label=f"{name} [{score:.3f}]", linewidth=2, color=color)

    ax.set_xlabel("Location Error Threshold (pixels)")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_attribute_comparison(attr_results: dict, metric: str = "mean_auc",
                               title: str = None, save_path: str = None):
    """Grouped bar chart: per-attribute metric for multiple trackers."""
    all_attrs = set()
    for df in attr_results.values():
        all_attrs.update(df["attribute"].values)
    attrs = sorted(all_attrs)

    fig, ax = plt.subplots(figsize=(14, 7))
    n_trackers = len(attr_results)
    width = 0.8 / n_trackers
    x = np.arange(len(attrs))

    for i, (name, df) in enumerate(sorted(attr_results.items())):
        vals = []
        for a in attrs:
            row = df[df["attribute"] == a]
            vals.append(float(row[metric].iloc[0]) if not row.empty else 0)
        color = TRACKER_COLORS_PLT.get(name, None)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=name, color=color)

    ax.set_xticks(x)
    ax.set_xticklabels(attrs, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or f"Per-Attribute {metric}")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_iou_over_time(ious_dict: dict, seq_name: str, save_path: str = None):
    """Plot per-frame IoU for a sequence, multiple trackers overlaid."""
    fig, ax = plt.subplots(figsize=(14, 4))

    for name, ious in ious_dict.items():
        valid = np.where(~np.isnan(ious))[0]
        color = TRACKER_COLORS_PLT.get(name, None)
        ax.plot(valid, ious[valid], label=name, alpha=0.8, linewidth=1, color=color)

    ax.set_xlabel("Frame")
    ax.set_ylabel("IoU")
    ax.set_title(f"IoU over Time — {seq_name}")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ============================================================
# 帧标注与视频生成
# ============================================================

def draw_sot_frame(frame: np.ndarray, pred_box, gt_box,
                    frame_id: int = None, tracker_name: str = None,
                    pred_color=(0, 255, 0), gt_color=(0, 0, 255)) -> np.ndarray:
    """Draw predicted and GT bounding boxes on a frame."""
    img = frame.copy()

    if gt_box is not None and not np.any(np.isnan(gt_box)):
        x, y, w, h = [int(v) for v in gt_box]
        cv2.rectangle(img, (x, y), (x + w, y + h), gt_color, 2)
        cv2.putText(img, "GT", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, gt_color, 1, cv2.LINE_AA)

    if pred_box is not None and not np.any(np.isnan(pred_box)):
        x, y, w, h = [int(v) for v in pred_box]
        cv2.rectangle(img, (x, y), (x + w, y + h), pred_color, 2)
        label = tracker_name or "Pred"

        if gt_box is not None and not np.any(np.isnan(gt_box)):
            iou = compute_iou_xywh(pred_box, gt_box)
            label += f" IoU:{iou:.2f}"

        cv2.putText(img, label, (x, y + h + 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, pred_color, 1, cv2.LINE_AA)

    if frame_id is not None:
        cv2.putText(img, f"Frame: {frame_id}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    return img


def create_sot_video(frame_paths: list, pred_boxes: np.ndarray, gt_boxes: np.ndarray,
                      output_path: str, fps: int = 30, tracker_name: str = "Tracker") -> str:
    """Create annotated SOT tracking video with pred + GT overlay."""
    if not frame_paths:
        return output_path

    first = cv2.imread(frame_paths[0])
    if first is None:
        return output_path
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    n = min(len(frame_paths), len(pred_boxes), len(gt_boxes))
    for i in tqdm(range(n), desc=f"Writing video ({tracker_name})"):
        frame = cv2.imread(frame_paths[i])
        if frame is None:
            continue
        frame = draw_sot_frame(frame, pred_boxes[i], gt_boxes[i],
                                frame_id=i + 1, tracker_name=tracker_name)
        writer.write(frame)

    writer.release()
    return output_path


def create_sot_comparison_video(frame_paths: list, preds_dict: dict,
                                 gt_boxes: np.ndarray, output_path: str,
                                 fps: int = 30) -> str:
    """Create side-by-side comparison video for multiple trackers (2-column layout)."""
    if not frame_paths or len(preds_dict) < 2:
        return output_path

    trackers = list(preds_dict.keys())[:2]

    first = cv2.imread(frame_paths[0])
    if first is None:
        return output_path
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w * 2, h))

    n = min(len(frame_paths), len(gt_boxes),
            *(len(preds_dict[t]) for t in trackers))

    for i in tqdm(range(n), desc="Writing comparison video"):
        frame = cv2.imread(frame_paths[i])
        if frame is None:
            continue

        panels = []
        for t_name in trackers:
            color = TRACKER_COLORS.get(t_name, (0, 255, 0))
            panel = draw_sot_frame(frame.copy(), preds_dict[t_name][i], gt_boxes[i],
                                    frame_id=i + 1, tracker_name=t_name, pred_color=color)
            panels.append(panel)

        combined = np.hstack(panels)
        writer.write(combined)

    writer.release()
    return output_path


if __name__ == "__main__":
    import sys
    # Demo: VisDrone-SOT
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
        config = load_visdrone_sot_sequences(data_dir)
        print(f"VisDrone-SOT sequences: {len(config)}")
        total_frames = sum(v["num_frames"] for v in config.values())
        print(f"Total frames: {total_frames}")
        for name, info in list(config.items())[:5]:
            print(f"  {name}: {info['num_frames']} frames")
