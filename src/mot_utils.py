"""
VisDrone-MOT 多目标跟踪评估工具

VisDrone-MOT annotation format (per line):
    <frame_id>,<target_id>,<bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,
    <score>,<object_category>,<truncation>,<occlusion>

Categories: same as VisDrone-DET (1-10 valid, 0=ignored, 11=others)

Provides:
- MOT annotation parsing (per-sequence GT)
- Tracking result formatting (ultralytics → MOTChallenge)
- MOT metric computation via py-motmetrics (MOTA, MOTP, IDF1, ID switches, etc.)
- Per-category tracking evaluation
- Track trajectory visualization
- ID switch detection and visualization
"""

import os
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# VisDrone category mapping (reuse from data_analysis.py)
VISDRONE_CATEGORIES = {
    0: "ignored", 1: "pedestrian", 2: "people", 3: "bicycle", 4: "car",
    5: "van", 6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus",
    10: "motor", 11: "others",
}

# YOLO class index → VisDrone category (YOLO cls 0 = VisDrone cat 1, etc.)
YOLO_TO_VISDRONE = {i: i + 1 for i in range(10)}
VISDRONE_TO_YOLO = {v: k for k, v in YOLO_TO_VISDRONE.items()}

YOLO_CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

# Colors for track visualization (BGR)
TRACK_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (128, 255, 0), (0, 128, 255), (255, 128, 0), (128, 0, 255),
    (255, 128, 128), (128, 255, 128), (128, 128, 255), (200, 200, 0), (0, 200, 200),
    (200, 0, 200), (100, 200, 100), (200, 100, 100), (100, 100, 200), (150, 150, 0),
]


# ============================================================
# MOT Annotation Parsing
# ============================================================

def parse_mot_annotation(anno_path: str) -> pd.DataFrame:
    """
    Parse a VisDrone-MOT annotation file for one sequence.

    Returns:
        DataFrame with columns: frame_id, target_id, bbox_left, bbox_top,
        bbox_width, bbox_height, score, category, truncation, occlusion
    """
    records = []
    with open(anno_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 10:
                continue
            records.append({
                "frame_id": int(parts[0]),
                "target_id": int(parts[1]),
                "bbox_left": int(float(parts[2])),
                "bbox_top": int(float(parts[3])),
                "bbox_width": int(float(parts[4])),
                "bbox_height": int(float(parts[5])),
                "score": int(float(parts[6])),
                "category": int(float(parts[7])),
                "truncation": int(float(parts[8])),
                "occlusion": int(float(parts[9])),
            })
    df = pd.DataFrame(records)
    if not df.empty:
        df["category_name"] = df["category"].map(VISDRONE_CATEGORIES)
        df["bbox_area"] = df["bbox_width"] * df["bbox_height"]
    return df


def load_mot_split(data_dir: str, split: str = "train") -> dict:
    """
    Load all MOT annotations for a split.

    Args:
        data_dir: Path containing VisDrone2019-MOT-{split}/
        split: 'train', 'val', or 'test-dev'

    Returns:
        dict: {sequence_name: DataFrame}
    """
    split_dir = Path(data_dir) / f"VisDrone2019-MOT-{split}"
    anno_dir = split_dir / "annotations"

    if not anno_dir.exists():
        raise FileNotFoundError(f"Annotation directory not found: {anno_dir}")

    sequences = {}
    for anno_file in sorted(anno_dir.glob("*.txt")):
        seq_name = anno_file.stem
        df = parse_mot_annotation(str(anno_file))
        if not df.empty:
            sequences[seq_name] = df

    return sequences


def get_sequence_info(data_dir: str, split: str = "train") -> pd.DataFrame:
    """
    Get summary statistics for each sequence in a MOT split.

    Returns:
        DataFrame with columns: sequence, num_frames, num_tracks, num_objects,
        avg_track_length, categories
    """
    sequences = load_mot_split(data_dir, split)
    records = []

    for seq_name, df in sequences.items():
        valid = df[~df["category"].isin([0, 11])]
        num_frames = df["frame_id"].nunique()
        num_tracks = valid["target_id"].nunique()
        num_objects = len(valid)
        avg_track_len = valid.groupby("target_id").size().mean() if num_tracks > 0 else 0
        categories = valid["category_name"].unique().tolist()

        records.append({
            "sequence": seq_name,
            "num_frames": num_frames,
            "num_tracks": num_tracks,
            "num_objects": num_objects,
            "avg_track_length": round(avg_track_len, 1),
            "categories": ", ".join(sorted(categories)),
        })

    return pd.DataFrame(records).sort_values("sequence").reset_index(drop=True)


def get_sequence_frames(data_dir: str, split: str, seq_name: str) -> list:
    """Get sorted list of frame image paths for a sequence."""
    seq_dir = Path(data_dir) / f"VisDrone2019-MOT-{split}" / "sequences" / seq_name
    if not seq_dir.exists():
        raise FileNotFoundError(f"Sequence directory not found: {seq_dir}")
    frames = sorted(seq_dir.glob("*.jpg"))
    if not frames:
        frames = sorted(seq_dir.glob("*.png"))
    return frames


# ============================================================
# Tracking Result Extraction
# ============================================================

def extract_tracking_results(results_list: list) -> pd.DataFrame:
    """
    Extract tracking results from ultralytics model.track() output.

    Args:
        results_list: list of ultralytics Results objects from model.track()

    Returns:
        DataFrame with columns: frame_id, track_id, bbox_left, bbox_top,
        bbox_width, bbox_height, confidence, class_id, class_name
    """
    records = []
    for frame_idx, result in enumerate(results_list):
        frame_id = frame_idx + 1
        if result.boxes is None or len(result.boxes) == 0:
            continue

        boxes = result.boxes
        has_ids = boxes.id is not None

        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            w, h = x2 - x1, y2 - y1
            conf = float(boxes.conf[i].cpu())
            cls_id = int(boxes.cls[i].cpu())
            track_id = int(boxes.id[i].cpu()) if has_ids else -1

            records.append({
                "frame_id": frame_id,
                "track_id": track_id,
                "bbox_left": round(x1),
                "bbox_top": round(y1),
                "bbox_width": round(w),
                "bbox_height": round(h),
                "confidence": round(conf, 4),
                "class_id": cls_id,
                "class_name": YOLO_CLASS_NAMES[cls_id] if cls_id < len(YOLO_CLASS_NAMES) else f"cls{cls_id}",
            })

    return pd.DataFrame(records)


def tracking_results_to_motchallenge(track_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert tracking results to MOTChallenge format for evaluation.

    MOTChallenge format: frame, id, bb_left, bb_top, bb_width, bb_height, conf, x, y, z
    """
    mot = pd.DataFrame({
        "frame": track_df["frame_id"],
        "id": track_df["track_id"],
        "bb_left": track_df["bbox_left"],
        "bb_top": track_df["bbox_top"],
        "bb_width": track_df["bbox_width"],
        "bb_height": track_df["bbox_height"],
        "conf": track_df["confidence"],
        "x": -1,
        "y": -1,
        "z": -1,
    })
    return mot


# ============================================================
# MOT Metric Computation (py-motmetrics)
# ============================================================

def compute_mot_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame,
                        iou_threshold: float = 0.5) -> pd.DataFrame:
    """
    Compute MOT metrics using py-motmetrics.

    Args:
        gt_df: Ground truth DataFrame with frame_id, target_id, bbox_left/top/width/height, category
        pred_df: Prediction DataFrame with frame_id, track_id, bbox_left/top/width/height
        iou_threshold: IoU threshold for matching (default 0.5)

    Returns:
        DataFrame with MOT metrics (MOTA, MOTP, IDF1, etc.)
    """
    import motmetrics as mm

    # Filter GT: only valid categories (1-10), score != 0 (score=0 means ignored in MOT)
    gt_valid = gt_df[
        (~gt_df["category"].isin([0, 11])) &
        (gt_df["score"] != 0)
    ].copy()

    acc = mm.MOTAccumulator(auto_id=True)

    all_frames = sorted(set(gt_valid["frame_id"].unique()) | set(pred_df["frame_id"].unique()))

    for fid in all_frames:
        gt_frame = gt_valid[gt_valid["frame_id"] == fid]
        pred_frame = pred_df[pred_df["frame_id"] == fid]

        gt_ids = gt_frame["target_id"].values.tolist()
        pred_ids = pred_frame["track_id"].values.tolist()

        if len(gt_ids) == 0 and len(pred_ids) == 0:
            continue

        # Compute IoU distance matrix
        gt_boxes = gt_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values
        pred_boxes = pred_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values

        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            distances = mm.distances.iou_matrix(
                gt_boxes, pred_boxes, max_iou=1 - iou_threshold
            )
        elif len(gt_boxes) == 0:
            distances = np.empty((0, len(pred_boxes)))
        else:
            distances = np.empty((len(gt_boxes), 0))

        acc.update(gt_ids, pred_ids, distances)

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "mota", "motp", "idf1",
            "num_switches", "num_false_positives", "num_misses",
            "mostly_tracked", "mostly_lost", "partially_tracked",
            "num_objects", "num_predictions",
            "num_unique_objects", "num_detections",
            "precision", "recall",
        ],
        name="Overall",
    )
    return summary


def compute_per_category_metrics(gt_df: pd.DataFrame, pred_df: pd.DataFrame,
                                  iou_threshold: float = 0.5) -> pd.DataFrame:
    """
    Compute MOT metrics per object category.

    Args:
        gt_df: GT with category column
        pred_df: Predictions with class_id column

    Returns:
        DataFrame with per-category MOT metrics
    """
    import motmetrics as mm

    results = []
    gt_valid = gt_df[~gt_df["category"].isin([0, 11])].copy()

    for cat_id in range(1, 11):
        cat_name = VISDRONE_CATEGORIES[cat_id]
        yolo_cls = cat_id - 1

        gt_cat = gt_valid[gt_valid["category"] == cat_id]
        pred_cat = pred_df[pred_df["class_id"] == yolo_cls]

        if len(gt_cat) == 0:
            continue

        acc = mm.MOTAccumulator(auto_id=True)
        all_frames = sorted(set(gt_cat["frame_id"].unique()) | set(pred_cat["frame_id"].unique()))

        for fid in all_frames:
            gt_frame = gt_cat[gt_cat["frame_id"] == fid]
            pred_frame = pred_cat[pred_cat["frame_id"] == fid]

            gt_ids = gt_frame["target_id"].values.tolist()
            pred_ids = pred_frame["track_id"].values.tolist()

            if len(gt_ids) == 0 and len(pred_ids) == 0:
                continue

            gt_boxes = gt_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values
            pred_boxes = pred_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values

            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                distances = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=1 - iou_threshold)
            elif len(gt_boxes) == 0:
                distances = np.empty((0, len(pred_boxes)))
            else:
                distances = np.empty((len(gt_boxes), 0))

            acc.update(gt_ids, pred_ids, distances)

        mh = mm.metrics.create()
        summary = mh.compute(
            acc,
            metrics=["mota", "motp", "idf1", "num_switches", "mostly_tracked", "mostly_lost",
                      "num_objects", "precision", "recall"],
            name=cat_name,
        )
        results.append(summary)

    if results:
        return pd.concat(results)
    return pd.DataFrame()


def compute_multi_sequence_metrics(gt_sequences: dict, pred_sequences: dict,
                                    iou_threshold: float = 0.5) -> tuple:
    """
    Compute MOT metrics across multiple sequences.

    Args:
        gt_sequences: {seq_name: gt_DataFrame}
        pred_sequences: {seq_name: pred_DataFrame}
        iou_threshold: IoU threshold

    Returns:
        (per_sequence_summary, overall_summary) DataFrames
    """
    import motmetrics as mm

    accs = []
    names = []

    for seq_name in sorted(gt_sequences.keys()):
        gt_df = gt_sequences[seq_name]
        pred_df = pred_sequences.get(seq_name, pd.DataFrame())

        gt_valid = gt_df[
            (~gt_df["category"].isin([0, 11])) &
            (gt_df["score"] != 0)
        ].copy()

        acc = mm.MOTAccumulator(auto_id=True)
        all_frames = sorted(
            set(gt_valid["frame_id"].unique()) |
            (set(pred_df["frame_id"].unique()) if not pred_df.empty else set())
        )

        for fid in all_frames:
            gt_frame = gt_valid[gt_valid["frame_id"] == fid]
            pred_frame = pred_df[pred_df["frame_id"] == fid] if not pred_df.empty else pd.DataFrame()

            gt_ids = gt_frame["target_id"].values.tolist()
            pred_ids = pred_frame["track_id"].values.tolist() if not pred_frame.empty else []

            if len(gt_ids) == 0 and len(pred_ids) == 0:
                continue

            gt_boxes = gt_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values
            pred_boxes = pred_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values if not pred_frame.empty else np.empty((0, 4))

            if len(gt_boxes) > 0 and len(pred_boxes) > 0:
                distances = mm.distances.iou_matrix(gt_boxes, pred_boxes, max_iou=1 - iou_threshold)
            elif len(gt_boxes) == 0:
                distances = np.empty((0, len(pred_boxes)))
            else:
                distances = np.empty((len(gt_boxes), 0))

            acc.update(gt_ids, pred_ids, distances)

        accs.append(acc)
        names.append(seq_name)

    mh = mm.metrics.create()
    metrics_list = [
        "mota", "motp", "idf1", "num_switches",
        "num_false_positives", "num_misses",
        "mostly_tracked", "mostly_lost",
        "num_objects", "precision", "recall",
    ]

    per_seq = mh.compute_many(accs, metrics=metrics_list, names=names, generate_overall=True)
    return per_seq


# ============================================================
# Track Analysis
# ============================================================

def analyze_tracks(pred_df: pd.DataFrame) -> dict:
    """
    Analyze tracking results: track lengths, class distribution, etc.

    Returns:
        dict with analysis results
    """
    if pred_df.empty or "track_id" not in pred_df.columns:
        return {}

    valid = pred_df[pred_df["track_id"] > 0]
    if valid.empty:
        return {}

    track_lengths = valid.groupby("track_id").size()
    track_classes = valid.groupby("track_id")["class_name"].first()

    return {
        "num_tracks": valid["track_id"].nunique(),
        "total_detections": len(valid),
        "track_length_stats": {
            "mean": round(track_lengths.mean(), 1),
            "median": round(track_lengths.median(), 1),
            "min": int(track_lengths.min()),
            "max": int(track_lengths.max()),
            "std": round(track_lengths.std(), 1),
        },
        "track_lengths": track_lengths,
        "track_classes": track_classes,
        "class_track_counts": track_classes.value_counts().to_dict(),
    }


def detect_id_switches(gt_df: pd.DataFrame, pred_df: pd.DataFrame,
                        iou_threshold: float = 0.5) -> list:
    """
    Detect frames where ID switches occur by tracking GT-to-prediction mapping.

    Returns:
        List of dicts with frame_id, gt_id, old_pred_id, new_pred_id info
    """
    gt_valid = gt_df[~gt_df["category"].isin([0, 11])].copy()
    gt_to_pred = {}  # gt_id → last matched pred_id
    switches = []

    for fid in sorted(gt_valid["frame_id"].unique()):
        gt_frame = gt_valid[gt_valid["frame_id"] == fid]
        pred_frame = pred_df[pred_df["frame_id"] == fid]

        if pred_frame.empty:
            continue

        gt_boxes = gt_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values
        pred_boxes = pred_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values

        # Compute IoU
        for gi, gt_row in enumerate(gt_frame.itertuples()):
            gt_box = gt_boxes[gi]
            best_iou = 0
            best_pred_id = -1

            for pi, pred_row in enumerate(pred_frame.itertuples()):
                pred_box = pred_boxes[pi]
                iou = _compute_iou_xywh(gt_box, pred_box)
                if iou > best_iou:
                    best_iou = iou
                    best_pred_id = pred_row.track_id

            if best_iou >= iou_threshold and best_pred_id > 0:
                gt_id = gt_row.target_id
                if gt_id in gt_to_pred and gt_to_pred[gt_id] != best_pred_id:
                    switches.append({
                        "frame_id": fid,
                        "gt_id": gt_id,
                        "old_pred_id": gt_to_pred[gt_id],
                        "new_pred_id": best_pred_id,
                    })
                gt_to_pred[gt_id] = best_pred_id

    return switches


def _compute_iou_xywh(box1, box2):
    """Compute IoU between two boxes in [x, y, w, h] format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[0] + box1[2], box2[0] + box2[2])
    y2 = min(box1[1] + box1[3], box2[1] + box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0


def analyze_occlusion_tracking(gt_df: pd.DataFrame, pred_df: pd.DataFrame,
                                iou_threshold: float = 0.5) -> pd.DataFrame:
    """
    Analyze tracking performance under different occlusion levels.

    Returns:
        DataFrame with detection rates per occlusion level
    """
    gt_valid = gt_df[~gt_df["category"].isin([0, 11])].copy()
    results = []

    for occ_level, occ_name in [(0, "no_occlusion"), (1, "partial_occlusion"), (2, "heavy_occlusion")]:
        gt_occ = gt_valid[gt_valid["occlusion"] == occ_level]
        if gt_occ.empty:
            continue

        matched = 0
        total = len(gt_occ)

        for fid in gt_occ["frame_id"].unique():
            gt_frame = gt_occ[gt_occ["frame_id"] == fid]
            pred_frame = pred_df[pred_df["frame_id"] == fid]

            if pred_frame.empty:
                continue

            gt_boxes = gt_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values
            pred_boxes = pred_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values

            for gt_box in gt_boxes:
                for pred_box in pred_boxes:
                    if _compute_iou_xywh(gt_box, pred_box) >= iou_threshold:
                        matched += 1
                        break

        results.append({
            "occlusion": occ_name,
            "gt_count": total,
            "matched": matched,
            "detection_rate": round(matched / total, 4) if total > 0 else 0,
        })

    return pd.DataFrame(results)


def analyze_size_tracking(gt_df: pd.DataFrame, pred_df: pd.DataFrame,
                           iou_threshold: float = 0.5) -> pd.DataFrame:
    """
    Analyze tracking performance by target size (small/medium/large).
    """
    gt_valid = gt_df[~gt_df["category"].isin([0, 11])].copy()
    gt_valid["size_class"] = pd.cut(
        gt_valid["bbox_area"],
        bins=[0, 32**2, 96**2, float("inf")],
        labels=["small", "medium", "large"],
    )

    results = []
    for size in ["small", "medium", "large"]:
        gt_size = gt_valid[gt_valid["size_class"] == size]
        if gt_size.empty:
            continue

        matched = 0
        total = len(gt_size)

        for fid in gt_size["frame_id"].unique():
            gt_frame = gt_size[gt_size["frame_id"] == fid]
            pred_frame = pred_df[pred_df["frame_id"] == fid]

            if pred_frame.empty:
                continue

            gt_boxes = gt_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values
            pred_boxes = pred_frame[["bbox_left", "bbox_top", "bbox_width", "bbox_height"]].values

            for gt_box in gt_boxes:
                for pred_box in pred_boxes:
                    if _compute_iou_xywh(gt_box, pred_box) >= iou_threshold:
                        matched += 1
                        break

        results.append({
            "size_class": size,
            "gt_count": total,
            "matched": matched,
            "detection_rate": round(matched / total, 4) if total > 0 else 0,
        })

    return pd.DataFrame(results)


# ============================================================
# Visualization
# ============================================================

def draw_tracks_on_frame(frame: np.ndarray, frame_df: pd.DataFrame,
                          thickness: int = 2) -> np.ndarray:
    """
    Draw tracked bounding boxes on a single frame.

    Args:
        frame: BGR image (numpy array)
        frame_df: DataFrame rows for this frame (track_id, bbox_left/top/width/height, class_name, confidence)
        thickness: line thickness

    Returns:
        Annotated BGR image
    """
    img = frame.copy()
    for _, row in frame_df.iterrows():
        x1 = int(row["bbox_left"])
        y1 = int(row["bbox_top"])
        x2 = x1 + int(row["bbox_width"])
        y2 = y1 + int(row["bbox_height"])
        tid = int(row["track_id"])
        color = TRACK_COLORS[tid % len(TRACK_COLORS)]

        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        label = f"ID:{tid}"
        if "class_name" in row:
            label = f"{row['class_name']} {label}"
        if "confidence" in row:
            label += f" {row['confidence']:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return img


def draw_trajectories(frame: np.ndarray, track_df: pd.DataFrame,
                       max_frames: int = 30) -> np.ndarray:
    """
    Draw track trajectories (past positions) on a frame.

    Args:
        frame: BGR image
        track_df: Full tracking DataFrame (all frames up to current)
        max_frames: how many past frames of trajectory to show

    Returns:
        Annotated BGR image
    """
    img = frame.copy()
    if track_df.empty:
        return img

    current_frame = track_df["frame_id"].max()
    recent = track_df[track_df["frame_id"] >= current_frame - max_frames]

    for tid in recent["track_id"].unique():
        if tid <= 0:
            continue
        track = recent[recent["track_id"] == tid].sort_values("frame_id")
        color = TRACK_COLORS[int(tid) % len(TRACK_COLORS)]

        centers = []
        for _, row in track.iterrows():
            cx = int(row["bbox_left"] + row["bbox_width"] / 2)
            cy = int(row["bbox_top"] + row["bbox_height"] / 2)
            centers.append((cx, cy))

        for i in range(1, len(centers)):
            alpha = i / len(centers)
            thick = max(1, int(2 * alpha))
            cv2.line(img, centers[i - 1], centers[i], color, thick)

        if centers:
            cv2.circle(img, centers[-1], 4, color, -1)

    return img


def create_tracking_video(frame_paths: list, track_df: pd.DataFrame,
                           output_path: str, fps: int = 30,
                           show_trajectory: bool = True,
                           max_trajectory_frames: int = 30) -> str:
    """
    Create annotated tracking video.

    Args:
        frame_paths: sorted list of frame image paths
        track_df: tracking results DataFrame
        output_path: output video file path
        fps: video FPS
        show_trajectory: whether to draw trajectories
        max_trajectory_frames: trajectory history length

    Returns:
        output video path
    """
    if not frame_paths:
        return output_path

    first = cv2.imread(str(frame_paths[0]))
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame_idx, frame_path in enumerate(tqdm(frame_paths, desc="Writing video")):
        frame = cv2.imread(str(frame_path))
        fid = frame_idx + 1

        frame_data = track_df[track_df["frame_id"] == fid]
        frame = draw_tracks_on_frame(frame, frame_data)

        if show_trajectory:
            past_data = track_df[
                (track_df["frame_id"] <= fid) &
                (track_df["frame_id"] >= fid - max_trajectory_frames)
            ]
            frame = draw_trajectories(frame, past_data, max_trajectory_frames)

        # Add frame counter
        cv2.putText(frame, f"Frame: {fid}/{len(frame_paths)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        writer.write(frame)

    writer.release()
    return output_path


def create_comparison_video(frame_paths: list,
                             track_df_1: pd.DataFrame, label_1: str,
                             track_df_2: pd.DataFrame, label_2: str,
                             output_path: str, fps: int = 30) -> str:
    """
    Create side-by-side comparison video for two trackers.

    Args:
        frame_paths: sorted list of frame image paths
        track_df_1/2: tracking results for tracker 1/2
        label_1/2: tracker names
        output_path: output video path
        fps: video FPS

    Returns:
        output video path
    """
    if not frame_paths:
        return output_path

    first = cv2.imread(str(frame_paths[0]))
    h, w = first.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w * 2, h))

    for frame_idx, frame_path in enumerate(tqdm(frame_paths, desc="Writing comparison video")):
        frame = cv2.imread(str(frame_path))
        fid = frame_idx + 1

        frame1 = draw_tracks_on_frame(frame.copy(), track_df_1[track_df_1["frame_id"] == fid])
        frame2 = draw_tracks_on_frame(frame.copy(), track_df_2[track_df_2["frame_id"] == fid])

        cv2.putText(frame1, label_1, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame2, label_2, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        combined = np.hstack([frame1, frame2])
        writer.write(combined)

    writer.release()
    return output_path


def plot_track_length_distribution(track_analysis: dict, title: str = "Track Length Distribution"):
    """Plot histogram of track lengths."""
    import matplotlib.pyplot as plt

    lengths = track_analysis["track_lengths"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(lengths, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    axes[0].set_xlabel("Track Length (frames)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"{title}\n(mean={lengths.mean():.1f}, median={lengths.median():.1f})")
    axes[0].axvline(lengths.mean(), color="red", linestyle="--", label=f"Mean: {lengths.mean():.1f}")
    axes[0].axvline(lengths.median(), color="orange", linestyle="--", label=f"Median: {lengths.median():.1f}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Track counts per class
    class_counts = track_analysis["class_track_counts"]
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    axes[1].barh(classes, counts, color="coral")
    axes[1].set_xlabel("Number of Tracks")
    axes[1].set_title("Tracks per Class")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_mot_comparison(metrics_bytetrack: pd.DataFrame, metrics_botsort: pd.DataFrame):
    """Plot side-by-side comparison of MOT metrics for two trackers."""
    import matplotlib.pyplot as plt

    key_metrics = ["mota", "motp", "idf1", "precision", "recall"]
    available = [m for m in key_metrics if m in metrics_bytetrack.columns and m in metrics_botsort.columns]

    bt_vals = [float(metrics_bytetrack[m].iloc[0]) for m in available]
    bs_vals = [float(metrics_botsort[m].iloc[0]) for m in available]

    x = np.arange(len(available))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, bt_vals, width, label="ByteTrack", color="steelblue")
    bars2 = ax.bar(x + width / 2, bs_vals, width, label="BoT-SORT", color="coral")

    ax.set_ylabel("Score")
    ax.set_title("ByteTrack vs BoT-SORT: MOT Metrics Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in available])
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.3f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/VisDrone"
    print("Loading VisDrone-MOT sequence info...")
    for split in ["train", "val"]:
        try:
            info = get_sequence_info(data_dir, split)
            print(f"\n--- {split} split ---")
            print(f"  Sequences: {len(info)}")
            print(f"  Total frames: {info['num_frames'].sum()}")
            print(f"  Total tracks: {info['num_tracks'].sum()}")
            print(info.to_string(index=False))
        except FileNotFoundError:
            print(f"  {split} split not found, skipping.")
