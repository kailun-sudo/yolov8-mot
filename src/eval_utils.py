"""
目标检测评估辅助工具

提供：
- 按目标尺寸分组评估
- 预测结果可视化 (预测框 vs GT框)
- SAHI 切片推理封装
- 训练日志解析与可视化
"""

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


# COCO-style size thresholds (pixel area)
SIZE_THRESHOLDS = {"small": (0, 32**2), "medium": (32**2, 96**2), "large": (96**2, float("inf"))}

VISDRONE_YOLO_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

# 类别颜色 (BGR for OpenCV)
CLASS_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255),
    (255, 0, 255), (128, 255, 0), (0, 128, 255), (255, 128, 0), (128, 0, 255),
]


# ============================================================
# 训练日志解析
# ============================================================

def parse_training_results(results_csv: str) -> pd.DataFrame:
    """
    解析 ultralytics 训练输出的 results.csv。

    Returns:
        DataFrame with training metrics per epoch
    """
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    return df


def plot_training_curves(results_csv: str, save_path: str = None):
    """绘制训练 loss 和 mAP 曲线。"""
    df = parse_training_results(results_csv)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss curves
    loss_cols = [c for c in df.columns if "loss" in c.lower() and "val" not in c.lower()]
    val_loss_cols = [c for c in df.columns if "loss" in c.lower() and "val" in c.lower()]

    ax = axes[0]
    for col in loss_cols:
        ax.plot(df["epoch"], df[col], label=col)
    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    for col in val_loss_cols:
        ax.plot(df["epoch"], df[col], label=col)
    ax.set_title("Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # mAP curves
    ax = axes[2]
    map_cols = [c for c in df.columns if "map" in c.lower() or "mAP" in c]
    for col in map_cols:
        ax.plot(df["epoch"], df[col], label=col, linewidth=2)
    ax.set_title("mAP Metrics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ============================================================
# 按尺寸分组评估
# ============================================================

def classify_box_size(box_area_pixels: float) -> str:
    """将 bbox 面积分为 small/medium/large (COCO标准)。"""
    for name, (lo, hi) in SIZE_THRESHOLDS.items():
        if lo <= box_area_pixels < hi:
            return name
    return "large"


def load_yolo_labels(label_dir: str, img_dir: str) -> pd.DataFrame:
    """
    加载 YOLO 格式标注，转回像素坐标并添加尺寸分类。

    Returns:
        DataFrame: image, class_id, x_center, y_center, w, h (pixels), area, size_class
    """
    label_dir = Path(label_dir)
    img_dir = Path(img_dir)
    records = []

    for label_file in sorted(label_dir.glob("*.txt")):
        stem = label_file.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{stem}.png"
        if not img_path.exists():
            continue

        img = Image.open(img_path)
        iw, ih = img.size

        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, w, h = [float(x) for x in parts[1:]]
                w_px = w * iw
                h_px = h * ih
                area = w_px * h_px
                records.append({
                    "image": stem,
                    "class_id": cls_id,
                    "class_name": VISDRONE_YOLO_NAMES[cls_id] if cls_id < len(VISDRONE_YOLO_NAMES) else "unknown",
                    "xc_px": xc * iw,
                    "yc_px": yc * ih,
                    "w_px": w_px,
                    "h_px": h_px,
                    "area": area,
                    "size_class": classify_box_size(area),
                })

    return pd.DataFrame(records)


def size_group_stats(gt_df: pd.DataFrame) -> pd.DataFrame:
    """按尺寸分组统计目标数量。"""
    return gt_df.groupby("size_class").agg(
        count=("area", "count"),
        mean_area=("area", "mean"),
        median_area=("area", "median"),
    ).reindex(["small", "medium", "large"])


def analyze_detection_by_size(pred_results, gt_label_dir: str, img_dir: str):
    """
    按目标尺寸分析检测性能。

    Args:
        pred_results: ultralytics Results list (from model.predict or model.val)
        gt_label_dir: GT YOLO labels directory
        img_dir: image directory

    Returns:
        dict with per-size detection counts and miss rates
    """
    gt_df = load_yolo_labels(gt_label_dir, img_dir)
    size_stats = gt_df.groupby("size_class").size().reindex(["small", "medium", "large"], fill_value=0)

    print("\n=== GT Distribution by Size ===")
    for size, count in size_stats.items():
        pct = count / len(gt_df) * 100 if len(gt_df) > 0 else 0
        print(f"  {size:8s}: {count:>6d} ({pct:.1f}%)")

    return {"gt_size_distribution": size_stats, "gt_df": gt_df}


# ============================================================
# 预测可视化
# ============================================================

def draw_boxes_on_image(
    img_path: str,
    boxes: list,
    labels: list = None,
    confidences: list = None,
    color=(0, 255, 0),
    thickness=2,
    use_class_colors=False,
) -> np.ndarray:
    """
    在图片上绘制边界框。

    Args:
        img_path: 图片路径
        boxes: list of [x1, y1, x2, y2] (xyxy format, pixels)
        labels: list of class names
        confidences: list of confidence scores
        color: default BGR color
        thickness: line thickness
        use_class_colors: use per-class colors

    Returns:
        BGR image with boxes drawn
    """
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")

    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        c = color
        if use_class_colors and labels:
            cls_idx = VISDRONE_YOLO_NAMES.index(labels[i]) if labels[i] in VISDRONE_YOLO_NAMES else 0
            c = CLASS_COLORS[cls_idx % len(CLASS_COLORS)]

        cv2.rectangle(img, (x1, y1), (x2, y2), c, thickness)

        if labels or confidences:
            text_parts = []
            if labels:
                text_parts.append(labels[i])
            if confidences:
                text_parts.append(f"{confidences[i]:.2f}")
            text = " ".join(text_parts)
            font_scale = 0.5
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), c, -1)
            cv2.putText(img, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return img


def visualize_predictions_vs_gt(
    img_path: str,
    pred_boxes, pred_labels, pred_confs,
    gt_boxes, gt_labels,
    figsize=(16, 8),
):
    """并排显示预测结果和 GT。"""
    pred_img = draw_boxes_on_image(
        img_path, pred_boxes, pred_labels, pred_confs,
        use_class_colors=True, thickness=2,
    )
    gt_img = draw_boxes_on_image(
        img_path, gt_boxes, gt_labels,
        use_class_colors=True, thickness=2,
    )

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    axes[0].imshow(cv2.cvtColor(pred_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Predictions ({len(pred_boxes)} boxes)")
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"Ground Truth ({len(gt_boxes)} boxes)")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show()


def yolo_label_to_xyxy(label_path: str, img_w: int, img_h: int) -> tuple:
    """
    读取 YOLO 标注文件，转为 xyxy 像素坐标。

    Returns:
        (boxes_xyxy, class_names)
    """
    boxes = []
    names = []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            xc, yc, w, h = [float(x) for x in parts[1:]]
            x1 = (xc - w / 2) * img_w
            y1 = (yc - h / 2) * img_h
            x2 = (xc + w / 2) * img_w
            y2 = (yc + h / 2) * img_h
            boxes.append([x1, y1, x2, y2])
            names.append(VISDRONE_YOLO_NAMES[cls_id] if cls_id < len(VISDRONE_YOLO_NAMES) else f"cls{cls_id}")
    return boxes, names


# ============================================================
# SAHI 推理封装
# ============================================================

def run_sahi_inference(
    model_path: str,
    image_path: str,
    slice_height: int = 320,
    slice_width: int = 320,
    overlap_ratio: float = 0.2,
    conf_threshold: float = 0.25,
):
    """
    使用 SAHI 对单张图片进行切片推理。

    Returns:
        sahi prediction result object
    """
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=model_path,
        confidence_threshold=conf_threshold,
        device="cpu",
    )

    result = get_sliced_prediction(
        image_path,
        detection_model,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
    )
    return result


def sahi_result_to_boxes(result) -> tuple:
    """从 SAHI 结果中提取 boxes, labels, confidences。"""
    boxes = []
    labels = []
    confs = []
    for pred in result.object_prediction_list:
        bbox = pred.bbox
        boxes.append([bbox.minx, bbox.miny, bbox.maxx, bbox.maxy])
        labels.append(pred.category.name)
        confs.append(pred.score.value)
    return boxes, labels, confs


# ============================================================
# 按类别 AP 可视化
# ============================================================

def plot_per_class_ap(results, class_names: list = None, save_path: str = None):
    """
    绘制每类 AP 柱状图。

    Args:
        results: ultralytics validation results (model.val() 返回值)
        class_names: 类别名列表
        save_path: 保存路径
    """
    if class_names is None:
        class_names = VISDRONE_YOLO_NAMES

    ap50 = results.box.ap50  # shape (nc,)
    ap = results.box.ap  # mAP50-95 per class

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # AP@50
    ax = axes[0]
    bars = ax.barh(range(len(class_names)), ap50, color="steelblue")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("AP@50")
    ax.set_title("Per-Class AP@50")
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, ap50):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    # AP@50-95
    ax = axes[1]
    bars = ax.barh(range(len(class_names)), ap, color="coral")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    ax.set_xlabel("AP@50:95")
    ax.set_title("Per-Class AP@50:95")
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, ap):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_size_analysis(gt_df: pd.DataFrame, save_path: str = None):
    """绘制 GT 目标按尺寸分布的分析图。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 尺寸分布饼图
    size_counts = gt_df["size_class"].value_counts().reindex(["small", "medium", "large"], fill_value=0)
    axes[0].pie(size_counts.values, labels=size_counts.index, autopct="%1.1f%%",
                colors=["#ff9999", "#66b3ff", "#99ff99"])
    axes[0].set_title("Object Size Distribution")

    # 各类别的尺寸分布
    cross = pd.crosstab(gt_df["class_name"], gt_df["size_class"])
    cross = cross.reindex(columns=["small", "medium", "large"], fill_value=0)
    cross.plot(kind="barh", stacked=True, ax=axes[1], color=["#ff9999", "#66b3ff", "#99ff99"])
    axes[1].set_title("Size Distribution per Class")
    axes[1].set_xlabel("Count")
    axes[1].legend(title="Size")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
