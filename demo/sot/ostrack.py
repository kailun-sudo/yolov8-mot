# ============================================================
# OSTrack + Mac Camera (MPS) + Lost-target stop + Reselect
# Press 's' to select ROI
# Press 'q' to quit
# ============================================================

import sys
from pathlib import Path

import cv2
import torch
import numpy as np
from torchvision import transforms as T

# ------------------------------------------------------------
# 1. 路径配置：默认使用仓库内的相对路径
# ------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
OSTRACK_DIR = REPO_ROOT / "third_party" / "OSTrack"
OSTRACK_CKPT = REPO_ROOT / "demo" / "sot" / "OSTrack_ep0300.pth.tar"
MAE_CKPT = OSTRACK_DIR / "pretrained_models" / "mae_pretrain_vit_base.pth"

assert OSTRACK_DIR.exists(), (
    f"OSTrack repo not found: {OSTRACK_DIR}. Clone the upstream OSTrack repo into "
    f"{REPO_ROOT / 'third_party' / 'OSTrack'} first."
)
assert (OSTRACK_DIR / "lib").exists(), f"lib folder not found: {OSTRACK_DIR / 'lib'}"
assert OSTRACK_CKPT.exists(), f"Checkpoint not found: {OSTRACK_CKPT}. Download it from the shared Google Drive folder."
assert MAE_CKPT.exists(), f"MAE backbone not found: {MAE_CKPT}. Download it from the shared Google Drive folder."

sys.path.insert(0, str(OSTRACK_DIR))
sys.path.insert(0, str(OSTRACK_DIR / "lib"))

# ------------------------------------------------------------
# 2. 设备：MPS 优先
# ------------------------------------------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)

# ------------------------------------------------------------
# 3. 加载 OSTrack
# ------------------------------------------------------------
from lib.models.ostrack import build_ostrack
from lib.config.ostrack.config import cfg, update_config_from_file

config_path = OSTRACK_DIR / "experiments" / "ostrack" / "vitb_256_mae_ce_32x4_ep300.yaml"
assert config_path.exists(), f"Config not found: {config_path}"

update_config_from_file(str(config_path))
ostrack_model = build_ostrack(cfg)

ckpt = torch.load(str(OSTRACK_CKPT), map_location="cpu")
if isinstance(ckpt, dict):
    if "net" in ckpt:
        ostrack_model.load_state_dict(ckpt["net"], strict=False)
        print('Loaded from ckpt["net"]')
    elif "model" in ckpt:
        ostrack_model.load_state_dict(ckpt["model"], strict=False)
        print('Loaded from ckpt["model"]')
    elif "state_dict" in ckpt:
        ostrack_model.load_state_dict(ckpt["state_dict"], strict=False)
        print('Loaded from ckpt["state_dict"]')
    else:
        ostrack_model.load_state_dict(ckpt, strict=False)
        print("Loaded directly from checkpoint")
else:
    raise TypeError("Unsupported checkpoint format")

ostrack_model = ostrack_model.float().to(device).eval()
print("OSTrack loaded.")

# ------------------------------------------------------------
# 4. 安全版 Tracker
# ------------------------------------------------------------
class SafeOSTrackCamera:
    def __init__(self, model, device):
        self.model = model
        self.device = device

        self.template_sz = 128
        self.search_sz = 256
        self.template_factor = 2.0
        self.search_factor = 4.0

        self.transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

        self.state = None
        self.template = None
        self.initialized = False
        self.prev_area = None

        # 跟丢判定阈值
        self.max_jump_px = 120.0
        self.min_scale_ratio = 0.35
        self.max_scale_ratio = 2.8
        self.min_box_area = 16.0 * 16.0

    def reset(self):
        self.state = None
        self.template = None
        self.initialized = False
        self.prev_area = None

    def _clip_box(self, box, H, W):
        x, y, w, h = [float(v) for v in box]
        x = max(0.0, min(x, W - 1))
        y = max(0.0, min(y, H - 1))
        w = max(1.0, min(w, W - x))
        h = max(1.0, min(h, H - y))
        return [x, y, w, h]

    def _sample_target(self, image, bbox, factor, output_sz):
        x, y, w, h = bbox
        cx, cy = x + w / 2.0, y + h / 2.0
        crop_sz = max(w, h) * factor
        crop_sz = max(crop_sz, 10.0)

        x1 = int(round(cx - crop_sz / 2.0))
        y1 = int(round(cy - crop_sz / 2.0))
        x2 = int(round(cx + crop_sz / 2.0))
        y2 = int(round(cy + crop_sz / 2.0))

        img_h, img_w = image.shape[:2]
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - img_w)
        pad_bottom = max(0, y2 - img_h)

        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(img_w, x2), min(img_h, y2)

        crop = image[y1c:y2c, x1c:x2c]
        if crop.size == 0:
            crop = np.zeros((output_sz, output_sz, 3), dtype=np.uint8)
            resize_factor = 1.0
            return crop, resize_factor

        if any([pad_left, pad_top, pad_right, pad_bottom]):
            mean_color = image.mean(axis=(0, 1)).astype(np.uint8)
            crop = cv2.copyMakeBorder(
                crop, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=mean_color.tolist()
            )

        crop = cv2.resize(crop, (output_sz, output_sz))
        resize_factor = output_sz / crop_sz
        return crop, resize_factor

    def init(self, frame, bbox):
        H, W = frame.shape[:2]
        self.state = self._clip_box(bbox, H, W)

        crop, _ = self._sample_target(frame, self.state, self.template_factor, self.template_sz)
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        self.template = self.transform(crop_rgb).unsqueeze(0).to(self.device)

        self.initialized = True
        self.prev_area = self.state[2] * self.state[3]

    def update(self, frame):
        if not self.initialized:
            return None

        H, W = frame.shape[:2]

        crop, resize_factor = self._sample_target(
            frame, self.state, self.search_factor, self.search_sz
        )
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        search = self.transform(crop_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(template=self.template, search=search)

        pred_boxes = out["pred_boxes"].view(-1, 4).detach().cpu().numpy()

        if pred_boxes is None or len(pred_boxes) == 0:
            self.reset()
            return None
        elif len(pred_boxes) == 1:
            pred = pred_boxes[0]
        else:
            pred = pred_boxes.mean(axis=0)

        cx_crop = float(pred[0]) * self.search_sz
        cy_crop = float(pred[1]) * self.search_sz
        w_pred = float(pred[2]) * self.search_sz / resize_factor
        h_pred = float(pred[3]) * self.search_sz / resize_factor

        old_x, old_y, old_w, old_h = self.state
        old_cx = old_x + old_w / 2.0
        old_cy = old_y + old_h / 2.0

        new_cx = old_cx + (cx_crop - self.search_sz / 2.0) / resize_factor
        new_cy = old_cy + (cy_crop - self.search_sz / 2.0) / resize_factor

        new_x = new_cx - w_pred / 2.0
        new_y = new_cy - h_pred / 2.0

        new_state = self._clip_box([new_x, new_y, w_pred, h_pred], H, W)

        # -------------------------
        # 跟丢判定
        # -------------------------
        nx, ny, nw, nh = new_state
        new_area = nw * nh
        old_area = max(self.prev_area if self.prev_area is not None else new_area, 1e-6)

        new_center = np.array([nx + nw / 2.0, ny + nh / 2.0], dtype=np.float32)
        old_center = np.array([old_x + old_w / 2.0, old_y + old_h / 2.0], dtype=np.float32)
        jump = float(np.linalg.norm(new_center - old_center))
        scale_ratio = float(new_area / old_area)

        lost = (
            new_area < self.min_box_area or
            jump > self.max_jump_px or
            scale_ratio < self.min_scale_ratio or
            scale_ratio > self.max_scale_ratio
        )

        if lost:
            self.reset()
            return None

        self.state = new_state
        self.prev_area = new_area
        return np.array(self.state, dtype=np.float32)

# ------------------------------------------------------------
# 5. 摄像头实时部署
# ------------------------------------------------------------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

tracker = SafeOSTrackCamera(ostrack_model, device)
status_text = "Press 's' to select target"
status_color = (0, 255, 0)

print("Press 's' to select ROI, 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    display = frame.copy()

    if tracker.initialized:
        bbox = tracker.update(frame)
        if bbox is None:
            status_text = "Target lost. Press 's' to reselect"
            status_color = (0, 0, 255)
        else:
            x, y, w, h = map(int, bbox)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, "OSTrack", (x, max(y - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            status_text = "Tracking"
            status_color = (0, 255, 0)

    cv2.putText(display, status_text, (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    cv2.imshow("OSTrack Camera (MPS)", display)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        print("Select ROI with mouse, then press ENTER or SPACE to confirm.")
        roi = cv2.selectROI("OSTrack Camera (MPS)", frame, False, False)
        print("ROI selected:", roi)

        if roi[2] > 0 and roi[3] > 0:
            tracker.init(frame, list(roi))
            status_text = "Tracking"
            status_color = (0, 255, 0)
            print("Tracker initialized.")
        else:
            status_text = "Invalid ROI. Press 's' again"
            status_color = (0, 0, 255)
            print("Invalid ROI.")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
