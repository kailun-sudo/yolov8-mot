"""
Control Experiment 2: With patch, amp=True, nc=10
Expected: Under the same simulated conditions, float32 decode prevents FP16 overflow.
  Inference output should be free of NaN/Inf.

Patch: head.py:182 - cast x["boxes"] to float32 before DFL/decode
  Before: dbox = self.decode_bboxes(self.dfl(x["boxes"]),         self.anchors.unsqueeze(0)) * self.strides
  After:  dbox = self.decode_bboxes(self.dfl(x["boxes"].float()), self.anchors.unsqueeze(0)) * self.strides

Note: This script uses the exact same random initialization as Control 1 (seed=42).
The only difference is the .float() patch. This is a simulation -- full validation
requires end-to-end training (see commented code at the end).

Run on Colab (A100):
  !pip install -q ultralytics
  Then run this script (it auto-patches head.py).
"""

import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# Part 0: Auto-apply patch to head.py
# ============================================================
print("=" * 70)
print("Control 2: With patch | amp=True | nc=10")
print("=" * 70)

import ultralytics
head_py = Path(ultralytics.__file__).parent / "nn" / "modules" / "head.py"
print(f"\n[Patch Target] {head_py}")

original_code = head_py.read_text()

OLD_LINE = 'dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides'
NEW_LINE = '# [PATCH] Cast to float32 before stride multiply to prevent FP16 overflow (nc != pretrained nc)\n        dbox = self.decode_bboxes(self.dfl(x["boxes"].float()), self.anchors.unsqueeze(0)) * self.strides'

if OLD_LINE in original_code:
    patched_code = original_code.replace(OLD_LINE, NEW_LINE)
    head_py.write_text(patched_code)
    print("  Patch applied successfully")
elif 'x["boxes"].float()' in original_code:
    print("  Patch already present, skipping")
    patched_code = original_code
else:
    print("  ERROR: Target code line not found. Check ultralytics version.")
    raise RuntimeError("Patch target not found")

# Reload module to pick up the patch
import importlib
import ultralytics.nn.modules.head as head_module
importlib.reload(head_module)

# ============================================================
# Part A: Load model, verify head attributes
# ============================================================
model = YOLO("yolo26m.pt")

detect = model.model.model[-1]
print(f"\n[Head Attributes]")
print(f"  end2end:  {detect.end2end}")
print(f"  reg_max:  {detect.reg_max}")
print(f"  nc:       {detect.nc}")
print(f"  dfl type: {type(detect.dfl).__name__}")

# ============================================================
# Part B: Simulate nc=10 random re-initialization (identical to Control 1)
# ============================================================
print(f"\n[Simulating nc=10 random re-initialization]")

# Fixed seed -- identical to Control 1
torch.manual_seed(42)
for i in range(detect.nl):
    torch.nn.init.normal_(detect.one2one_cv3[i][-1].weight, mean=0, std=0.5)
    torch.nn.init.constant_(detect.one2one_cv3[i][-1].bias, 0)
    w = detect.one2one_cv3[i][-1].weight.data
    print(f"  one2one_cv3[{i}] after re-init: [{w.min():.4f}, {w.max():.4f}]")

for i in range(detect.nl):
    torch.nn.init.normal_(detect.one2one_cv2[i][-1].weight, mean=0, std=1.0)
    torch.nn.init.constant_(detect.one2one_cv2[i][-1].bias, 2.0)

# ============================================================
# Part C: FP16 inference -> verify no NaN
# ============================================================
print(f"\n[FP16 Inference Test (with patch)]")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Since importlib.reload doesn't affect already-instantiated objects,
# we monkey-patch the _get_decode_boxes method on the existing instance.
def _get_decode_boxes_patched(self, x):
    """Patched: cast boxes to float32 before decode to prevent FP16 overflow."""
    shape = x["feats"][0].shape
    if self.dynamic or self.shape != shape:
        from ultralytics.utils.tal import make_anchors
        self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
        self.shape = shape
    # PATCH: x["boxes"].float() prevents FP16 overflow
    dbox = self.decode_bboxes(self.dfl(x["boxes"].float()), self.anchors.unsqueeze(0)) * self.strides
    return dbox

import types
detect._get_decode_boxes = types.MethodType(_get_decode_boxes_patched, detect)
print("  Monkey-patched _get_decode_boxes on Detect instance")

model.model = model.model.to(device).half().eval()  # FP16

dummy = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float16)

with torch.no_grad():
    output = model.model(dummy)

y = output[0]  # shape [B, 300, 6]
print(f"  Output shape: {y.shape}")
print(f"  Output dtype: {y.dtype}")
print(f"  Contains NaN: {torch.isnan(y).any().item()}")
print(f"  Contains Inf: {torch.isinf(y).any().item()}")

if not torch.isnan(y).any() and not torch.isinf(y).any():
    print(f"  Output range: [{y.min():.4f}, {y.max():.4f}]")
    # Check detection results
    boxes = y[..., :4]
    scores = y[..., 4]
    valid = scores > 0.001
    print(f"\n  -> FP16 inference OK. No NaN/Inf.")
    print(f"  Detections with conf > 0.001: {valid.sum().item()}")
    print(f"  Max confidence: {scores.max():.6f}")
else:
    print(f"\n  -> Still has NaN/Inf -- patch may not have taken effect. Check setup.")

# ============================================================
# Part D: Trace each step to confirm the fix
# ============================================================
print(f"\n[Step-by-step Trace -- Confirming Fix]")

model.model.eval()
with torch.no_grad():
    x = dummy
    for i, m in enumerate(model.model.model):
        if i == len(model.model.model) - 1:
            break
        x = m(x) if not isinstance(x, list) else m(x)

    if not isinstance(x, list):
        x = [x]

    x_detach = [xi.detach() for xi in x]
    one2one = detect.forward_head(x_detach, **detect.one2one)

    boxes_raw = one2one["boxes"]
    scores_raw = one2one["scores"]
    print(f"  boxes raw:  shape={boxes_raw.shape}, dtype={boxes_raw.dtype}, "
          f"range=[{boxes_raw.min():.2f}, {boxes_raw.max():.2f}]")

    # DFL (Identity) -- .float() is the key patch
    after_dfl = detect.dfl(boxes_raw.float())  # PATCH applied here
    print(f"  after DFL:  dtype={after_dfl.dtype}, range=[{after_dfl.min():.2f}, {after_dfl.max():.2f}]")

    # decode_bboxes
    from ultralytics.utils.tal import make_anchors
    shape = one2one["feats"][0].shape
    anchors, strides = (a.transpose(0, 1) for a in make_anchors(one2one["feats"], detect.stride, 0.5))

    decoded = detect.decode_bboxes(after_dfl, anchors.unsqueeze(0))
    print(f"  decoded:    dtype={decoded.dtype}, range=[{decoded.min():.2f}, {decoded.max():.2f}]")

    # * strides -- in float32, no overflow
    dbox = decoded * strides
    print(f"  * strides:  dtype={dbox.dtype}, range=[{dbox.min():.2f}, {dbox.max():.2f}], "
          f"NaN={torch.isnan(dbox).any().item()}, Inf={torch.isinf(dbox).any().item()}")

    if not torch.isinf(dbox).any() and not torch.isnan(dbox).any():
        print(f"\n  -> No overflow after decode * strides (under simulated conditions)")
        print(f"     decoded max={decoded.abs().max():.1f} * stride max={strides.max():.0f} "
              f"= {decoded.abs().max() * strides.max():.0f} (within float32 range)")

# ============================================================
# Part E: Full VisDrone training validation (optional)
# ============================================================
print(f"\n[Full Training Validation - requires VisDrone dataset]")
print("To run full end-to-end validation, uncomment the code below:")
print("""
# Note: head.py should already be patched (Part 0 of this script).
# model = YOLO("yolo26m.pt")
# results = model.train(
#     data="/content/visdrone.yaml",
#     epochs=3,
#     imgsz=640,
#     batch=16,
#     amp=True,   # <-- amp=True should now work with the patch
#     device=0,
# )
# # Expected: mAP > 0 from epoch 1
""")

# ============================================================
# Part F: Restore original file (optional)
# ============================================================
# To restore the original head.py, uncomment:
# head_py.write_text(original_code)
# print("Restored original head.py")

print("\n" + "=" * 70)
print("Observation: With .float() patch, box decode runs in float32.")
print("  Under simulated conditions, * strides no longer overflows.")
print("  Full validation requires end-to-end training on a custom dataset.")
print("=" * 70)
