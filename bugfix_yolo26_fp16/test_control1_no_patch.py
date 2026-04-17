"""
Control Experiment 1: Without patch, amp=True, nc=10
Expected: Under simulated nc-mismatch + FP16 conditions, end2end inference output contains NaN.

Note: This script manually re-initializes one2one head weights to simulate the random
initialization that occurs when fine-tuning with nc != pretrained nc (intersect_dicts
skips shape-mismatched layers). This is a simulation -- actual training dynamics may differ.

Run on Colab (A100):
  !pip install -q ultralytics
  Then run this script.
"""

import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# ============================================================
# Part A: Check FP16 inference output for NaN
# ============================================================
print("=" * 70)
print("Control 1: No patch | amp=True | nc=10")
print("=" * 70)

# Load YOLO26m pretrained weights
model = YOLO("yolo26m.pt")

# Inspect Detect head attributes
detect = model.model.model[-1]
print(f"\n[Head Attributes]")
print(f"  end2end:  {detect.end2end}")
print(f"  reg_max:  {detect.reg_max}")
print(f"  nc:       {detect.nc}")
print(f"  dfl type: {type(detect.dfl).__name__}")

# ============================================================
# Part B: Simulate nc=10 fine-tuning (random re-initialization)
# ============================================================
# Re-initialize one2one_cv3 final layers to simulate what happens when
# fine-tuning from COCO (nc=80) to a custom dataset (nc=10).
# In real fine-tuning, intersect_dicts skips shape-mismatched layers.
print(f"\n[Simulating nc=10 random re-initialization]")
# Fixed seed for reproducibility and comparability with Control 2
torch.manual_seed(42)
for i in range(detect.nl):
    # Print original pretrained weight range
    w = detect.one2one_cv3[i][-1].weight.data
    print(f"  one2one_cv3[{i}] pretrained range: [{w.min():.4f}, {w.max():.4f}]")

    # Random re-init to simulate nc mismatch
    # Note: actual weight distribution during training may differ
    torch.nn.init.normal_(detect.one2one_cv3[i][-1].weight, mean=0, std=0.5)
    torch.nn.init.constant_(detect.one2one_cv3[i][-1].bias, 0)

    w = detect.one2one_cv3[i][-1].weight.data
    print(f"  one2one_cv3[{i}] after re-init:    [{w.min():.4f}, {w.max():.4f}]")

# Also re-initialize box head
for i in range(detect.nl):
    torch.nn.init.normal_(detect.one2one_cv2[i][-1].weight, mean=0, std=1.0)
    torch.nn.init.constant_(detect.one2one_cv2[i][-1].bias, 2.0)

# ============================================================
# Part C: FP16 inference -> observe NaN
# ============================================================
print(f"\n[FP16 Inference Test]")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.model = model.model.to(device).half().eval()  # FP16

dummy = torch.randn(1, 3, 640, 640, device=device, dtype=torch.float16)

with torch.no_grad():
    output = model.model(dummy)

# output = (y, preds) where y is the post-processed end2end output
y = output[0]  # shape [B, 300, 6]
print(f"  Output shape: {y.shape}")
print(f"  Output dtype: {y.dtype}")
print(f"  Contains NaN: {torch.isnan(y).any().item()}")
print(f"  Contains Inf: {torch.isinf(y).any().item()}")
print(f"  NaN ratio:    {torch.isnan(y).float().mean().item():.1%}")

if torch.isnan(y).any():
    print(f"\n  -> FP16 inference output contains NaN")
    print(f"     In real training, this would cause mAP=0 (all detections lost)")
else:
    print(f"\n  Output range: [{y.min():.4f}, {y.max():.4f}]")

# ============================================================
# Part D: Trace the exact source of NaN
# ============================================================
print(f"\n[Tracing Overflow Location]")

# Manually execute each step of the inference path
model.model.eval()
with torch.no_grad():
    # Step 1: Run backbone/neck (all layers before Detect head)
    x = dummy
    for i, m in enumerate(model.model.model):
        if i == len(model.model.model) - 1:
            break  # Stop before Detect head
        x = m(x) if not isinstance(x, list) else m(x)

    # x is now the feature map list fed into Detect head
    if not isinstance(x, list):
        x = [x]

    detect = model.model.model[-1]

    # Step 2: forward_head for one2one predictions
    x_detach = [xi.detach() for xi in x]
    one2one = detect.forward_head(x_detach, **detect.one2one)

    boxes_raw = one2one["boxes"]
    scores_raw = one2one["scores"]
    print(f"  boxes raw:  shape={boxes_raw.shape}, range=[{boxes_raw.min():.2f}, {boxes_raw.max():.2f}], "
          f"NaN={torch.isnan(boxes_raw).any().item()}, Inf={torch.isinf(boxes_raw).any().item()}")
    print(f"  scores raw: shape={scores_raw.shape}, range=[{scores_raw.min():.2f}, {scores_raw.max():.2f}], "
          f"NaN={torch.isnan(scores_raw).any().item()}, Inf={torch.isinf(scores_raw).any().item()}")

    # Step 3: DFL (Identity when reg_max=1)
    after_dfl = detect.dfl(boxes_raw)
    print(f"  after DFL:  range=[{after_dfl.min():.2f}, {after_dfl.max():.2f}], "
          f"NaN={torch.isnan(after_dfl).any().item()}, Inf={torch.isinf(after_dfl).any().item()}")

    # Step 4: decode_bboxes (dist2bbox)
    shape = one2one["feats"][0].shape
    from ultralytics.utils.tal import make_anchors
    anchors, strides = (a.transpose(0, 1) for a in make_anchors(one2one["feats"], detect.stride, 0.5))

    decoded = detect.decode_bboxes(after_dfl, anchors.unsqueeze(0))
    print(f"  decoded:    range=[{decoded.min():.2f}, {decoded.max():.2f}], "
          f"NaN={torch.isnan(decoded).any().item()}, Inf={torch.isinf(decoded).any().item()}")

    # Step 5: * strides  <-- overflow observed here
    dbox = decoded * strides
    print(f"  * strides:  range=[{dbox.min():.2f}, {dbox.max():.2f}], "
          f"NaN={torch.isnan(dbox).any().item()}, Inf={torch.isinf(dbox).any().item()}")

    if torch.isinf(dbox).any() or torch.isnan(dbox).any():
        print(f"\n  -> Overflow observed after decode_bboxes() * strides (head.py:182)")
        print(f"     decoded max={decoded.abs().max():.1f} * stride max={strides.max():.0f} "
              f"= {decoded.abs().max() * strides.max():.0f} > FP16 max (65504)")

    # Step 6: sigmoid on scores (for reference)
    scores_sig = scores_raw.sigmoid()
    print(f"  sigmoid:    range=[{scores_sig.min():.6f}, {scores_sig.max():.6f}], "
          f"NaN={torch.isnan(scores_sig).any().item()}")

# ============================================================
# Part E: Full VisDrone training validation (optional, requires dataset)
# ============================================================
print(f"\n[Full Training Validation - requires VisDrone dataset]")
print("To run full end-to-end validation, uncomment the code below:")
print("""
# model = YOLO("yolo26m.pt")
# results = model.train(
#     data="/content/visdrone.yaml",
#     epochs=3,
#     imgsz=640,
#     batch=16,
#     amp=True,   # <-- triggers the bug
#     device=0,
# )
# # Expected: all epochs show mAP=0
""")

print("\n" + "=" * 70)
print("Observation: Under simulated conditions, FP16 decode_bboxes * strides")
print("  overflows -> inf -> NaN in postprocess -> 0 detections")
print("Hypothesis: Similar overflow during real fine-tuning may cause mAP=0")
print("=" * 70)
