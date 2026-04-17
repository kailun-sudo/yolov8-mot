# YOLO26 End2End FP16 Overflow Bug Fix

## Bug Summary

YOLO26 with `end2end=True` (default) produces **all-NaN inference output** when fine-tuning on custom datasets with `nc != 80`, causing `mAP=0` across all epochs while training loss decreases normally.

## Observed Symptoms

- Training loss (box, cls, dfl) decreases normally across epochs
- All validation metrics (mAP, Precision, Recall) remain exactly 0 for every epoch
- `model.predict(conf=0.001)` returns 0 detections
- Raw model output shape `[1, 300, 6]` contains all NaN values
- Setting `amp=False` resolves the issue

## Analysis

### Suspected overflow location

`ultralytics/nn/modules/head.py`, line 182, `_get_decode_boxes()`:

```python
dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides
```

### Hypothesis

We believe the following factors contribute to the NaN output:

| Factor | Role |
|--------|------|
| **nc mismatch** | When fine-tuning from COCO (nc=80) to custom nc, the `one2one_cv2/cv3` final conv layers are randomly re-initialized due to shape mismatch (`intersect_dicts` skips them). Log shows `Transferred 756/768 items`. |
| **reg_max=1** | YOLO26 uses `reg_max=1`, so `DFL = Identity()`. Unlike `reg_max>1` where DFL's softmax bounds output to `[0, reg_max]`, here raw conv outputs pass through unbounded. This may increase the likelihood of large values, though it is not a sufficient condition on its own. |
| **FP16 validation** | With `amp=True` (default), validation runs in FP16 (max representable value: 65504). The `* self.strides` multiplication (x8/16/32) can push decoded box coordinates beyond this limit. |

**Suspected overflow chain** (verified in simulation, see control experiments):

```
randomly initialized one2one box head
  -> large raw predictions (observed ~+/-2000 in simulation)
    -> dist2bbox: anchor +/- predictions (still large)
      -> x stride (8/16/32): e.g. 2000 x 32 = 64000 ~ FP16 max
        -> inf (when slightly > 65504)
          -> inf - inf = NaN in postprocess
            -> all comparisons with NaN return False
              -> 0 detections -> mAP=0
```

**Caveats:**
- The overflow chain above is based on simulated random initialization (seed=42, std=0.5/1.0). Real training dynamics may produce different weight distributions.
- **The bug is condition-dependent.** In our testing: it consistently triggered with `imgsz=1024 + SGD` but did NOT trigger with `imgsz=640 + AdamW` (default). This suggests the overflow depends on the interaction between optimizer dynamics, image size, and the resulting magnitude of decoded box coordinates.
- `reg_max=1` removes the softmax bound, but models with `reg_max>1` could potentially also overflow under extreme conditions. We have not tested this.
- The real training trace script (`test_real_training_trace.py`) can provide ground-truth evidence by instrumenting `_get_decode_boxes` during actual training. Results depend on the specific training configuration used.

**Why nc=80 (COCO) does not trigger this:** All one2one head weights are loaded from the pretrained checkpoint, so values are well-calibrated and unlikely to cause overflow in FP16.

## Proposed Fix

Cast `x["boxes"]` to float32 before entering the decode pipeline:

```diff
- dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides
+ dbox = self.decode_bboxes(self.dfl(x["boxes"].float()), self.anchors.unsqueeze(0)) * self.strides
```

**Expected impact (needs verification in broader settings):**
- `_get_decode_boxes` is only called during inference (not training forward pass), so training speed should not be affected. However, we have not benchmarked this rigorously.
- The float32 upcast applies only to the box decode path (small tensor), not the backbone/neck. The overhead is expected to be minimal, but we have not measured exact latency impact.
- With this fix, users should no longer need the `amp=False` workaround, though we recommend testing on their specific setup.

## Control Experiments

Both scripts use identical random seed (42) and initialization parameters to ensure comparability.

### Control 1: Without patch (demonstrates NaN)
```bash
python test_control1_no_patch.py
```
Traces each step of the inference path and shows where inf/NaN first appears.

### Control 2: With patch (demonstrates fix)
```bash
python test_control2_with_patch.py
```
Applies the `.float()` patch and shows the same trace without inf/NaN.

**Note:** Control 1 and 2 are simulation-based tests using manually re-initialized weights. They demonstrate the overflow mechanism but do not fully replicate real training dynamics.

### Real Training Trace (ground-truth evidence)
```bash
python test_real_training_trace.py
```
Instruments `_get_decode_boxes` during actual YOLO26 training on VisDrone (requires dataset).

**Key design decisions:**
- Patches `head.py` at the **source file level** (not instance-level monkey-patch), so the
  instrumentation survives model reconstruction inside `model.train()`.
- Uses the **same config that originally triggered the bug** (imgsz=1024, SGD optimizer,
  mosaic=0.6) -- the bug is condition-dependent and may not trigger with default settings
  (imgsz=640, AdamW).
- Restores the original `head.py` after the run.

Captures the exact tensor values at each step when inf/NaN first appears. Outputs:
- `trace_results/trace_log.json` -- per-call tensor stats (abs_max, has_inf, has_nan, dtype)
- `trace_results/first_nan_tensors.pt` -- raw tensors at the first inf/NaN snapshot (if captured)

**Important note:** The bug does not always trigger. In our testing, it consistently appeared
with imgsz=1024 + SGD but did NOT appear with imgsz=640 + AdamW (default). This suggests
the overflow depends on training dynamics (optimizer, learning rate, image size affecting
decoded box magnitudes). The `.float()` patch is a defensive fix that prevents overflow
regardless of training conditions.

## Files

| File | Description |
|------|-------------|
| `patch_head_fp16_fix.diff` | Minimal diff patch (1 line) |
| `test_control1_no_patch.py` | Control 1: without patch, demonstrates NaN in simulation |
| `test_control2_with_patch.py` | Control 2: with patch, demonstrates fix in simulation |
| `test_real_training_trace.py` | Real training trace: captures first inf/NaN from actual training |
| `README.md` | This file |

## Environment

- ultralytics: 8.4.37
- PyTorch: 2.10.0+cu128
- GPU: NVIDIA A100-SXM4-40GB
- Dataset: VisDrone-DET 2019 (nc=10)
- Model: yolo26m.pt (end2end=True, reg_max=1)

## Related Issues

- [#23327](https://github.com/ultralytics/ultralytics/issues/23327) -- YOLO26 NaN/Inf weights during training
- [#23483](https://github.com/ultralytics/ultralytics/issues/23483) -- YOLO26 crashes with custom 324 classes
- [#23645](https://github.com/ultralytics/ultralytics/issues/23645) -- YOLO26 end2end FP16 export issue
