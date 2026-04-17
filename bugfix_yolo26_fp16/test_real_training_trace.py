"""
Real Training Trace: Capture the first inf/NaN tensor during actual YOLO26 training.

This script patches head.py at the SOURCE level (not instance-level monkey-patch)
to ensure instrumentation survives model reconstruction during model.train().

It also uses the training config that originally triggered the bug (imgsz=1024,
SGD-like optimizer, heavier augmentation) to reproduce the conditions.

Requirements:
  - VisDrone dataset at /content/VisDrone (run data download cell first)
  - visdrone.yaml config at /content/visdrone.yaml
  - GPU (A100 recommended)

Run on Colab:
  !pip install -q ultralytics
  # (ensure VisDrone data + config are ready)
  %run test_real_training_trace.py
"""

import torch
import json
import time
from pathlib import Path

# ============================================================
# Step 0: Patch head.py at the SOURCE LEVEL (before any import)
# ============================================================
# This ensures the instrumentation survives model reconstruction
# inside model.train(), unlike instance-level monkey-patching.

import ultralytics
HEAD_PY = Path(ultralytics.__file__).parent / "nn" / "modules" / "head.py"

print("=" * 70)
print("Real Training Trace: Capturing first inf/NaN in _get_decode_boxes")
print("=" * 70)

# Read original source
original_source = HEAD_PY.read_text()

# The instrumented version of _get_decode_boxes
# We inject logging code directly into the method
ORIGINAL_LINE = (
    'dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides\n'
    '        return dbox'
)

INSTRUMENTED_BLOCK = '''# --- INSTRUMENTED: trace tensor stats ---
        _boxes_raw = x["boxes"]
        _after_dfl = self.dfl(_boxes_raw)
        _decoded = self.decode_bboxes(_after_dfl, self.anchors.unsqueeze(0))
        dbox = _decoded * self.strides

        # Log to global trace list if available
        import builtins
        _trace = getattr(builtins, '_yolo26_trace_log', None)
        _captured = getattr(builtins, '_yolo26_nan_captured', False)
        if _trace is not None and not _captured:
            import time as _time
            _entry = {
                "timestamp": _time.time(),
                "dtype": str(_boxes_raw.dtype),
                "boxes_raw_abs_max": float(_boxes_raw.abs().max()),
                "boxes_raw_has_inf": bool(torch.isinf(_boxes_raw).any()),
                "after_dfl_abs_max": float(_after_dfl.abs().max()),
                "decoded_abs_max": float(_decoded.abs().max()),
                "decoded_has_inf": bool(torch.isinf(_decoded).any()),
                "strides_max": float(self.strides.max()),
                "dbox_abs_max": float(dbox.abs().max()) if not torch.isnan(dbox).all() else "all_nan",
                "dbox_has_inf": bool(torch.isinf(dbox).any()),
                "dbox_has_nan": bool(torch.isnan(dbox).any()),
            }
            if torch.isinf(dbox).any() or torch.isnan(dbox).any():
                builtins._yolo26_nan_captured = True
                _entry["FIRST_INF_NAN"] = True
                # Save raw tensors
                _save_dir = getattr(builtins, '_yolo26_save_dir', Path("/content/trace_results"))
                torch.save({
                    "boxes_raw": _boxes_raw.detach().cpu(),
                    "after_dfl": _after_dfl.detach().cpu(),
                    "decoded": _decoded.detach().cpu(),
                    "strides": self.strides.detach().cpu(),
                    "dbox": dbox.detach().cpu(),
                }, _save_dir / "first_nan_tensors.pt")
                print("\\n" + "!" * 70)
                print("CAPTURED: First inf/NaN in _get_decode_boxes during real validation!")
                print(f"  dtype:            {_entry['dtype']}")
                print(f"  boxes_raw abs_max: {_entry['boxes_raw_abs_max']:.2f}")
                print(f"  decoded   abs_max: {_entry['decoded_abs_max']:.2f}")
                print(f"  strides   max:     {_entry['strides_max']:.0f}")
                print(f"  dbox has_inf:      {_entry['dbox_has_inf']}")
                print(f"  dbox has_nan:      {_entry['dbox_has_nan']}")
                print(f"  Tensors saved to:  {_save_dir / 'first_nan_tensors.pt'}")
                print("!" * 70 + "\\n")
            _trace.append(_entry)
        # --- END INSTRUMENTED ---
        return dbox'''

if ORIGINAL_LINE in original_source:
    patched_source = original_source.replace(ORIGINAL_LINE, INSTRUMENTED_BLOCK)
    HEAD_PY.write_text(patched_source)
    print(f"[Patch] Instrumented head.py at source level")
    print(f"        {HEAD_PY}")
elif '_yolo26_trace_log' in original_source:
    print(f"[Patch] Already instrumented, skipping")
else:
    print(f"[Patch] WARNING: Could not find target code. Check ultralytics version.")
    print(f"        Will proceed without instrumentation.")

# Now set up the global trace state via builtins
import builtins
builtins._yolo26_trace_log = []
builtins._yolo26_nan_captured = False

SAVE_DIR = Path("/content/trace_results")
SAVE_DIR.mkdir(exist_ok=True)
builtins._yolo26_save_dir = SAVE_DIR

# ============================================================
# Step 1: Import YOLO (after patching head.py)
# ============================================================
# Force reimport of the patched module
import importlib
import ultralytics.nn.modules.head as head_mod
importlib.reload(head_mod)
# Also reload parent modules that cache the old class
import ultralytics.nn.modules as mods
importlib.reload(mods)
import ultralytics.nn.tasks as tasks_mod
importlib.reload(tasks_mod)

from ultralytics import YOLO

# ============================================================
# Config: Use conditions similar to the original failing run
# ============================================================
# The original bug was observed with:
#   imgsz=1024, optimizer=SGD, batch=20, mosaic=0.6, cache=True
# We replicate those conditions here.
DATA_YAML = "/content/visdrone.yaml"
MODEL_NAME = "yolo26m.pt"
EPOCHS = 3
IMGSZ = 1024       # larger image size -> larger decoded values -> more likely to overflow
BATCH = 16
DEVICE = "0"

print(f"\n[Config]")
print(f"  Model:  {MODEL_NAME}")
print(f"  Epochs: {EPOCHS}")
print(f"  Imgsz:  {IMGSZ} (same as original failing run)")
print(f"  Batch:  {BATCH}")
print(f"  amp:    True (the trigger condition)")

# ============================================================
# Step 2: Load model and verify
# ============================================================
print(f"\n[Loading model]")
model = YOLO(MODEL_NAME)

detect = model.model.model[-1]
print(f"  end2end:  {detect.end2end}")
print(f"  reg_max:  {detect.reg_max}")
print(f"  nc:       {detect.nc}")

# ============================================================
# Step 3: Train with amp=True
# ============================================================
print(f"\n[Starting training: {EPOCHS} epochs, amp=True, imgsz={IMGSZ}]")
print(f"  Monitoring _get_decode_boxes for inf/NaN during validation...\n")

results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    device=DEVICE,
    project=str(SAVE_DIR / "runs"),
    name="trace_run",
    exist_ok=True,
    amp=True,               # the trigger condition
    # end2end=True by default for YOLO26
    optimizer="SGD",        # match original failing config
    lr0=0.01,
    momentum=0.937,
    mosaic=0.6,             # match original failing config
    workers=4,
    plots=False,
    save=False,
    verbose=True,
)

# ============================================================
# Step 4: Save trace log and print summary
# ============================================================
trace_log = builtins._yolo26_trace_log
nan_captured = builtins._yolo26_nan_captured

log_path = SAVE_DIR / "trace_log.json"
with open(log_path, "w") as f:
    json.dump(trace_log, f, indent=2, default=str)

print(f"\n{'=' * 70}")
print(f"TRACE SUMMARY")
print(f"{'=' * 70}")
print(f"  Total _get_decode_boxes calls logged: {len(trace_log)}")
print(f"  Captured inf/NaN: {nan_captured}")
print(f"  Log saved to:     {log_path}")

if nan_captured:
    nan_entry = next(e for e in trace_log if e.get("FIRST_INF_NAN"))
    print(f"\n  --- First inf/NaN snapshot ---")
    print(f"  dtype:             {nan_entry['dtype']}")
    print(f"  boxes_raw abs_max: {nan_entry['boxes_raw_abs_max']:.2f}")
    print(f"  after_dfl abs_max: {nan_entry['after_dfl_abs_max']:.2f}")
    print(f"  decoded   abs_max: {nan_entry['decoded_abs_max']:.2f}")
    print(f"  strides   max:     {nan_entry['strides_max']:.0f}")
    print(f"  dbox      has_inf: {nan_entry['dbox_has_inf']}")
    print(f"  dbox      has_nan: {nan_entry['dbox_has_nan']}")
    print(f"\n  Raw tensors saved: {SAVE_DIR / 'first_nan_tensors.pt'}")
    print(f"  Load with: tensors = torch.load('first_nan_tensors.pt')")

    print(f"\n  --- All logged entries ---")
    for i, e in enumerate(trace_log):
        marker = " *** FIRST INF/NAN ***" if e.get("FIRST_INF_NAN") else ""
        print(f"  [{i}] dtype={e['dtype']}, "
              f"decoded_abs_max={e['decoded_abs_max']:.1f}, "
              f"dbox_inf={e['dbox_has_inf']}, "
              f"dbox_nan={e['dbox_has_nan']}"
              f"{marker}")
else:
    print(f"\n  No inf/NaN observed in {EPOCHS} epochs.")
    if trace_log:
        print(f"\n  --- Logged entries (decoded abs_max trend) ---")
        for i, e in enumerate(trace_log):
            print(f"  [{i}] dtype={e['dtype']}, "
                  f"decoded_abs_max={e['decoded_abs_max']:.1f}, "
                  f"dbox_abs_max={e['dbox_abs_max']}, "
                  f"strides_max={e['strides_max']:.0f}")
    else:
        print("  WARNING: No calls were logged.")
        print("  The source-level patch may not have taken effect.")
        print("  Try restarting the Python runtime and running again.")

# ============================================================
# Step 5: Restore original head.py
# ============================================================
HEAD_PY.write_text(original_source)
print(f"\n[Cleanup] Restored original head.py")

# Clean up builtins
del builtins._yolo26_trace_log
del builtins._yolo26_nan_captured
del builtins._yolo26_save_dir

print(f"\n{'=' * 70}")
print("Done. Evidence files:")
print(f"  {log_path}")
if nan_captured:
    print(f"  {SAVE_DIR / 'first_nan_tensors.pt'}")
print(f"{'=' * 70}")
