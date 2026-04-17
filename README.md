# DJI UAV Vision Public Release

This repository is a cleaned public snapshot of a DJI internship project on UAV visual perception and intelligent analysis with deep learning.

It keeps the original local project structure intact by publishing from a separate folder, and treats the `v1` notebooks as the official project notebooks.

## Included

- `notebooks/phase1_eda_v1.ipynb`: formal EDA notebook
- `notebooks/phase2_detection_colab_v1.ipynb`: formal VisDrone detection notebook
- `notebooks/phase3_sot_visdrone_colab_v1.ipynb`: formal single-object tracking notebook
- `src/`: dataset analysis, VisDrone-to-YOLO conversion, DET/MOT/SOT evaluation helpers
- `demo/det/app.py`: webcam detection demo
- `demo/sot/ostrack.py`: OSTrack webcam demo wrapper
- `bugfix_yolo26_fp16/`: YOLO26 FP16 overflow bug analysis and reproduction material

## Not Included

To keep the repository lightweight and public-safe, the following are intentionally excluded:

- datasets
- virtual environments
- model weights and checkpoints
- training outputs and large result artifacts
- project report PDF
- the nested `OSTrack/.git` repository and its downloaded weights

## Experiment Artifacts

Experiment results and large assets are stored in Google Drive instead of GitHub:

- Main Drive folder: [dji folder](https://drive.google.com/drive/folders/1tgBvXan2aOkDP8cXfzLCxzM2WB1sWV8u)
- Result notes: [docs/experiment_results.md](docs/experiment_results.md)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you want to run detection or tracking demos, download the required checkpoints from the linked Google Drive folder first.

## Third-Party Dependency

`demo/sot/ostrack.py` expects a local clone of the upstream OSTrack project. By default it looks for:

```text
third_party/OSTrack
```

You should clone the official OSTrack repository there and place the required checkpoints under:

- `third_party/OSTrack/pretrained_models/mae_pretrain_vit_base.pth`
- `demo/sot/OSTrack_ep0300.pth.tar`

## Dataset Notes

`configs/visdrone.yaml` is published as a portable template and assumes a local dataset layout under `data/VisDrone`.

## Repository Scope

This public release is focused on the user-authored analysis code, formal notebooks, demos, and bug investigation materials.
