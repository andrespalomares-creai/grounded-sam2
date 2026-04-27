# Grounded SAM2 (CPU) — Streamlit demo

This repo contains a small Streamlit app that runs **GroundingDINO + SAM2** image segmentation on **CPU**.

- **Main app**: `grounded_sam2/app.py` (upload one or more images, get annotated masks + labels)
- **Video/Webcam app (WIP test)**: `grounded_sam2/video_app.py`  
  This is a **test / under development** script intended for experimentation. It is slower on CPU and the UX/controls may change.

## Requirements

- Python 3.10+ recommended
- macOS/Linux/Windows
- Enough RAM for CPU inference (expect it to be slow vs GPU)

> Note: This project expects **GroundingDINO** and **SAM2** to be installed from GitHub (not just PyPI).

## Setup

Create a virtual environment and install Python deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r grounded_sam2/requirements.txt
```

Install the model libraries (from GitHub):

```bash
pip install --no-build-isolation "git+https://github.com/IDEA-Research/GroundingDINO.git"
pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
```

## Model checkpoints (not committed)

Download / place these files into `grounded_sam2/models/` (they are intentionally **gitignored**):

- `GroundingDINO_SwinT_OGC.py` (config — already in this repo)
- `groundingdino_swint_ogc.pth` (GroundingDINO checkpoint)
- `sam2.1_hiera_tiny.pt` (SAM2 checkpoint)

The Streamlit UI will also show the expected filenames.

### Download with `curl` (recommended)

From the repo root, run:

```bash
mkdir -p grounded_sam2/models

# Replace the URLs below with the official checkpoint links you want to use.
curl -L "<GROUNDINGDINO_PTH_URL>" -o grounded_sam2/models/groundingdino_swint_ogc.pth
curl -L "<SAM2_PT_URL>" -o grounded_sam2/models/sam2.1_hiera_tiny.pt
```

### Download with `sudo` (only if needed)

If you are writing to a location that requires admin privileges (or your folder permissions are restrictive), you can do:

```bash
sudo mkdir -p grounded_sam2/models

curl -L "<GROUNDINGDINO_PTH_URL>" -o grounded_sam2/models/groundingdino_swint_ogc.pth
curl -L "<SAM2_PT_URL>" -o grounded_sam2/models/sam2.1_hiera_tiny.pt
```

## Run (images)

```bash
cd grounded_sam2
streamlit run app.py
```

Tips:
- Prompts work best as **short phrases separated by periods**, e.g. `car. truck. person.`
- If you get zero detections, try lowering the confidence threshold (e.g. 0.15–0.25).

## Run (webcam / video) — WIP test

```bash
cd grounded_sam2
streamlit run video_app.py
```

This is provided for testing only and is currently under development.

## Repo structure

- `grounded_sam2/app.py`: multi-image Streamlit UI
- `grounded_sam2/video_app.py`: webcam/video test UI (WIP)
- `grounded_sam2/pipeline.py`: model loading + inference pipeline
- `grounded_sam2/models/`: config + checkpoints (large files ignored)

