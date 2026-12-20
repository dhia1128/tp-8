# TP8 — Image Segmentation with SAM

This project contains a Jupyter notebook for a practical session on image segmentation. It compares classical segmentation methods with Meta's Segment Anything Model (SAM) on a reproducible subset of the Oxford-IIIT Pet dataset.

## Overview

The notebook covers:

- converting Oxford-IIIT Pet trimaps into binary ground-truth masks;
- HSV-based segmentation;
- Otsu thresholding and morphological cleaning;
- SAM point prompts and box prompts;
- SAM automatic mask generation;
- IoU and Dice score implementations and evaluation;
- visualization of results and failure cases.

## Project structure

```text
.
|-- TP08_completed.ipynb       # Main segmentation notebook
|-- yolov8n.pt                 # YOLOv8 pretrained weights (not used by the TP8 notebook)
|-- data/
|   |-- images/                # Oxford-IIIT Pet images
|   |-- annotations/           # Oxford-IIIT Pet annotations and trimaps
|   |-- sam_vit_b_01ec64.pth   # SAM ViT-B checkpoint
|   `-- ...                    # Additional datasets or downloaded archives
`-- README.md
```

The SAM checkpoint is stored in `data/` in the provided workspace. The notebook will download it there if it is not present. Additional datasets and weights in this directory are not required for the TP8 workflow.

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- A CPU is sufficient; CUDA or Apple Silicon (MPS) can be used when available

The notebook uses:

- PyTorch and torchvision
- NumPy
- OpenCV
- Matplotlib
- Segment Anything

For a clean environment, install the general dependencies before launching Jupyter:

```bash
python -m pip install notebook torch torchvision numpy opencv-python-headless matplotlib
python -m pip install git+https://github.com/facebookresearch/segment-anything.git
```

The notebook also attempts to install `segment-anything` and `opencv-python-headless` automatically if they are missing. For a reproducible setup, installing dependencies explicitly is recommended.

## Data

The notebook uses the Oxford-IIIT Pet dataset:

- Images: `data/images/`
- Trimaps: `data/annotations/trimaps/`

If these folders are absent, the notebook downloads `images.tar.gz` and `annotations.tar.gz` from the Oxford dataset host and extracts them into `data/`.

Set `DATA_SEED` in the settings cell to the last four digits of your student number. The seed reproducibly selects:

- 5 breeds by default;
- 10 images per breed by default.

Report the seed used for the evaluation, because each seed produces a different subset.

## SAM checkpoint

The default model is SAM ViT-B:

```text
data/sam_vit_b_01ec64.pth
```

The notebook downloads this checkpoint automatically if it is missing. Approximate checkpoint sizes:

| SAM model | Checkpoint size |
|---|---|
| `vit_b` | 0.38 GB |
| `vit_l` | 1.25 GB |
| `vit_h` | 2.56 GB |

Changing `SAM_MODEL` requires the corresponding checkpoint and sufficient disk space and memory.

## Running the notebook

1. Open a terminal in the project directory.
2. Start Jupyter:

   ```bash
   jupyter notebook
   ```

3. Open `TP08_completed.ipynb`.
4. Update `DATA_SEED` and, if desired, `DEVICE`, `SAM_MODEL`, `N_PER_BREED`, and `AUTO_POINTS`.
5. Run the notebook from top to bottom.

The notebook expects the working directory to be the project root so that `data/` resolves correctly.

## Key settings

| Setting | Purpose | Default |
|---|---|---|
| `DATA_SEED` | Reproducible breed/image subset | `2026` |
| `DEVICE` | Execution device (`auto`, `cpu`, `cuda`, or `mps`) | `auto` |
| `SAM_MODEL` | SAM model variant | `vit_b` |
| `N_BREEDS` | Number of selected breeds | `5` |
| `N_PER_BREED` | Number of images per breed | `10` |
| `AUTO_POINTS` | SAM automatic-mask sampling grid side length | `16` |

On CPU, the notebook encodes images for SAM and evaluates the selected subset. Runtime depends on available hardware and settings.

## Methods evaluated

The notebook compares:

- **HSV**: segmentation based on HSV color thresholds;
- **Otsu**: thresholding followed by morphological cleaning;
- **SAM click**: SAM prompted with a point selected inside the ground-truth object;
- **SAM box**: SAM prompted with the ground-truth bounding box.

Automatic SAM masks are also generated and inspected.

## Evaluation

Predicted masks are compared with binary ground-truth masks using:

- **IoU**: intersection over union;
- **Dice**: twice the intersection divided by the sum of both mask pixel counts.

The notebook reports mean and median scores, visualizes score distributions, and identifies difficult images with low SAM box IoU.

## Troubleshooting

- **Missing data:** run the download cells or download/extract the Oxford-IIIT Pet archives manually into `data/`.
- **Missing SAM checkpoint:** ensure the checkpoint name matches `SAM_MODEL` and that `data/` is writable.
- **Out of memory:** use `vit_b`, reduce `N_PER_BREED`, or use a CPU with fewer selected images.
- **CUDA errors:** set `DEVICE = 'cpu'` to run on CPU.
- **Incorrect project-relative paths:** start Jupyter in the project root (the directory containing this README).
- **SAM package installation:** if pip installation fails, install Segment Anything from the official repository or use a matching wheel/package for your platform.

## Notes

- The Oxford-IIIT Pet trimap values are interpreted as: `1` pet, `2` background, and `3` boundary/uncertain. The binary ground truth used for evaluation includes pet and boundary pixels.
- SAM inference is performed without model training.
- `yolov8n.pt` and any additional datasets in `data/` belong to other examples/resources and are not part of the TP8 SAM notebook.
