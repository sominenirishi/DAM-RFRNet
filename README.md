# DAM-RFRNet: Dual-Attention and Multi-Scale Residual Feature Refinement Network

An end-to-end deep learning image and video dehazing framework built in PyTorch, featuring a Streamlit web dashboard, desktop evaluation tools, downstream object-detection recovery comparison, ablation/benchmark scripts, and the accompanying research paper package.

## Architecture Highlights

Implemented in [`model.py`](model.py):

- **Unified Atmospheric Scattering Reformulation (`EnhancedKValueModule`)**: Combines a down-sampled (`64x64`) coarse K-estimation pathway with a full-resolution backbone to reconstruct clear radiance via $J(x) = K(x) \cdot I(x) - K(x) + 1.0$.
- **Residual Feature Refinement Block (`ResidualFeatureRefinementBlock` / RFRB)**: Parallel standard ($3 \times 3$) and dilated ($3 \times 3$, dilation $= 2$) convolutions fused via a $1 \times 1$ layer with residual skip connection to recover high-frequency edges.
- **Dual Spatial-Channel Attention (`DualAttentionBlock` / DSCA)**: Sequential channel recalibration (`SEBlock`) and spatial attention (`SpatialAttentionModule`) to handle spatially heterogeneous haze.
- **Baseline Reference (`AODNet`)**: Included for comparative ablation studies.

## Project Structure

```text
minor_dl/
├── app.py                              # Streamlit web UI (image, video, object detection)
├── main.py                             # Desktop GUI launcher for image/video dehazing
├── run_major_project.py                # Standalone desktop dehazing + detection dashboard
├── manual_infer.py                     # File-picker inference with PSNR/SSIM overlay
├── infer.py                            # CLI single-image inference
├── train.py                            # Training pipeline (MS-SSIM + L1 + VGG perceptual loss)
├── model.py                            # DAM_RFRNet, DehazeAttentionNet, AODNet, RFRB, DSCA
├── model_utils.py                      # PSNR, SSIM, and checkpoint utilities
├── dataset.py                          # Paired dataset loaders (DefoggingDataset, KaggleLargeDataset)
├── detection_module.py                 # Downstream object detection comparison (YOLOv8 / Faster R-CNN)
├── video_processor.py                  # Frame-by-frame video dehazing with temporal EMA smoothing
├── custom_dehaze_processor.py          # Modular inference & adaptive post-processing suite
├── evaluate_test_set.py                # Full 20% test-split evaluation script
├── compare_all_3_models.py             # Side-by-side comparison (DAM-RFRNet vs DCP vs baseline)
├── compare_all_4_ablation_models.py    # 4-way ablation comparison (Full, M0, DSCA-only, RFRB-only)
├── checkpoints/                        # Pre-trained model weights (e.g. dam_rfrnet_best.pth)
├── data/                               # Sample hazy/clean demo image pair (image_001.jpg)
├── outputs/                            # Evaluation reports, CSVs, and visual comparison figures
└── DAM_RFRNet_Paper_Package/           # IEEEtran LaTeX manuscript (main.tex), paper.md, figures/
```

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Run the Streamlit Web App
```bash
streamlit run app.py
```

### Run CLI / Sample Image Comparison
```bash
# Single-image CLI inference
python infer.py --image_path ./data/hazy/image_001.jpg --model_path ./checkpoints/dam_rfrnet_best.pth

# Run Model 1 (DAM-RFRNet) on the included sample pair
python run_model1_dam_rfrnet.py ./data/hazy/image_001.jpg

# Compare DAM-RFRNet vs Traditional DCP vs Baseline
python compare_all_3_models.py ./data/hazy/image_001.jpg

# Compare all 4 ablation variants
python compare_all_4_ablation_models.py ./data/hazy/image_001.jpg
```

### Training & Full Test Set Evaluation
Large local datasets (`coco/`, `VOC/`, and full 4,000-pair `data/`) are excluded from Git via `.gitignore`. To train or run the full 800-pair test-split evaluation (`evaluate_test_set.py`), populate `./data/hazy/` and `./data/clean/` with paired images (or run the dataset preparation scripts) and execute:

```bash
python train.py --model_type dam_rfrnet --data_dir ./data --ckpt_dir ./checkpoints --epochs 50
python evaluate_test_set.py --model_path ./checkpoints/dam_rfrnet_best.pth --data_dir ./data
```

## Recorded Evaluation Results

From [`outputs/test_set_evaluation_report.txt`](outputs/test_set_evaluation_report.txt) (800 unseen test image pairs from the 20% split of 4,000 images, CPU inference):

| Metric | Value |
| :--- | :--- |
| Average PSNR | `20.46 dB (+/- 2.34 dB)` (Min: `13.32 dB`, Max: `27.11 dB`) |
| Average SSIM | `0.8462 (+/- 0.0575)` (Min: `0.6148`, Max: `0.9879`) |
| Mean Latency | `31.76 ms/image` (`31.5 FPS`) |

## Authors

- Dr. L. V. Rajani Kumari — Department of ECE, VNRVJIET, Hyderabad, India
- Hanwitha Bandi — Department of ECE, VNRVJIET, Hyderabad, India
- S. Rishi Nandhan — Department of ECE, VNRVJIET, Hyderabad, India
- P. Angel — Department of ECE, VNRVJIET, Hyderabad, India
