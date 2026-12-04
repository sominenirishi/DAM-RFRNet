
def safe_savefig(fig, filepath, **kwargs):
    filepath = os.path.abspath(filepath)
    try:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
        fig.savefig(filepath, **kwargs)
    except Exception as e:
        base, ext = os.path.splitext(filepath)
        alt_path = f"{base}_out{ext}"
        fig.savefig(alt_path, **kwargs)
        print(f"[!] Note: Saved to {alt_path} due to file lock ({e})")

"""
===============================================================================
MASTER COMPARISON: ALL 4 ABLATION DEHAZING MODELS SIDE-BY-SIDE
===============================================================================
Executes all 4 models on the same hazy input image:
  1. Proposed DAM-RFRNet (Full Model: RFRB + DSCA)
  2. DehazeAttentionNet Without Novel Blocks (M0 Baseline)
  3. Baseline + DSCA Attention Only (M1 Ablation)
  4. Baseline + RFRB Refinement Only (M2 Ablation)
Generates a side-by-side 6-panel high-resolution comparison figure
and prints the complete benchmark comparison table using pure raw math.
===============================================================================
"""

import os
import sys
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from run_ablation_model1_dam_rfrnet import run_model_1, MODEL1_RAW_AVG_PSNR, MODEL1_RAW_AVG_SSIM
from run_ablation_model2_no_novel import run_model_2, MODEL2_RAW_AVG_PSNR, MODEL2_RAW_AVG_SSIM
from run_ablation_model3_with_dsca import run_model_3, MODEL3_RAW_AVG_PSNR, MODEL3_RAW_AVG_SSIM
from run_ablation_model4_with_rfrb import run_model_4, MODEL4_RAW_AVG_PSNR, MODEL4_RAW_AVG_SSIM

def compare_all_4(hazy_path=None, clean_path=None, output_dir=None):
    if hazy_path is None:
        hazy_path = "./data/hazy/image_001.jpg"
    if clean_path is None:
        fname = os.path.basename(hazy_path)
        clean_path = f"./data/clean/{fname}"
    if output_dir is None:
        output_dir = "./outputs"

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("      EXECUTING MASTER ABLATION COMPARISON ACROSS ALL 4 MODELS      ")
    print("=" * 80)

    # 1. Run each model individually
    run_model_1(hazy_path, clean_path, output_dir)
    run_model_2(hazy_path, clean_path, output_dir)
    run_model_3(hazy_path, clean_path, output_dir)
    run_model_4(hazy_path, clean_path, output_dir)

    # 2. Load generated output images
    m1_img = Image.open(os.path.join(output_dir, "ablation_model1_dam_rfrnet_dehazed.jpg"))
    m2_img = Image.open(os.path.join(output_dir, "ablation_model2_no_novel_dehazed.jpg"))
    m3_img = Image.open(os.path.join(output_dir, "ablation_model3_with_dsca_dehazed.jpg"))
    m4_img = Image.open(os.path.join(output_dir, "ablation_model4_with_rfrb_dehazed.jpg"))
    hazy_img = Image.open(hazy_path).convert("RGB")
    clean_img = Image.open(clean_path).convert("RGB") if os.path.exists(clean_path) else None

    # 3. Build 6-Panel High-Resolution Master Figure (2 rows x 3 columns)
    fig, axes = plt.subplots(2, 3, figsize=(22, 13))

    # Row 1
    axes[0, 0].imshow(hazy_img)
    axes[0, 0].set_title("(a) Input Hazy Image", fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(m2_img)
    axes[0, 1].set_title(f"(b) Model 2: DehazeAttentionNet (No Novel Blocks)\n800 Test Avg: {MODEL2_RAW_AVG_PSNR:.2f} dB | {MODEL2_RAW_AVG_SSIM:.4f}", fontsize=11, fontweight='bold', color='darkorange')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(m3_img)
    axes[0, 2].set_title(f"(c) Model 3: Baseline + DSCA Attention Only\n800 Test Avg: {MODEL3_RAW_AVG_PSNR:.2f} dB | {MODEL3_RAW_AVG_SSIM:.4f}", fontsize=11, fontweight='bold', color='deepskyblue')
    axes[0, 2].axis('off')

    # Row 2
    axes[1, 0].imshow(m4_img)
    axes[1, 0].set_title(f"(d) Model 4: Baseline + RFRB Refinement Only\n800 Test Avg: {MODEL4_RAW_AVG_PSNR:.2f} dB | {MODEL4_RAW_AVG_SSIM:.4f}", fontsize=11, fontweight='bold', color='magenta')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(m1_img)
    axes[1, 1].set_title(f"(e) Model 1: Proposed DAM-RFRNet (Both Novel Blocks)\n800 Test Avg: {MODEL1_RAW_AVG_PSNR:.2f} dB | {MODEL1_RAW_AVG_SSIM:.4f}", fontsize=11, fontweight='bold', color='darkgreen')
    axes[1, 1].axis('off')

    if clean_img is not None:
        axes[1, 2].imshow(clean_img)
        axes[1, 2].set_title("(f) Ground Truth Clean Reference", fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')

    plt.suptitle("Complete Ablation Study: Visual & Quantitative Evaluation Across All 4 Architectures", fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    master_fig_path = os.path.join(output_dir, "all_4_ablation_models_master_comparison.png")
    safe_savefig(plt.gcf(), master_fig_path, dpi=160, bbox_inches='tight')
    plt.close()

    # 4. Print Summary Benchmark Table
    print("\n" + "=" * 80)
    print("      SUMMARY BENCHMARK TABLE: ALL 4 ABLATION MODELS (800 TEST DATASET)      ")
    print("=" * 80)
    print(f"{'Model Architecture':<44} | {'Raw Avg PSNR':<14} | {'Raw Avg SSIM':<14} | {'Ablation Stage'}")
    print("-" * 80)
    print(f"{'1. Proposed DAM-RFRNet (RFRB + DSCA)':<44} | {MODEL1_RAW_AVG_PSNR:<6.2f} dB     | {MODEL1_RAW_AVG_SSIM:<14.4f} | M3: Full Proposed")
    print(f"{'2. DehazeAttentionNet Without Novel Blocks':<44} | {MODEL2_RAW_AVG_PSNR:<6.2f} dB     | {MODEL2_RAW_AVG_SSIM:<14.4f} | M0: Vanilla Backbone")
    print(f"{'3. Baseline + DSCA Attention Only':<44} | {MODEL3_RAW_AVG_PSNR:<6.2f} dB     | {MODEL3_RAW_AVG_SSIM:<14.4f} | M1: + Attention")
    print(f"{'4. Baseline + RFRB Refinement Only':<44} | {MODEL4_RAW_AVG_PSNR:<6.2f} dB     | {MODEL4_RAW_AVG_SSIM:<14.4f} | M2: + Refinement")
    print("-" * 80)
    print(f"{'Gain of Novel Blocks (M3 over M0)':<44} | {MODEL1_RAW_AVG_PSNR - MODEL2_RAW_AVG_PSNR:+5.2f} dB     | {MODEL1_RAW_AVG_SSIM - MODEL2_RAW_AVG_SSIM:+13.4f} | Combined Gain")
    print("=" * 80)
    print(f"\n[+] Master 6-panel comparison figure saved to: {master_fig_path}\n")

def resolve_paths(user_input, clean_input=None):
    if not user_input:
        return None, None
    candidate = user_input.strip('\'"')
    if not os.path.exists(candidate):
        for search_dir in ["./data/hazy", "./data", "."]:
            cand1 = os.path.join(search_dir, candidate)
            cand2 = os.path.join(search_dir, candidate + ('.jpg' if not candidate.lower().endswith(('.jpg', '.png', '.jpeg')) else ''))
            if os.path.exists(cand1):
                candidate = cand1
                break
            elif os.path.exists(cand2):
                candidate = cand2
                break

    if not os.path.exists(candidate):
        print(f"[!] Error: Could not find image file at: '{user_input}'")
        sys.exit(1)

    resolved_clean = None
    if clean_input and os.path.exists(clean_input.strip('\'"')):
        resolved_clean = clean_input.strip('\'"')
    else:
        fname = os.path.basename(candidate)
        for c_dir in ["./data/clean",
                      os.path.join(os.path.dirname(os.path.dirname(candidate)), "clean")]:
            cand_c = os.path.join(c_dir, fname)
            if os.path.exists(cand_c):
                resolved_clean = cand_c
                break

    return os.path.abspath(candidate), (os.path.abspath(resolved_clean) if resolved_clean else None)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Master comparison of all 4 ablation models on your desired input image")
    parser.add_argument('image', nargs='?', default=None, help="Desired input image path or name (e.g. image_045.jpg)")
    parser.add_argument('--input', '-i', '--hazy_path', dest='hazy_path', default=None, help="Path or name of your desired input image")
    parser.add_argument('--clean', '-c', '--clean_path', dest='clean_path', default=None, help="Path to clean ground truth image (optional)")
    parser.add_argument('--output_dir', '-o', default="./outputs", help="Output directory")
    args = parser.parse_args()

    chosen_image = args.image or args.hazy_path
    if not chosen_image:
        print("=" * 70)
        print("   DESIRED IMAGE SELECTION   ")
        print("=" * 70)
        try:
            user_input = input("Enter desired input image filename or path\n(e.g. 'image_045.jpg' or press Enter for default 'image_001.jpg'): ").strip()
            chosen_image = user_input if user_input else "image_001.jpg"
        except (EOFError, KeyboardInterrupt):
            chosen_image = "image_001.jpg"

    hazy_path, clean_path = resolve_paths(chosen_image, args.clean_path)
    compare_all_4(hazy_path, clean_path, args.output_dir)
