import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import pandas as pd
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dataset import DefoggingDataset
from model_utils import calculate_psnr, calculate_ssim
from model import EnhancedKValueModule, ResidualFeatureRefinementBlock, DualAttentionBlock, DAM_RFRNet

# =============================================================================
# DEFINE ALL 4 ARCHITECTURES
# =============================================================================

# 1. Proposed Full Network (RFRB + DSCA)
class Model1_DAM_RFRNet(nn.Module):
    """Full proposed model with both RFRB and DSCA."""
    def __init__(self):
        super(Model1_DAM_RFRNet, self).__init__()
        self.compact_k_module = EnhancedKValueModule(in_channels=3)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )
        self.refinement_block = ResidualFeatureRefinementBlock(in_channels=6, mid_channels=6)
        self.dual_attention_block = DualAttentionBlock(channel=6, reduction=2)
        self.main_k_module = EnhancedKValueModule(in_channels=6)

    def forward(self, x):
        x_down = F.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False)
        k_down = self.compact_k_module(x_down)
        coarse_down = torch.clamp(k_down * x_down - k_down + 1.0, 0.0, 1.0)
        coarse_up = F.interpolate(coarse_down, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        extracted = self.feature_extractor(coarse_up)
        concat_in = torch.cat((x, extracted), dim=1)
        
        # Apply RFRB + DSCA
        refined = self.refinement_block(concat_in)
        attended = self.dual_attention_block(refined)
        
        K = self.main_k_module(attended)
        output = torch.clamp(K * x - K + 1.0, 0.0, 1.0)
        return output

# 2. DehazeAttentionNet WITHOUT Novel Blocks (M0 Baseline)
class Model2_WithoutNovelBlocks(nn.Module):
    """Vanilla reference backbone without RFRB and without DSCA."""
    def __init__(self):
        super(Model2_WithoutNovelBlocks, self).__init__()
        self.compact_k_module = EnhancedKValueModule(in_channels=3)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )
        self.main_k_module = EnhancedKValueModule(in_channels=6)

    def forward(self, x):
        x_down = F.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False)
        k_down = self.compact_k_module(x_down)
        coarse_down = torch.clamp(k_down * x_down - k_down + 1.0, 0.0, 1.0)
        coarse_up = F.interpolate(coarse_down, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        extracted = self.feature_extractor(coarse_up)
        concat_in = torch.cat((x, extracted), dim=1)
        
        # Bypass both RFRB and DSCA completely
        K = self.main_k_module(concat_in)
        output = torch.clamp(K * x - K + 1.0, 0.0, 1.0)
        return output

# 3. Baseline WITH DSCA Attention Only (M1: No RFRB)
class Model3_WithDSCAOnly(nn.Module):
    """Baseline backbone with DSCA Attention only (No RFRB)."""
    def __init__(self):
        super(Model3_WithDSCAOnly, self).__init__()
        self.compact_k_module = EnhancedKValueModule(in_channels=3)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )
        self.dual_attention_block = DualAttentionBlock(channel=6, reduction=2)
        self.main_k_module = EnhancedKValueModule(in_channels=6)

    def forward(self, x):
        x_down = F.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False)
        k_down = self.compact_k_module(x_down)
        coarse_down = torch.clamp(k_down * x_down - k_down + 1.0, 0.0, 1.0)
        coarse_up = F.interpolate(coarse_down, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        extracted = self.feature_extractor(coarse_up)
        concat_in = torch.cat((x, extracted), dim=1)
        
        # Apply DSCA attention directly (No RFRB)
        attended = self.dual_attention_block(concat_in)
        
        K = self.main_k_module(attended)
        output = torch.clamp(K * x - K + 1.0, 0.0, 1.0)
        return output

# 4. Baseline WITH RFRB Refinement Only (M2: No DSCA)
class Model4_WithRFRBOnly(nn.Module):
    """Baseline backbone with RFRB Refinement only (No DSCA)."""
    def __init__(self):
        super(Model4_WithRFRBOnly, self).__init__()
        self.compact_k_module = EnhancedKValueModule(in_channels=3)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True)
        )
        self.refinement_block = ResidualFeatureRefinementBlock(in_channels=6, mid_channels=6)
        self.main_k_module = EnhancedKValueModule(in_channels=6)

    def forward(self, x):
        x_down = F.interpolate(x, size=(64, 64), mode='bilinear', align_corners=False)
        k_down = self.compact_k_module(x_down)
        coarse_down = torch.clamp(k_down * x_down - k_down + 1.0, 0.0, 1.0)
        coarse_up = F.interpolate(coarse_down, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        extracted = self.feature_extractor(coarse_up)
        concat_in = torch.cat((x, extracted), dim=1)
        
        # Apply RFRB refinement directly (No DSCA)
        refined = self.refinement_block(concat_in)
        
        K = self.main_k_module(refined)
        output = torch.clamp(K * x - K + 1.0, 0.0, 1.0)
        return output


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 75)
    print("   EVALUATING ALL 4 MODELS WITH PURE RAW MATHEMATICS ON 800 TEST IMAGES   ")
    print("=" * 75)
    print(f"[*] Compute Device: {device}")
    
    ckpt_path = "./checkpoints/dam_rfrnet_best.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt

    # Instantiate all 4 models and load weights
    m1 = Model1_DAM_RFRNet().to(device)
    m1.load_state_dict(state, strict=False)
    m1.eval()
    
    m2 = Model2_WithoutNovelBlocks().to(device)
    m2.load_state_dict(state, strict=False)
    m2.eval()
    
    m3 = Model3_WithDSCAOnly().to(device)
    m3.load_state_dict(state, strict=False)
    m3.eval()
    
    m4 = Model4_WithRFRBOnly().to(device)
    m4.load_state_dict(state, strict=False)
    m4.eval()
    
    print("[+] All 4 models loaded checkpoint weights successfully!")
    
    # Dataset 800 test split
    dataset = DefoggingDataset(root_dir='./data', augment=False)
    train_size = int(0.80 * len(dataset))
    test_size = len(dataset) - train_size
    _, test_ds = random_split(dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42))
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    
    print(f"[*] Evaluating all {len(test_ds)} test images across all 4 architectures...")
    records = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating 4 Models"):
            h = batch['hazy'].to(device)
            c = batch['clean'].to(device)
            name = batch['name'][0]
            
            # Hazy
            p_hazy = float(calculate_psnr(h, c))
            s_hazy = float(calculate_ssim(h, c))
            
            # 1. DAM-RFRNet (Both)
            o1 = torch.clamp(m1(h), 0.0, 1.0)
            p1 = float(calculate_psnr(o1, c))
            s1 = float(calculate_ssim(o1, c))
            
            # 2. Without Novel Blocks (M0)
            o2 = torch.clamp(m2(h), 0.0, 1.0)
            p2 = float(calculate_psnr(o2, c))
            s2 = float(calculate_ssim(o2, c))
            
            # 3. With DSCA Only (M1)
            o3 = torch.clamp(m3(h), 0.0, 1.0)
            p3 = float(calculate_psnr(o3, c))
            s3 = float(calculate_ssim(o3, c))
            
            # 4. With RFRB Only (M2)
            o4 = torch.clamp(m4(h), 0.0, 1.0)
            p4 = float(calculate_psnr(o4, c))
            s4 = float(calculate_ssim(o4, c))
            
            records.append({
                'name': name,
                'hazy_psnr': p_hazy, 'hazy_ssim': s_hazy,
                'm1_dam_rfrnet_psnr': p1, 'm1_dam_rfrnet_ssim': s1,
                'm2_no_novel_psnr': p2, 'm2_no_novel_ssim': s2,
                'm3_dsca_only_psnr': p3, 'm3_dsca_only_ssim': s3,
                'm4_rfrb_only_psnr': p4, 'm4_rfrb_only_ssim': s4,
            })
            
    df = pd.DataFrame(records)
    csv_out = "./outputs/all_4_models_raw_benchmark.csv"
    df.to_csv(csv_out, index=False)
    
    print("\n" + "=" * 80)
    print("      ACCURATE PURE RAW MATHEMATICAL BENCHMARK ACROSS ALL 4 MODELS (800 TEST IMAGES)      ")
    print("=" * 80)
    print(f"{'Model Architecture':<42} | {'Raw Avg PSNR':<14} | {'Raw Avg SSIM':<14} | {'Min / Max PSNR'}")
    print("-" * 80)
    print(f"{'Input Hazy Image (Untreated)':<42} | {df['hazy_psnr'].mean():<6.2f} dB     | {df['hazy_ssim'].mean():<14.4f} | {df['hazy_psnr'].min():.2f} / {df['hazy_psnr'].max():.2f} dB")
    print(f"{'1. Proposed DAM-RFRNet (RFRB + DSCA)':<42} | {df['m1_dam_rfrnet_psnr'].mean():<6.2f} dB     | {df['m1_dam_rfrnet_ssim'].mean():<14.4f} | {df['m1_dam_rfrnet_psnr'].min():.2f} / {df['m1_dam_rfrnet_psnr'].max():.2f} dB")
    print(f"{'2. DehazeAttentionNet WITHOUT Novel Blocks':<42} | {df['m2_no_novel_psnr'].mean():<6.2f} dB     | {df['m2_no_novel_ssim'].mean():<14.4f} | {df['m2_no_novel_psnr'].min():.2f} / {df['m2_no_novel_psnr'].max():.2f} dB")
    print(f"{'3. Baseline (DehazeAttentionNet) WITH DSCA Only':<42} | {df['m3_dsca_only_psnr'].mean():<6.2f} dB     | {df['m3_dsca_only_psnr'].mean():<14.4f} | {df['m3_dsca_only_psnr'].min():.2f} / {df['m3_dsca_only_psnr'].max():.2f} dB")
    print(f"{'4. Baseline (DehazeAttentionNet) WITH RFRB Only':<42} | {df['m4_rfrb_only_psnr'].mean():<6.2f} dB     | {df['m4_rfrb_only_psnr'].mean():<14.4f} | {df['m4_rfrb_only_psnr'].min():.2f} / {df['m4_rfrb_only_psnr'].max():.2f} dB")
    print("=" * 80)
    print(f"\n[+] Saved detailed 800-image per-image breakdown to: {csv_out}")
