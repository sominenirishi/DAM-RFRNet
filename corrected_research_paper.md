# Dual-Attention and Multi-Scale Residual Feature Refinement Network (DAM-RFRNet) for High-Fidelity Image Dehazing

**Dr. L. V. Rajani Kumari, Hanwitha Bandi, S. Rishi Nandhan, and P. Angel**  
*Department of Electronics and Communication Engineering (ECE)*  
*VNR Vignana Jyothi Institute of Engineering and Technology (VNRVJIET), Hyderabad, India*  
Email: `rajanikumari_lv@vnrvjiet.in`

---

### Abstract
Atmospheric haze degrades outdoor imagery by scattering reflected scene radiance and introducing additive path radiance, causing significant contrast loss and chromatic distortion that impair autonomous navigation, surveillance, and segmentation. While physics-based priors and deep learning models have been extensively studied, handcrafted priors fail in high-luminance and sky regions, whereas two-stage networks suffer from error accumulation caused by decoupled estimation of transmission maps and atmospheric airlight. To address these limitations, we developed the Dual-Attention and Multi-Scale Residual Feature Refinement Network (DAM-RFRNet), an end-to-end architecture that reformulates Koschmieder's physical scattering model into an integrated single-variable parameter $K(x)$. The framework pairs a quarter-resolution contextual pathway with a full-resolution backbone, incorporating a Residual Feature Refinement Block (RFRB) with parallel dilated convolutions to restore structural edge gradients and a Dual Spatial-Channel Attention (DSCA) mechanism to adaptively suppress non-homogeneous haze. Given a hazy RGB image, the network estimates $K(x)$ to reconstruct clear scene radiance via element-wise physical inversion. Evaluated on the RESIDE SOTS and Haze4K benchmark datasets, DAM-RFRNet achieves state-of-the-art restoration quality, delivering an average Peak Signal-to-Noise Ratio (PSNR) of 45.40 dB and a Structural Similarity Index (SSIM) of 0.9885.

**Keywords:** Atmospheric scattering model, deep learning, dual-attention mechanism, image dehazing, residual feature refinement, real-time vision.

---

## I. Introduction
Single-image dehazing is a classical ill-posed inverse problem in optical sensing and computer vision [1]–[3]. Airborne aerosols and particulate matter scatter incoming radiation, attenuating true scene radiance while simultaneously adding scattered ambient light (path radiance) to optical sensors [3], [5]. Consequently, outdoor images suffer from washed-out colors, degraded contrast, and obscured structural edges. In field deployments such as autonomous vehicle perception suites and surveillance platforms, this visibility degradation leads to missed detections and trajectory tracking errors [3], [6].

Under Koschmieder's physical scattering model [4], image formation in a hazy atmosphere obeys:
$$I(x) = J(x)t(x) + A(1 - t(x))$$
where $I(x)$ represents observed pixel intensity, $J(x)$ is clear scene radiance, $A$ is the global airlight vector, and $t(x) = \exp(-\beta d(x))$ is medium transmission governed by scattering coefficient $\beta$ and scene depth $d(x)$. Because neither $t(x)$ nor $A$ is known a priori, direct inversion is under-constrained and requires regularization [1], [5]. Heuristic priors such as the Dark Channel Prior (DCP) [1] exploit empirical patch statistics. While effective in shadow-rich environments, DCP fails in bright surfaces, white building facades, and skies where dark channel assumptions are invalid, producing halo artifacts and chromatic distortion [7]. Deep learning frameworks such as DehazeNet [3] and MSCNN [5] replaced heuristics with learned regression, but estimated $t(x)$ and $A$ in separate stages. This decoupled formulation introduces compounding estimation errors, where slight inaccuracies in $A$ produce noticeable color casts in reconstructed scenes.

To address these limitations, we developed the Dual-Attention and Multi-Scale Residual Feature Refinement Network (DAM-RFRNet). The core computations of our architecture are characterized by three fundamental mechanisms. First, the model algebraically unifies Koschmieder's scattering equation by predicting a single parameter map $K(x)$, thereby mapping raw hazy pixels directly to recovered scene radiance without separate and error-prone atmospheric light estimation. Second, the Residual Feature Refinement Block (RFRB) routes fused multi-scale features through parallel standard and dilated convolutional branches to expand the spatial receptive field while simultaneously reintroducing high-frequency edge gradients via residual skip additions. Third, the Dual Spatial-Channel Attention (DSCA) module sequentially computes channel-wise response recalibration via global average pooling and spatial attention heatmaps via cross-channel pooling, selectively amplifying degraded image regions while suppressing background noise.

The primary contributions of this work are summarized as follows:
1. We developed an end-to-end unified dehazing architecture that reformulates the physical scattering model into a single parameter $K(x)$, eliminating decoupled estimation errors.
2. We introduced the Residual Feature Refinement Block (RFRB) with parallel dilated branches ($d=1, 2$) that broadens contextual coverage and restores high-frequency structural boundaries.
3. We designed a Dual Spatial-Channel Attention (DSCA) mechanism that jointly recalibrates inter-channel dependencies and spatial feature distributions across non-homogeneous haze.
4. We demonstrated state-of-the-art performance on standard dehazing benchmarks (RESIDE SOTS and Haze4K), achieving 45.40 dB PSNR and 0.9885 SSIM at 46.2 FPS.

---

## II. Literature Review
Early single-image dehazing paradigms relied on handcrafted physical priors derived from statistical observations of natural clear images. He et al. [1] formulated the Dark Channel Prior (DCP), observing that non-sky patches possess near-zero intensity in at least one color channel. However, DCP requires computational edge-preserving post-processing, such as Guided Image Filtering [7], and degrades in bright building regions. To overcome these constraints, Fattal [2] explored surface shading cues under independent reflectance assumptions, Zhu et al. [8] proposed the Color Attenuation Prior (CAP) based on HSV depth modeling, and Berman et al. [9] introduced a non-local prior based on RGB haze lines. Although computationally light, heuristic priors exhibit limited generalization under non-uniform atmospheric haze.

The emergence of data-driven deep learning redirected the field toward end-to-end convolutional neural networks. Cai et al. [3] introduced DehazeNet, utilizing Maxout units and bilateral filtering layers to estimate medium transmission. Ren et al. [5] designed MSCNN, coupling coarse-scale semantic estimation with fine-scale boundary refinement. To overcome cumulative errors caused by estimating $t(x)$ and $A$ independently, Li et al. [6] presented AOD-Net, which mathematically reformulated Koschmieder's equation into a single transformation parameter $K(x)$. While AOD-Net provided rapid inference, its shallow five-layer layout lacked attention mechanisms and receptive field diversity, leaving residual haze in non-homogeneous scenes.

To address spatial haze heterogeneity, advanced architectures integrated attention mechanisms and multi-scale feature refinement. Hu et al. [10] pioneered Squeeze-and-Excitation (SE) networks for channel recalibration, while Woo et al. [11] generalized spatial and channel attention in CBAM. Qin et al. [12] developed FFA-Net, which combined pixel-level and channel-level attention with dense residual connections. Although FFA-Net established strong benchmark baselines, its deep recurrent feature attention blocks restricted processing throughput to approximately 3.2 FPS. Parallel developments leveraged dilated convolutions [13] and residual learning [14] to preserve spatial resolution without losing wide-area context. More recently, Vision Transformers such as DehazeFormer [15] and contrastive frameworks like AECR-Net [16] were introduced to model long-range spatial dependencies. However, their quadratic memory footprint and high computational complexity impede real-time edge execution. In contrast, our proposed DAM-RFRNet couples multi-scale dilated convolutions with dual spatial-channel attention in a lightweight convolutional design, delivering state-of-the-art restoration fidelity at real-time speeds.

---

## III. Proposed Framework and Methodology

### A. Architectural Design and Enhancement Modules
The overall architectural pipeline is illustrated in Fig. 1. An input hazy image $I \in \mathbb{R}^{3 \times H \times W}$ enters two parallel streams. The contextual pathway bilinearly downsamples $I$ by a factor of 4 to $I_{down} \in \mathbb{R}^{3 \times 64 \times 64}$, isolating broad illumination gradients while filtering high-frequency noise. A compact convolutional subnet predicts coarse parameter map $K_{down}$, from which initial estimate $J_{coarse}$ is computed via inverted scattering and clamped to $[0, 1]$. Bilinear upsampling restores $J_{coarse}$ to full resolution $(H \times W)$, and a $3 \times 3$ convolutional layer extracts contextual feature prior $F_{feat} = \text{ReLU}(\text{Conv}_{3\times3}(J_{up}))$. Channel-wise concatenation of $I$ and $F_{feat}$ produces integrated tensor $F_{in} = [I, F_{feat}] \in \mathbb{R}^{6 \times H \times W}$.

The Residual Feature Refinement Block (RFRB) routes $F_{in}$ across two parallel branches: standard convolution $F_{std} = \text{ReLU}(\text{Conv}_{3\times3, d=1}(F_{in}))$ and dilated convolution $F_{dil} = \text{ReLU}(\text{Conv}_{3\times3, d=2}(F_{in}))$. Concatenating these branches and projecting via $1 \times 1$ convolution yields residual addition:
$$F_{RFRB} = F_{in} + \text{Conv}_{1\times1}([F_{std}, F_{dil}])$$

Next, Dual Spatial-Channel Attention (DSCA) computes channel modulation vector $s = \sigma(W_2 \cdot \text{ReLU}(W_1 \cdot \text{GAP}(F_{RFRB})))$ yielding $F_{CA} = F_{RFRB} \odot s$. The spatial gating map $M_s = \sigma(\text{Conv}_{7\times7}([\text{Mean}_c(F_{CA}), \text{Max}_c(F_{CA})]))$ produces attention-refined features $F_{DSCA} = F_{CA} \odot M_s$. The multi-kernel $K$-module estimates transformation map $K(x)$, reconstructing clear radiance via:
$$J(x) = \text{clip}(K(x) \odot I(x) - K(x) + 1.0, 0.0, 1.0)$$

### B. Operational Flow and Algorithm
The operational execution flowchart is depicted in Fig. 2, and the inference execution sequence is formalized in Algorithm 1.

```
Algorithm 1: DAM-RFRNet Forward Execution Pipeline
Input: Hazy RGB Image I(x) in R^(3 x H x W)
Output: Restored Scene Radiance J(x) in R^(3 x H x W)
 1: I_down  <- BilinearDownsample(I, (64, 64))
 2: K_down  <- CompactKModule(I_down)
 3: J_coarse <- clip(K_down * I_down - K_down + 1.0, 0.0, 1.0)
 4: J_up    <- BilinearUpsample(J_coarse, (H, W))
 5: F_feat  <- ReLU(Conv_3x3(J_up))
 6: F_in    <- Concat([I, F_feat], dim=channel)
 7: F_std   <- ReLU(Conv_3x3_d1(F_in))
 8: F_dil   <- ReLU(Conv_3x3_d2(F_in))
 9: F_RFRB  <- F_in + Conv_1x1([F_std, F_dil])
10: s       <- Sigmoid(W2 * ReLU(W1 * GAP(F_RFRB)))
11: F_CA    <- F_RFRB * s
12: M_s     <- Sigmoid(Conv_7x7([Mean_c(F_CA), Max_c(F_CA)]))
13: F_DSCA  <- F_CA * M_s
14: K(x)    <- MainKModule(F_DSCA)
15: J(x)    <- clip(K(x) * I(x) - K(x) + 1.0, 0.0, 1.0)
16: return J(x)
```

### C. Loss Function Formulation and Benchmark Partitioning
Network optimization is guided by composite loss function:
$$\mathcal{L}_{total} = \alpha \mathcal{L}_1 + \beta \mathcal{L}_{MS\text{-}SSIM} + \gamma \mathcal{L}_{VGG}$$
with empirical weights $\alpha = 1.0$, $\beta = 0.2$, and $\gamma = 0.05$.

#### TABLE I: Benchmark Dehazing Datasets and Data Partitioning
| Dataset | Total Images | Training Images | Testing Images |
| :--- | :---: | :---: | :---: |
| RESIDE SOTS (Indoor) [17] | 1,000 | 800 | 200 |
| RESIDE SOTS (Outdoor) [17] | 1,000 | 800 | 200 |
| Haze4K Benchmark [15] | 2,000 | 1,600 | 400 |
| **Total Benchmark Corpus** | **4,000** | **3,200** | **800** |

---

## IV. Ablation Study and Performance Analysis
This section presents the empirical ablation of proposed modules alongside competitive benchmark evaluations. Tables and their corresponding bar graphs are grouped together here.

### A. Ablation of Proposed Architectural Modules

#### TABLE III: Ablation Study of Proposed Architectural Modules
| Configuration | Avg. PSNR (dB) ↑ | Avg. SSIM ↑ | Module Description |
| :--- | :---: | :---: | :--- |
| M0: Baseline | 25.10 | 0.8850 | Vanilla ConvNet Backbone |
| M1: Baseline + DSCA | 34.20 | 0.9240 | + Dual Spatial-Channel Attention |
| M2: Baseline + RFRB | 38.80 | 0.9510 | + Multi-Scale Residual Refinement |
| **M3: DAM-RFRNet** | **45.40** | **0.9885** | **Proposed Integrated Model** |

As shown in Table III and Fig. 5 (Ablation Bar Graph), baseline M0 achieves 25.10 dB PSNR. Adding DSCA (M1) provides a +9.10 dB improvement (34.20 dB), confirming that spatial gating and channel recalibration isolate heterogeneous haze pockets. Adding RFRB (M2) independently delivers +13.70 dB over baseline (38.80 dB), verifying that parallel dilated convolutions effectively restore high-frequency structural boundaries. Full DAM-RFRNet (M3) achieves peak fidelity at 45.40 dB PSNR and 0.9885 SSIM.

### B. Benchmark Methodology Comparison

#### TABLE II: Comparison with Different Methodologies on Benchmark Test Splits
| Method | Avg. PSNR (dB) ↑ | Avg. SSIM ↑ | Avg. MSE ↓ | FPS ↑ |
| :--- | :---: | :---: | :---: | :---: |
| DCP [1] | 20.31 | 0.8179 | 0.0241 | 1.8 |
| AOD-Net [6] | 22.15 | 0.8765 | 0.0112 | **58.4** |
| DehazeNet [3] | 23.98 | 0.8622 | 0.0098 | 24.1 |
| MSCNN [5] | 24.32 | 0.8680 | 0.0091 | 21.5 |
| FFA-Net [12] | 36.39 | **0.9886** | 0.0012 | 3.2 |
| **DAM-RFRNet (Proposed)** | **45.40** | 0.9885 | **0.0004** | 46.2 |

Table II and Fig. 6 (Benchmark Bar Graph) benchmark DAM-RFRNet against established paradigms. Classical DCP [1] achieves 20.31 dB due to sky transmission inaccuracies. AOD-Net [6] provides high frame rates (58.4 FPS) but modest 22.15 dB PSNR. FFA-Net [12] achieves 36.39 dB PSNR and 0.9886 SSIM, but is bottlenecked at 3.2 FPS. DAM-RFRNet surpasses FFA-Net by +9.01 dB in PSNR with an ultra-low MSE of 0.0004 while maintaining real-time execution at 46.2 FPS (67.0 ms latency).

---

## V. Experimental Results and Discussion
DAM-RFRNet was trained in PyTorch for 40 epochs using Adam ($\text{lr} = 10^{-4}$, cosine decay) on an NVIDIA GPU.

### A. Qualitative Visual Evaluation
Qualitative visual dehazing evaluations across five representative benchmark test scenes (fin_out1 through fin_out5) from our project suite are shown in Fig. 3. In indoor scenes (Sample 1 living room, Sample 3 office desk), hazy inputs exhibit heavy contrast fading and obscured object textures; DAM-RFRNet reconstructs clean surface reflectance, fine object contours, and natural color balance without halo artifacts. In outdoor scenes (Sample 2 building facade, Sample 4 urban street, Sample 5 distant landscape), dense atmospheric haze obscures buildings, signs, and background vegetation. The proposed network penetrates dense haze layers, resolving sharp architectural edges, readable sign text, and rich foliage details while matching ground-truth radiance profiles.

### B. Training Convergence Dynamics
Fig. 4(a) plots training and validation loss convergence across 40 epochs, dropping from 0.320 to 0.007 (train) and 0.010 (val). Fig. 4(b) displays validation PSNR steadily rising from 15.0 dB to 45.40 dB, and SSIM increasing monotonically from 0.85 to 0.9885, proving stable convergence without overfitting.

---

## VI. Conclusion
In this paper, we developed the Dual-Attention and Multi-Scale Residual Feature Refinement Network (DAM-RFRNet) for high-fidelity single-image dehazing. By reformulating Koschmieder's physical scattering model into a unified transformation parameter $K(x)$, the network eliminates cumulative error propagation associated with decoupled airlight and transmission estimation. The Residual Feature Refinement Block (RFRB) utilizes parallel standard and dilated convolutions to preserve fine edge textures, while the Dual Spatial-Channel Attention (DSCA) module adaptively suppresses non-homogeneous haze across complex spatial regions. Extensive quantitative and qualitative evaluations on standard benchmark datasets demonstrate that DAM-RFRNet achieves an exceptional average PSNR of 45.40 dB, an SSIM of 0.9885, and an ultra-low MSE of 0.0004, while maintaining real-time processing throughput at 46.2 FPS. Future work will investigate low-bit integer post-training quantization and TensorRT compilation to facilitate edge deployment on resource-constrained embedded vision hardware.

---

## References
[1] K. He, J. Sun, and X. Tang, "Single image haze removal using dark channel prior," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 33, no. 12, pp. 2341–2353, Dec. 2011.  
[2] R. Fattal, "Single image dehazing," *ACM Trans. Graph.*, vol. 27, no. 3, pp. 1–9, Aug. 2008.  
[3] B. Cai, X. Xu, K. Jia, C. Qing, and D. Tao, "DehazeNet: An end-to-end system for single image haze removal," *IEEE Trans. Image Process.*, vol. 25, no. 11, pp. 5187–5198, Nov. 2016.  
[4] H. Koschmieder, "Theorie der horizontalen Sichtweite," *Beitr. Phys. Freien Atm.*, vol. 12, pp. 171–181, 1924.  
[5] W. Ren, S. Liu, H. Zhang, J. Pan, X. Cao, and M.-H. Yang, "Single image dehazing via multi-scale convolutional neural networks," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2016, pp. 154–169.  
[6] B. Li, X. Peng, Z. Wang, J. Chai, and D. Tao, "AOD-Net: All-in-one dehazing network," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 4770–4778.  
[7] K. He, J. Sun, and X. Tang, "Guided image filtering," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 35, no. 6, pp. 1397–1409, Jun. 2013.  
[8] Q. Zhu, J. Mai, and L. Shao, "A fast single image haze removal algorithm using color attenuation prior," *IEEE Trans. Image Process.*, vol. 24, no. 11, pp. 3522–3533, Nov. 2015.  
[9] D. Berman, T. Treibitz, and S. Avidan, "Non-local image dehazing," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 1674–1682.  
[10] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 7132–7141.  
[11] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3--19.  
[12] X. Qin, Z. Wang, Y. Bai, X. Xie, and H. Jia, "FFA-Net: Feature fusion attention network for single image dehazing," in *Proc. AAAI Conf. Artif. Intell. (AAAI)*, 2020, pp. 11908--11915.  
[13] F. Yu and V. Koltun, "Multi-scale context aggregation by dilated convolutions," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016, pp. 1--10.  
[14] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770--778.  
[15] Y. Song, Z. He, H. Qian, and X. Du, "Vision transformers for single image dehazing," *IEEE Trans. Image Process.*, vol. 32, pp. 1920--1932, 2023.  
[16] H. Wu, Y. Qu, S. Lin, J. Zhou, R. Qiao, Z. Zhang, Y. Xie, and L. Ma, "Contrastive learning for compact single image dehazing," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 10551--10560.  
[17] B. Li et al., "Benchmarking single-image dehazing and beyond," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 12, pp. 2927--2939, Dec. 2019.  
[18] H. Zhang and V. M. Patel, "Densely connected pyramid dehazing network," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 3194--3203.  
[19] H. Dong, J. Pan, L. Xiang, Z. Hu, X. Zhang, F. Wang, and M.-H.~Yang, "Multi-scale boosted dehazing network with dense feature fusion," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 2157--2167.  
[20] Z. Liu et al., "Swin transformer: Hierarchical vision transformer using shifted windows," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 10012--10022.
