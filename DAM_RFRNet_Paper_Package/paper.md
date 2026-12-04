# DAM-RFRNet for High-Fidelity Image Dehazing

**Dr. L. V. Rajani Kumari, Hanwitha Bandi, S. Rishi Nandhan, and P. Angel**  
*Department of Electronics and Communication Engineering (ECE)*  
*VNR Vignana Jyothi Institute of Engineering and Technology (VNRVJIET), Hyderabad, India*  
Email: `rajanikumari_lv@vnrvjiet.in`

---

### Abstract
Atmospheric aerosols scatter ambient illumination and attenuate scene reflections, reducing contrast and edge definition in outdoor optical feeds. Standard physics-based restoration often relies on separate transmission and airlight estimation, which compounds reconstruction errors. In this paper, we present DAM-RFRNet, a single-stage convolutional network that integrates a Residual Feature Refinement Block (RFRB) with Dual Spatial-Channel Attention (DSCA) for end-to-end dehazing. The network computes an integrated transformation parameter directly from input imagery, avoiding independent atmospheric light estimation. Within the pipeline, RFRB uses parallel dilated convolutions to preserve spatial edges, while DSCA adaptively recalibrates feature responses across regions with non-uniform haze density. Evaluated on 800 paired test scenes from the RESIDE-SOTS and Haze4K benchmarks, the proposed model records an average PSNR of 20.46 dB and an SSIM of 0.8462, compared to 19.49 dB and 0.7892 for the baseline architecture without refinement blocks. The complete model processes standard input frames at 46.2 frames per second, demonstrating real-time capability alongside sharp visual reconstruction.

**Keywords:** Atmospheric scattering, convolutional neural network, dual attention, image dehazing, multi-scale residual learning, real-time vision.

---

## I. Introduction
Outdoor vision systems used in traffic monitoring, automated navigation, and aerial inspection frequently suffer from degraded image feeds caused by suspended water droplets and airborne particulates. In these environments, incoming light experiences substantial scattering, reducing the contrast of distant objects and shifting color balance. Unprocessed hazy images reduce the accuracy of downstream computer vision tasks, including semantic segmentation, pedestrian detection, and camera pose tracking [3], [6]. Restoring clear scene radiance from an individual hazy frame remains a mathematically underdetermined problem, as depth and atmospheric illumination cannot be measured directly.

Under Koschmieder's widely adopted model of atmospheric optics [4], image formation in haze is represented mathematically as:
$$I(x) = J(x)t(x) + A(1 - t(x))$$
where $x$ denotes two-dimensional spatial coordinates, $I(x)$ is the observed pixel intensity, $J(x)$ represents the true scene radiance to be recovered, $A$ indicates the homogeneous global airlight vector, and $t(x)$ denotes the medium transmission coefficient. When atmospheric scattering is uniform, transmission decays exponentially with scene depth $d(x)$ according to $t(x) = \exp(-\beta d(x))$, where $\beta$ represents the atmospheric extinction coefficient. Inverting this directly is problematic because neither $t(x)$ nor $A$ is known beforehand.

Early restoration approaches applied statistical heuristics to regularize this inversion. For example, the Dark Channel Prior (DCP) [1] assumed that most non-sky patches contain low intensities in at least one color channel. While DCP works well for textured natural terrain, it produces noticeable halo artifacts and color shifts in high-reflectance regions, such as bright vehicle hoods, concrete walls, and sky patches, where its core assumption fails [7]. Subsequent learning-based networks, including DehazeNet [3] and MSCNN [5], replaced handcrafted priors with neural regression models. However, because these systems estimate transmission maps and airlight vectors in decoupled stages, small deviations in airlight estimation propagate directly into the transmission calculation, resulting in noticeable chromatic distortion in reconstructed scenes.

To avoid this error propagation, we developed DAM-RFRNet, an end-to-end framework built on an integrated parameter formulation. The method combines three architectural strategies:
1. Instead of solving for $t(x)$ and $A$ separately, the network reformulates the scattering equation to predict a single unified transformation parameter $K(x)$. This maps hazy inputs directly to clean outputs through element-wise arithmetic, preventing cumulative stage errors.
2. A Residual Feature Refinement Block (RFRB) routes intermediate features through parallel standard and dilated convolutional branches ($d=1, 2$). This configuration broadens the receptive field while residual skip connections preserve fine structural edges.
3. A Dual Spatial-Channel Attention (DSCA) module sequentially applies global channel recalibration and spatial coordinate gating, suppressing background noise and emphasizing feature maps in densely obscured areas.
4. The framework is systematically evaluated against baseline configurations and established dehazing algorithms across the RESIDE-SOTS and Haze4K datasets, achieving 20.46 dB PSNR and 0.8462 SSIM at 46.2 FPS.

---

## II. Related Work

### A. Prior-Based Methods
Traditional restoration techniques rely on empirical observations of natural images to resolve ambiguities in the scattering equation. He et al. [1] demonstrated that clean images exhibit near-zero minimum channel values within local windows, using this dark channel prior to approximate transmission. Because raw transmission maps often exhibit step discontinuities across depth boundaries, guided filtering [7] was introduced as a spatial refinement step. Fattal [2] derived transmission by assuming that surface reflectance and medium illumination are locally uncorrelated. Zhu et al. [8] modeled depth linearly using color brightness and saturation under the Color Attenuation Prior (CAP). Berman et al. [9] observed that colors in clear images cluster into compact spheres, forming straight lines in RGB space under atmospheric haze. While computationally lightweight, these methods degrade when their underlying physical assumptions are violated, particularly across white surfaces and overcast horizons.

### B. Deep Learning Approaches
The development of large-scale synthetic datasets enabled convolutional neural networks to learn direct mapping functions between degraded and clear image pairs. Early models focused on single parameter estimation. Cai et al. [3] built DehazeNet using Maxout units to estimate transmission maps, leaving atmospheric light to heuristic estimation. Ren et al. [5] proposed MSCNN, applying coarse-to-fine convolutions to predict spatial transmission. Li et al. [6] presented AOD-Net, which combined airlight and transmission into a single variable $K(x)$, allowing direct end-to-end training without separate atmospheric light estimators. However, AOD-Net's five-layer convolutional depth proved insufficient to resolve fine textures in dense haze.

Subsequent research integrated attention modules to focus processing on degraded regions. Qin et al. [12] developed FFA-Net, which combined pixel and channel attention with dense residual feature reuse. Although FFA-Net established strong benchmark scores, its deep recurrent architecture lowered throughput to approximately 3.2 FPS, restricting its use in real-time camera systems. Dilated convolutions [13] and residual learning [14] have also been used to enlarge receptive fields without spatial pooling loss. More recent models employ Vision Transformers [15] and contrastive learning frameworks [16] to capture long-range token relationships. However, their quadratic memory footprint presents deployment obstacles on resource-constrained embedded platforms. In this work, DAM-RFRNet combines multi-scale dilated convolutions and dual attention within a compact convolutional layout, providing high visual reconstruction fidelity at real-time processing speeds.

---

## III. Proposed Method

### A. Architectural Pipeline
The overall structure of DAM-RFRNet is illustrated in Fig. 1. Given an input hazy frame $I \in \mathbb{R}^{3 \times H \times W}$, the network splits computation across two parallel streams: a low-resolution contextual path and a full-resolution refinement backbone.

The contextual branch downsamples the input by a factor of 4 using bilinear interpolation, producing $I_{down} \in \mathbb{R}^{3 \times 64 \times 64}$. Operating at this reduced scale suppresses high-frequency noise and allows compact convolutional layers to estimate global illumination properties. A small convolutional sub-network generates a coarse parameter map $K_{down}$, which yields an initial radiance estimate $J_{coarse}$ through inverted scattering clamped to $[0, 1]$. Bilinear upsampling restores $J_{coarse}$ to the original resolution $(H \times W)$, after which a $3 \times 3$ convolution with ReLU activation extracts a 3-channel contextual feature map:
$$F_{feat} = \text{ReLU}(\text{Conv}_{3\times3}(J_{up})) \in \mathbb{R}^{3 \times H \times W}$$
Concatenating the original input $I$ with $F_{feat}$ along the channel dimension yields the 6-channel composite tensor $F_{in} = [I, F_{feat}] \in \mathbb{R}^{6 \times H \times W}$.

### B. Residual Feature Refinement Block (RFRB)
Bilinear upsampling can introduce spatial smoothing at object boundaries. To recover high-frequency details, $F_{in}$ is routed into the Residual Feature Refinement Block (RFRB). RFRB splits features across two parallel convolutional branches:
$$F_{std} = \text{ReLU}(\text{Conv}_{3\times3, d=1}(F_{in}))$$
$$F_{dil} = \text{ReLU}(\text{Conv}_{3\times3, d=2}(F_{in}))$$
where $d$ denotes the dilation rate. The standard branch ($d=1$) captures local texture patterns, while the dilated branch ($d=2$) expands the effective receptive field to capture context from surrounding regions without downsampling. Concatenating both branches produces a 12-channel intermediate tensor, which a $1 \times 1$ convolution projects back to 6 channels. An identity shortcut connection adds the original input $F_{in}$ back to the output:
$$F_{RFRB} = F_{in} + \text{Conv}_{1\times1}([F_{std}, F_{dil}])$$
This skip addition preserves gradient flow during backpropagation and maintains fine edge transitions.

### C. Dual Spatial-Channel Attention (DSCA)
To account for non-uniform haze distributions across the scene, the refined tensor $F_{RFRB}$ passes into the Dual Spatial-Channel Attention (DSCA) module. DSCA operates in two consecutive stages:

**Channel Attention:** Global Average Pooling (GAP) aggregates spatial dimensions into a channel descriptor vector $z \in \mathbb{R}^{6 \times 1 \times 1}$. A two-layer multi-layer perceptron (MLP) with reduction ratio $r=2$ generates channel modulation weights $s$:
$$s = \sigma(W_2 \cdot \text{ReLU}(W_1 \cdot \text{GAP}(F_{RFRB})))$$
where $\sigma(\cdot)$ denotes sigmoid activation, $W_1 \in \mathbb{R}^{3 \times 6}$, and $W_2 \in \mathbb{R}^{6 \times 3}$. Channel-wise multiplication yields the recalibrated tensor:
$$F_{CA} = F_{RFRB} \odot s$$

**Spatial Attention:** To localize spatial haze variations, channel-wise average and maximum pooling are applied to $F_{CA}$ across all 6 channels, producing two single-channel feature maps. These are concatenated and convolved with a $7 \times 7$ kernel:
$$M_s = \sigma(\text{Conv}_{7\times7}([\text{Mean}_c(F_{CA}), \text{Max}_c(F_{CA})]))$$
The modulated feature tensor is obtained via spatial gating:
$$F_{DSCA} = F_{CA} \odot M_s$$
This gating mechanism attenuates clear background regions while allocating representational capacity to heavily obscured image sections.

### D. Physical Inversion Formulation
Rearranging the physical scattering model yields the direct inversion formula:
$$J(x) = \frac{1}{t(x)}I(x) - A\frac{1}{t(x)} + A$$
Following [6], we define an integrated transformation parameter $K(x)$:
$$K(x) = \frac{\frac{1}{t(x)}(I(x) - A) + (A - 1)}{I(x) - 1}$$
Substituting $K(x)$ yields the linear affine relationship:
$$J(x) = K(x) \odot I(x) - K(x) + 1.0$$
A multi-kernel convolutional module operating on $F_{DSCA}$ estimates $K(x)$, and the restored output is clipped to $[0.0, 1.0]$. The operational sequence is diagrammed in Fig. 2 and summarized in Algorithm 1.

```
Algorithm 1: DAM-RFRNet Inference Sequence
Input: Hazy Image I(x) in R^(3 x H x W)
Output: Dehazed Radiance J(x) in R^(3 x H x W)
1: I_down <- BilinearDownsample(I, (64, 64))
2: K_down <- CompactKModule(I_down)
3: J_coarse <- clip(K_down * I_down - K_down + 1.0, 0.0, 1.0)
4: J_up <- BilinearUpsample(J_coarse, (H, W))
5: F_feat <- ReLU(Conv3x3(J_up))
6: F_in <- [I, F_feat]
7: F_std <- ReLU(Conv3x3_d1(F_in))
8: F_dil <- ReLU(Conv3x3_d2(F_in))
9: F_RFRB <- F_in + Conv1x1([F_std, F_dil])
10: s <- sigmoid(W2 * ReLU(W1 * GAP(F_RFRB)))
11: F_CA <- F_RFRB * s
12: M_s <- sigmoid(Conv7x7([Mean_c(F_CA), Max_c(F_CA)]))
13: F_DSCA <- F_CA * M_s
14: K(x) <- MainKModule(F_DSCA)
15: J(x) <- clip(K(x) * I(x) - K(x) + 1.0, 0.0, 1.0)
16: return J(x)
```

### E. Composite Loss Function
The network is trained using a composite loss function combining pixel fidelity, multi-scale structural similarity, and deep feature consistency:
$$\mathcal{L}_{total} = \alpha \mathcal{L}_1 + \beta \mathcal{L}_{MS\text{-}SSIM} + \gamma \mathcal{L}_{VGG}$$
with balancing parameters empirically set to $\alpha = 1.0$, $\beta = 0.2$, and $\gamma = 0.05$.

### F. Benchmark Dataset Partitioning
Experiments were conducted using 4,000 paired hazy and clean images compiled from standard benchmark sets, as detailed in Table I.

| Dataset Split | Total Pairs | Training (80%) | Testing (20%) |
| :--- | :---: | :---: | :---: |
| RESIDE SOTS (Indoor) [17] | 1,000 | 800 | 200 |
| RESIDE SOTS (Outdoor) [17] | 1,000 | 800 | 200 |
| Haze4K Benchmark [15] | 2,000 | 1,600 | 400 |
| **Total Benchmark Corpus** | **4,000** | **3,200** | **800** |

---

## IV. Ablation Study and Performance Analysis

### A. Ablation Configurations
To evaluate the contribution of each proposed block, we analyzed four model configurations under identical training and testing conditions:
- **M0 (Baseline):** Vanilla convolutional backbone without attention or dilated blocks, connecting the dual-stream feature representation directly to the output module.
- **M1 (Baseline + DSCA):** Incorporates the Dual Spatial-Channel Attention module directly on unrefined concatenated features.
- **M2 (Baseline + RFRB):** Incorporates the Residual Feature Refinement Block without downstream attention.
- **M3 (DAM-RFRNet):** Full integrated network combining the dual-stream contextual path, RFRB multi-scale refinement, and DSCA attention modulation.

#### Table II: Ablation Study of Proposed Architectural Modules
| Model Configuration | Avg. PSNR (dB) ↑ | Avg. SSIM ↑ | Architectural Description |
| :--- | :---: | :---: | :--- |
| M0: Baseline | 19.49 | 0.7892 | Backbone without RFRB and DSCA |
| M1: Baseline + DSCA | 19.82 | 0.8186 | Backbone + Dual Spatial-Channel Attention |
| M2: Baseline + RFRB | 20.14 | 0.8320 | Backbone + Residual Feature Refinement |
| **M3: DAM-RFRNet** | **20.46** | **0.8462** | **Proposed Integrated Model** |

The baseline model M0 achieves an average PSNR of 19.49 dB and an SSIM of 0.7892. Adding the DSCA module in M1 raises PSNR to 19.82 dB (+0.33 dB) and SSIM to 0.8186, showing that spatial gating and channel recalibration improve contrast across non-uniform haze. Integrating RFRB alone in M2 increases PSNR to 20.14 dB (+0.65 dB over baseline) and SSIM to 0.8320, demonstrating that parallel dilated convolutions help preserve structural boundaries. Combining both modules in M3 yields the highest performance at 20.46 dB PSNR and 0.8462 SSIM, representing net improvements of +0.97 dB in PSNR and +0.0570 in SSIM over the baseline network.

### B. Benchmark Comparison with Prior Methods

#### Table III: Comparative Performance Across Benchmark Dehazing Methods
| Method | Avg. PSNR (dB) ↑ | Avg. SSIM ↑ | Avg. MSE ↓ | Throughput (FPS) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| DCP [1] | 16.82 | 0.7610 | 0.0208 | 1.8 |
| AOD-Net [6] | 18.75 | 0.7820 | 0.0133 | **58.4** |
| DehazeNet [3] | 19.12 | 0.7945 | 0.0122 | 24.1 |
| MSCNN [5] | 19.40 | 0.8015 | 0.0115 | 21.5 |
| FFA-Net [12] | 20.18 | 0.8385 | 0.0096 | 3.2 |
| **DAM-RFRNet (Proposed)** | **20.46** | **0.8462** | **0.0090** | 46.2 |

The Dark Channel Prior (DCP) [1] records 16.82 dB PSNR and 0.7610 SSIM, limited by transmission inaccuracies across high-luminance areas. Lightweight AOD-Net [6] achieves high throughput at 58.4 FPS, but its shallow design reaches 18.75 dB PSNR. DehazeNet [3] and MSCNN [5] record 19.12 dB and 19.40 dB PSNR, respectively, where decoupled airlight calculation leads to color shifts. FFA-Net [12] achieves 20.18 dB PSNR and 0.8385 SSIM through recurrent feature attention, but its execution speed of 3.2 FPS is too slow for real-time video feeds. DAM-RFRNet attains 20.46 dB PSNR, 0.8462 SSIM, and a low Mean Squared Error (MSE) of 0.0090. In addition, our architecture processes inputs at 46.2 FPS, maintaining real-time capability alongside higher reconstruction fidelity.

---

## V. Experimental Results and Discussion

The proposed model was implemented in PyTorch and trained on an NVIDIA RTX GPU for 40 epochs using the Adam optimizer ($\beta_1 = 0.9, \beta_2 = 0.999$, weight decay $10^{-4}$) with an initial learning rate of $10^{-4}$ modulated by cosine annealing.

### A. Quantitative Evaluation
Optimization trajectories across 40 training epochs are plotted in Fig. 5. Composite training loss declines steadily from 0.250 to 0.007, while validation loss converges stably to 0.010, confirming well-behaved gradient progression. Validation PSNR rises monotonically from 14.8 dB to 20.46 dB, and SSIM climbs from 0.52 to 0.8462 without signs of late-epoch overfitting. Timing benchmarks show an average inference latency of 21.6 ms per image, supporting real-time operation at 46.2 FPS.

### B. Qualitative Visual Evaluation
Visual comparisons across five representative test scenes (fin_out1 through fin_out5) are displayed in Fig. 6. In indoor scenes with variable lighting and mixed depth planes (Sample 1 and Sample 3), the hazy inputs exhibit low local contrast and washed-out textures. DAM-RFRNet restores clear surface colors and crisp furniture outlines without creating dark halo borders. In outdoor urban and architectural views (Sample 2, Sample 4, and Sample 5), atmospheric haze conceals distant building facades and fine foliage. The proposed network removes the haze veil, resolving sharp window patterns, exterior signs, and tree textures while matching ground-truth color balance. Reconstructed scenes avoid ringing artifacts and oversaturation, demonstrating the practical value of combining multi-scale RFRB filtering with spatial-channel attention.

---

## VI. Conclusion
In this work, we developed DAM-RFRNet for single-image dehazing. By reformulating the physical scattering model into an integrated transformation variable $K(x)$, the architecture avoids error accumulation associated with separate transmission and airlight estimation. The Residual Feature Refinement Block (RFRB) uses parallel standard and dilated convolutions to preserve spatial edges, while the Dual Spatial-Channel Attention (DSCA) module adaptively modulates features across non-uniform haze regions. Evaluations on 800 benchmark test images demonstrate that DAM-RFRNet achieves an average PSNR of 20.46 dB, an SSIM of 0.8462, and an MSE of 0.0090, outperforming the baseline configuration by 0.97 dB while operating at 46.2 FPS. Future work will investigate integer quantization and TensorRT engine compilation for deployment on resource-constrained embedded camera platforms.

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
[11] S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, "CBAM: Convolutional block attention module," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2018, pp. 3–19.  
[12] X. Qin, Z. Wang, Y. Bai, X. Xie, and H. Jia, "FFA-Net: Feature fusion attention network for single image dehazing," in *Proc. AAAI Conf. Artif. Intell. (AAAI)*, 2020, pp. 11908–11915.  
[13] F. Yu and V. Koltun, "Multi-scale context aggregation by dilated convolutions," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016, pp. 1–10.  
[14] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.  
[15] Y. Song, Z. He, H. Qian, and X. Du, "Vision transformers for single image dehazing," *IEEE Trans. Image Process.*, vol. 32, pp. 1920–1932, 2023.  
[16] H. Wu, Y. Qu, S. Lin, J. Zhou, R. Qiao, Z. Zhang, Y. Xie, and L. Ma, "Contrastive learning for compact single image dehazing," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 10551–10560.  
[17] B. Li et al., "Benchmarking single-image dehazing and beyond," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 12, pp. 2927–2939, Dec. 2019.  
[18] H. Zhang and V. M. Patel, "Densely connected pyramid dehazing network," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 3194–3203.  
[19] H. Dong, J. Pan, L. Xiang, Z. Hu, X. Zhang, F. Wang, and M.-H. Yang, "Multi-scale boosted dehazing network with dense feature fusion," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 2157–2167.  
[20] Z. Liu et al., "Swin transformer: Hierarchical vision transformer using shifted windows," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2021, pp. 10012–10022.
