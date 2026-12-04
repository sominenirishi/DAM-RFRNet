# Research Paper Section: Proposed Architecture (DAM-RFRNet)

## Abstract / Method Overview

Existing single-image dehazing networks based on physical scattering models (such as AOD-Net) estimate a unified transformation coefficient $K(x)$. However, standard architectures suffer from two main limitations:
1. **Spatial Homogeneity Assumption**: Channel-only attention (e.g., standard Squeeze-and-Excitation / SE Block) treats all spatial pixels equally, failing to focus on spatially dense haze regions while preserving clear foreground details.
2. **Upsampling Blur & High-Frequency Loss**: Coarse-to-fine upsampling or standard bilinear integration blurs sharp edge textures and high-frequency structural details.

To overcome these challenges, we propose **Dual-Attention & Multi-Scale Residual Feature Refinement Network (DAM-RFRNet)**. Our novel contribution inserts **two targeted modules** into the baseline pipeline (Fig. 2 & Fig. 3):
- **Novel Block 1: Residual Feature Refinement Block (RFRB)** – Positioned immediately after upsampling & image integration to recover sharp edge textures and high-frequency spatial details.
- **Novel Block 2: Dual Spatial-Channel Attention Mechanism (DSCA)** – Combines **Spatial Attention Module (SAM)** with **SE Channel Attention** to adaptively focus on non-uniform, spatially dense fog/haze regions.

---

## 1. Upgraded Macro-System Block Diagram (Modified Fig. 2)

```
                       +-----------------------------------+
                       |    RGB Hazy Image I(x) [320x320]  |
                       +-----------------+-----------------+
                                         |
                         +---------------+---------------+
                         |                               |
                         v                               v
             +-----------------------+     +---------------------------+
             | Down-sampling (64x64) |     |  Direct Residual Path     |
             +-----------+-----------+     +-------------+-------------+
                         |                               |
                         v                               |
             +-----------------------+                   |
             | K-Value Estimation    |                   |
             +-----------+-----------+                   |
                         |                               |
                         v                               |
             +-----------------------+                   |
             |  Up-sampling (320x320)|                   |
             +-----------+-----------+                   |
                         |                               |
                         +---------------+---------------+
                                         |
                                         v
                         +-------------------------------+
                         |   Integration & Concatenation |
                         +---------------+---------------+
                                         |
                                         v
                         +-------------------------------+
                         |  [NOVEL BLOCK 1]              |
                         |  Residual Feature Refinement  |  <--- Recovers high-frequency
                         |  Block (RFRB)                 |       edge textures
                         +---------------+---------------+
                                         |
                                         v
                         +-------------------------------+
                         |  [NOVEL BLOCK 2]              |
                         |  Dual Spatial-Channel         |  <--- Focuses on dense spatial
                         |  Attention Mechanism (DSCA)   |       haze regions
                         +---------------+---------------+
                                         |
                                         v
                         +-------------------------------+
                         |  Multi-Kernel K-Value Module  |  (Conv1, Conv2, Conv3, Conv4, Conv5)
                         +---------------+---------------+
                                         |
                                         v
                         +-------------------------------+
                         |  Final Dehazed Output J(x)    |
                         +-------------------------------+
```

---

## 2. Micro-Architecture Block Diagrams of the 2 Novel Blocks (Modified Fig. 3)

### A. Novel Block 1: Residual Feature Refinement Block (RFRB)

```
                        Input Feature Map X [C=6, H, W]
                                       |
                 +---------------------+---------------------+
                 |                                           |
                 v                                           v
     +-----------------------+                   +-----------------------+
     | Standard 3x3 Conv     |                   | Dilated 3x3 Conv      |
     | (kernel=3, padding=1) |                   | (kernel=3, dilation=2)|
     +-----------+-----------+                   +-----------+-----------+
                 |                                           |
                 +---------------------+---------------------+
                                       |
                                       v
                         +---------------------------+
                         |  Feature Concatenation    | [C=12, H, W]
                         +-------------+-------------+
                                       |
                                       v
                         +---------------------------+
                         |  1x1 Linear Fusion Conv   | [C=6, H, W]
                         +-------------+-------------+
                                       |
                                       v
                                     ( + ) <--- Residual Skip Connection (+ X)
                                       |
                                       v
                        Refined Feature Output [C=6, H, W]
```

### B. Novel Block 2: Dual Spatial-Channel Attention Mechanism (DSCA)

```
                        Input Refined Features [C=6, H, W]
                                       |
                                       v
                  +-----------------------------------------+
                  | Stage 1: SE Channel Attention (SEBlock) |
                  |  - Global Avg Pool -> FC -> ReLU -> FC  |
                  |  - Sigmoid Channel Multiplication (⊗)   |
                  +--------------------+--------------------+
                                       |
                                       v
                        Channel-Attended Features [C=6, H, W]
                                       |
                                       v
                  +-----------------------------------------+
                  | Stage 2: Spatial Attention Module (SAM) |
                  |  - Mean-Channel & Max-Channel Pooling   |
                  |  - Concatenation [2, H, W]              |
                  |  - 7x7 Convolution -> Sigmoid           |
                  |  - Spatial Heatmap Multiplication (⊗)   |
                  +--------------------+--------------------+
                                       |
                                       v
                        Dual-Attended Output Features [C=6, H, W]
```

---

## 3. Mathematical Formulations

### A. RFRB Formulation

$$\mathbf{F}_{\text{std}} = \sigma\left(\text{Conv}_{3\times3}(\mathbf{X})\right)$$

$$\mathbf{F}_{\text{dilated}} = \sigma\left(\text{Conv}_{3\times3, d=2}(\mathbf{X})\right)$$

$$\mathbf{F}_{\text{concat}} = [\mathbf{F}_{\text{std}} \,\|\, \mathbf{F}_{\text{dilated}}]$$

$$\mathbf{F}_{\text{refined}} = \mathbf{X} + \text{Conv}_{1\times1}(\mathbf{F}_{\text{concat}})$$

---

### B. DSCA Formulation

$$\mathbf{s}_{\text{channel}} = \text{Sigmoid}\left(\mathbf{W}_2 \cdot \sigma(\mathbf{W}_1 \cdot \text{GAP}(\mathbf{F}))\right)$$

$$\mathbf{F}_{\text{channel}} = \mathbf{F} \otimes \mathbf{s}_{\text{channel}}$$

$$\mathbf{M}_{\text{spatial}} = \text{Sigmoid}\left(\text{Conv}_{7\times7}\left(\left[\text{MeanChannel}(\mathbf{F}_{\text{channel}}) \,\|\, \text{MaxChannel}(\mathbf{F}_{\text{channel}})\right]\right)\right)$$

$$\mathbf{F}_{\text{DSCA}} = \mathbf{F}_{\text{channel}} \otimes \mathbf{M}_{\text{spatial}}$$

---

## 4. Key Novelty & Paper Summary

| Component | Baseline Model (Fig. 2 / AOD-Net) | Proposed DAM-RFRNet |
|-----------|----------------------------------|---------------------|
| **Attention Mechanism** | Single SE Channel Attention | **Dual Spatial-Channel Attention (DSCA)** |
| **Edge & Texture Recovery** | Standard Bilinear Interpolation | **Residual Feature Refinement Block (RFRB)** |
| **Spatial Awareness** | Homogeneous treatment across image grid | **Adaptive spatial heatmaps via SAM** |
| **K-Value Estimation** | Standard Multi-Kernel | **Multi-Scale Dilated Residual Estimation** |
