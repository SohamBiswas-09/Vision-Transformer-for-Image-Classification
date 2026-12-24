# Vision Transformer for Image Classification: Implementation, Training and Comparative Evaluation Using PyTorch

**Author:** Soham Biswas  
**Program:** M.Tech Computer Science Portfolio Research Study  
**Repository:** `https://github.com/SohamBiswas-09/Vision-Transformer-for-Image-Classification`  
**Hardware & Framework:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), PyTorch 2.6.0+cu124, Python 3.11.15  

---

## Abstract

Convolutional Neural Networks (CNNs) have long dominated visual recognition due to built-in inductive biases of spatial locality and translation equivariance. Vision Transformers (ViTs) challenge this paradigm by treating an image as a sequence of non-overlapping patches processed via global multi-head self-attention. In this study, we implement a complete Vision Transformer from scratch in PyTorch and systematically evaluate it against a custom CNN baseline, a CIFAR-adapted ResNet-18, a heavily regularized ViT (DropPath + Mixup + CutMix), and a fine-tuned ImageNet-1K pretrained ViT-B/16 under strictly controlled, seeded experimental conditions on CIFAR-10 and CIFAR-100.

Our empirical results demonstrate four key findings: (1) Trained from scratch on CIFAR-10 (45,000 train / 5,000 val / 10,000 held-out test), the Custom CNN (`90.62%`) and ResNet-18 (`92.22%`) outperform the from-scratch ViT (`82.32%`) and Regularized ViT (`82.94%`), confirming the sample-efficiency advantage of convolutional inductive biases on small datasets. (2) Under fine-tuning from ImageNet-1K (`ViT-B/16`), transfer learning reverses this gap decisively, reaching **`96.60%`** test accuracy in just 3 epochs. (3) On CIFAR-100 (450 training samples/class), the from-scratch CNN vs. ViT gap widens from `+8.30%` to `+12.03%` (`62.15%` vs. `50.12%`), quantifying ViT data hunger as samples per class shrink. (4) Controlled ablations verify the $O(N^2)$ patch-granularity trade-off (`2×2`: `71.27%` in `709s` vs. `4×4`: `68.79%` in `254s` vs. `8×8`: `60.44%`), monotonic benefits of encoder depth (`2→4→6` layers) and multi-head specialization (`2→4→8` heads), and the role of data augmentation in eliminating train-test overfitting. Finally, we compare CNN Grad-CAM against ViT Attention Rollout as diagnostic spatial visualizations.

---

## 1. Introduction & Research Questions

Visual representation learning has historically relied on hierarchical convolutional filters. Dosovitskiy et al. (ICLR 2021) demonstrated that a pure Transformer applied directly to sequences of image patches can match or exceed CNNs when pretrained on large-scale corpora, yet lags behind CNNs when trained from scratch on mid-sized or small datasets.

This study addresses six concrete research questions:
1. **RQ1 (Spatial Modeling)**: How do patch embeddings, positional encodings, and self-attention learn spatial structure without convolutions?
2. **RQ2 (CNN vs. ViT)**: How do custom CNN and ResNet-18 baselines compare with a from-scratch ViT on CIFAR-10 and CIFAR-100?
3. **RQ3 (Patch Size)**: How does patch granularity (`2×2`, `4×4`, `8×8`) trade off accuracy against quadratic $O(N^2)$ compute?
4. **RQ4 (Depth & Heads)**: How do encoder depth (`2`, `4`, `6`) and attention head count (`2`, `4`, `8`) affect representation quality?
5. **RQ5 (Regularization & Augmentation)**: How do data augmentation, Stochastic Depth (DropPath), and Mixup/CutMix affect generalization?
6. **RQ6 (Transfer Learning)**: How does fine-tuning a pretrained `ViT-B/16` compare against from-scratch training?

---

## 2. Methodology & Architecture

### 2.1 Vision Transformer Implemented From Scratch

Given an input image $x \in \mathbb{R}^{C \times H \times W}$ and patch size $P$ (with $H \bmod P = W \bmod P = 0$), the number of non-overlapping patches is $N = (H/P)(W/P)$.

1. **Patch Embedding**: Each patch $x_p^{(i)} \in \mathbb{R}^{C \cdot P^2}$ is linearly projected into $\mathbb{R}^D$ (implemented via strided `Conv2d(C, D, P, stride=P)` and verified equivalent to explicit `unfold + Linear`).
2. **Class Token & Positional Embedding**:
   $$z_0 = \left[x_{\text{cls}};\; x_p^{(1)}E;\; \dots;\; x_p^{(N)}E\right] + E_{\text{pos}}, \quad E_{\text{pos}} \in \mathbb{R}^{(N+1)\times D}$$
3. **Multi-Head Self-Attention (MHSA)**: With $h$ heads and $d_k = D / h$:
   $$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}}\right)V_i, \quad \text{MHSA}(z) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)W^O$$
   Softmax is computed in `float32` to prevent FP16 underflow/overflow under AMP.
4. **Pre-LN Transformer Encoder with Optional DropPath**:
   $$z'_l = z_{l-1} + \text{DropPath}(\text{MHSA}(\text{LN}(z_{l-1}))), \qquad z_l = z'_l + \text{DropPath}(\text{MLP}(\text{LN}(z'_l)))$$
5. **Classification Head**: $y = W_{\text{head}}\,\text{LN}(z_L^{(0)}) + b_{\text{head}}$.

### 2.2 Comparison Models
- **Custom CNN (`CustomCNN`)**: 3-stage VGG-style architecture (`64 → 128 → 256` channels, two `3×3` Conv-BN-ReLU layers per stage, `2×2` MaxPool, 2D Dropout, adaptive pooling, FC head; `1.41M` parameters).
- **ResNet-18 (CIFAR-Adapted)**: Standard ResNet-18 with a `3×3` stride-1 stem and identity initial pooling to preserve `32×32` spatial resolution (`11.17M` parameters).
- **Pretrained `ViT-B/16`**: `torchvision.models.vit_b_16(weights=IMAGENET1K_V1)` (`85.81M` parameters, `224×224` input, BSD-3-Clause license) fine-tuned with 1 frozen-head warmup epoch + 2 full fine-tuning epochs using micro-batch `16 × 4` gradient accumulation steps under AMP to fit within 4 GB VRAM.

---

## 3. Experimental Setup

- **Datasets**: CIFAR-10 (10 classes) and CIFAR-100 (100 classes). Official 50,000 training images are split deterministically (`seed=42`, class-stratified) into **45,000 train** and **5,000 validation** images. The official **10,000 test** set is never used for training, early stopping, or hyperparameter tuning.
- **Optimization**: AdamW with cosine learning-rate decay and linear warmup, gradient clipping (`max_norm=1.0`), Automatic Mixed Precision (FP16), and best-validation checkpoint restoration prior to final test evaluation.

---

## 4. Quantitative Results

### 4.1 CIFAR-10 Five-Model Comparison (10,000 Held-Out Test Images)

| Model | Test Acc | Macro-F1 | Best Val Acc | Epochs | Train Time (s) | Params | Latency (ms/img) | Ckpt (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN Baseline | **90.62%** | 0.9056 | 91.36% | 25 | 351.2 | 1.41M | 0.11 | 5.41 |
| ResNet-18 (CIFAR-Adapted) | **92.22%** | 0.9222 | 92.68% | 25 | 669.8 | 11.17M | 0.30 | 42.70 |
| Custom ViT (From Scratch) | **82.32%** | 0.8223 | 82.72% | 40 | 1007.9 | 3.20M | 0.41 | 12.23 |
| Custom ViT + DropPath/Mixup/CutMix | **82.94%** | 0.8278 | 83.28% | 60 | 1667.8 | 3.20M | 0.49 | 12.23 |
| Pretrained ViT-B/16 (Fine-Tuned) | **96.60%** | 0.9661 | 96.94% | 3 | 1774.9 | 85.81M | 10.79 | 327.39 |

### 4.2 Cross-Dataset Generalization: CIFAR-100 (20 Epochs, 450 Train Samples/Class)

| Model | Dataset | Test Acc | Macro-F1 | Best Val Acc | Params | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| Custom CNN Baseline | CIFAR-100 | **62.15%** | 0.6153 | 63.26% | 1.43M | 260.1 |
| Custom ViT (From Scratch) | CIFAR-100 | **50.12%** | 0.4936 | 50.54% | 3.22M | 518.5 |

The from-scratch CNN advantage expands from **`+8.30%`** on CIFAR-10 to **`+12.03%`** on CIFAR-100, empirically confirming that without pretraining, ViTs degrade faster than CNNs when per-class sample counts drop by 10×.

### 4.3 Controlled Ablations on CIFAR-10 (10 Epochs, `embed_dim=192`, `seed=42`)

- **Patch Size**: `2×2` (256 tokens) = **71.27%** (`709.2s`) > `4×4` (64 tokens) = **68.79%** (`253.5s`) > `8×8` (16 tokens) = **60.44%** (`259.2s`).
- **Encoder Depth**: `6` layers = **69.80%** (`1.81M` params) > `4` layers = **68.79%** (`1.21M`) > `2` layers = **64.68%** (`0.62M`).
- **Attention Heads**: `8` heads ($d_k=24$) = **69.04%** > `4` heads ($d_k=48$) = **68.15%** > `2` heads ($d_k=96$) = **66.80%** at identical parameter count (`1.21M`).
- **Data Augmentation**: Removing augmentation creates a **+7.40%** train-test overfitting gap (`76.90%` train vs. `69.50%` test), whereas `RandomCrop + Flip` eliminates overfitting (`-0.61%` gap, `70.04%` val).

---

## 5. Explainability: CNN Grad-CAM vs. ViT Attention Rollout

We implemented both **CNN Grad-CAM** (Selvaraju et al., 2017) on the final convolutional block of `CustomCNN` and **ViT Attention Rollout** (Abnar & Zuidema, 2020) across all 6 encoder layers of our custom ViT (`results/figures/explainability_gradcam_vs_rollout.png`).

- **Observations**: CNN Grad-CAM produces localized contiguous blobs centered on discriminative object parts (constrained by the local receptive field), whereas ViT Attention Rollout integrates long-range context across both object contours and background cues.
- **Diagnostic Caveat**: Neither Grad-CAM nor Attention Rollout provides a formal causal proof of classification decisions; both are post-hoc diagnostic tools.

---

## 6. Limitations & Future Work

- **Compute & Schedule Length**: On a 4 GB RTX 3050, from-scratch ViT runs were capped at 40–60 epochs; literature shows Mixup/CutMix + DropPath gains widen further at 150–300 epochs.
- **Single-Seed Reporting**: All runs used fixed `seed=42`; multi-seed mean ± std intervals remain future work.
- **Architectural Extensions**: Shifted Patch Tokenization (SPT), Locality Self-Attention (LSA), and hybrid CNN-stem ViTs are promising directions for small-dataset ViT efficiency.

---

## References

1. Dosovitskiy et al. (2021). *An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale*. ICLR 2021.
2. Abnar & Zuidema (2020). *Quantifying Attention Flow in Transformers*. ACL 2020.
3. Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. ICCV 2017.
4. He et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
5. Touvron et al. (2021). *Training Data-Efficient Image Transformers & Distillation Through Attention (DeiT)*. ICML 2021.
