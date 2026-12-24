---
marp: true
theme: default
paginate: true
---

# Vision Transformer for Image Classification
### Implementation, Training & Comparative Evaluation Using PyTorch

**Soham Biswas**  
M.Tech Computer Science Portfolio Project  
GitHub: `SohamBiswas-09/Vision-Transformer-for-Image-Classification`

---

## 1. Motivation & Problem Statement

- **CNNs** excel on small datasets thanks to built-in locality & translation equivariance.
- **Vision Transformers (ViTs)** replace convolutions with global self-attention over non-overlapping image patches.
- **Goal**: Build ViT **from scratch in PyTorch** (no black-box wrappers) and compare it rigorously against CNNs, ResNet-18, and pretrained `ViT-B/16` under identical seeds, splits, and hardware (`RTX 3050 4 GB`).

---

## 2. Six Research Questions

1. How does a ViT learn spatial patch relationships without convolutions?
2. How does a from-scratch ViT compare with Custom CNN & ResNet-18?
3. How does **patch size** (`2×2`, `4×4`, `8×8`) affect accuracy and $O(N^2)$ compute?
4. How do **encoder depth** (`2, 4, 6`) and **attention heads** (`2, 4, 8`) scale?
5. How do **data augmentation, DropPath, and Mixup/CutMix** affect generalization?
6. How does **from-scratch ViT** compare with **pretrained `ViT-B/16` fine-tuning**?

---

## 3. Custom Vision Transformer Architecture

- **Patch Embedding**: $N = (32/4)^2 = 64$ non-overlapping `4×4` patches $\rightarrow D=256$
- **Learnable `[CLS]` Token** + **1D Learnable Positional Embeddings** (`65 × 256`)
- **6 × Pre-LN Transformer Encoder Blocks**:
  - Multi-Head Self-Attention (`8` heads, `float32` softmax under AMP)
  - GELU Feed-Forward MLP (`256 → 512 → 256`)
  - Optional Stochastic Depth (`DropPath`)
- **Final LayerNorm on `[CLS]`** $\rightarrow$ Linear Classification Head

---

## 4. Experimental Protocol & Reproducibility

- **Datasets**: CIFAR-10 (10 classes) & CIFAR-100 (100 classes)
- **Strict Split Hygiene (`seed=42`)**:
  - 45,000 train / 5,000 validation (class-stratified)
  - 10,000 held-out test images (never touched during tuning)
- **Hardware-Aware Training (RTX 3050, 4 GB VRAM)**:
  - PyTorch `2.6.0+cu124`, AMP (FP16), AdamW + cosine warmup
  - Pretrained `ViT-B/16` (`224×224`): micro-batch `16 × 4` gradient accumulation
- **Verification**: 22 `pytest` unit tests passing on CPU & CUDA

---

## 5. Main Results — CIFAR-10 (5 Models)

| Model | Test Acc | Macro-F1 | Params | Latency (ms/img) |
|---|---:|---:|---:|---:|
| Custom CNN Baseline | **90.62%** | 0.9056 | 1.41M | 0.11 |
| ResNet-18 (CIFAR-Adapted) | **92.22%** | 0.9222 | 11.17M | 0.30 |
| Custom ViT (From Scratch, 40 ep) | **82.32%** | 0.8223 | 3.20M | 0.41 |
| Custom ViT + DropPath/Mixup/CutMix (60 ep) | **82.94%** | 0.8278 | 3.20M | 0.49 |
| Pretrained ViT-B/16 (Fine-Tuned, 3 ep) | **96.60%** | 0.9661 | 85.81M | 10.79 |

---

## 6. Key Insight: Inductive Bias vs. Transfer Learning

- **From Scratch**: CNN (`90.62%`) and ResNet-18 (`92.22%`) beat from-scratch ViT (`82.32%` / `82.94%`) because convolutions encode locality & translation equivariance directly.
- **Transfer Learning**: Pretrained `ViT-B/16` jumps to **`96.60%`** in just 3 epochs (+14.28% over from-scratch ViT, +4.38% over ResNet-18) — at ~100× the latency of the custom CNN.

---

## 7. Cross-Dataset Generalization — CIFAR-100

- 100 classes $\rightarrow$ only **450 training images/class** (10× fewer than CIFAR-10)
- **Custom CNN (20 epochs)**: **62.15%** test accuracy (`0.6153` Macro-F1)
- **Custom ViT (20 epochs)**: **50.12%** test accuracy (`0.4936` Macro-F1)
- **Takeaway**: From-scratch CNN advantage widens from **+8.30%** (CIFAR-10) to **+12.03%** (CIFAR-100), confirming ViT data hunger in low-samples-per-class regimes.

---

## 8. Ablation 1: Patch Size ($O(N^2)$ Trade-Off)

| Patch Size | Tokens ($N$) | Test Accuracy | Train Time (s) | Latency (ms/img) |
|---|---:|---:|---:|---:|
| `2 × 2` | 256 | **71.27%** | 709.2 | 0.69 |
| `4 × 4` | 64 | **68.79%** | 253.5 | 0.27 |
| `8 × 8` | 16 | **60.44%** | 259.2 | 0.27 |

- Finer patches capture local structure (+10.83% over `8×8`), but `2×2` costs ~2.8× longer training due to quadratic attention. `4×4` is the Pareto sweet spot.

---

## 9. Ablations 2 & 3: Depth & Attention Heads

- **Encoder Depth** (`4×4`, 10 epochs):
  - `2 layers`: **64.68%** $\rightarrow$ `4 layers`: **68.79%** (+4.11%) $\rightarrow$ `6 layers`: **69.80%** (+5.12%)
- **Attention Heads** (`embed_dim=192`, identical `1.21M` params):
  - `2 heads`: **66.80%** $\rightarrow$ `4 heads`: **68.15%** $\rightarrow$ `8 heads`: **69.04%** (+2.24%)
- More heads enable subspace specialization with zero extra parameters.

---

## 10. Ablation 4: Data Augmentation & Overfitting

| Policy | Train Acc | Test Acc | Train − Test Gap |
|---|---:|---:|---:|
| No Augmentation | 76.90% | 69.50% | **+7.40%** (overfitting) |
| RandomCrop + Flip | 68.69% | 69.30% | **−0.61%** |
| Crop + Flip + ColorJitter | 66.83% | 68.79% | **−1.96%** |

- Adding DropPath + Mixup + CutMix over 60 epochs pushed from-scratch ViT to **82.94%** with lower validation loss (`0.8766` vs. `0.8983`).

---

## 11. Explainability: CNN Grad-CAM vs. ViT Attention Rollout

- Implemented **CNN Grad-CAM** (final conv block) and **ViT Attention Rollout** (all 6 encoder layers combined).
- **CNN Grad-CAM**: Localized discriminative blobs bounded by convolutional receptive fields.
- **ViT Attention Rollout**: Integrates global object contours & scene context.
- *Scientific caveat*: Diagnostic visualizations, not causal explanations.

---

## 12. Interactive Streamlit Application & Engineering Quality

- **Streamlit App (`app/streamlit_app.py`)**:
  - CIFAR-10 sample gallery + custom image upload
  - Live CNN vs. ViT vs. Pretrained ViT side-by-side predictions
  - Interactive layer/head attention explorer + CNN Grad-CAM vs. ViT Rollout
  - Dedicated Research Benchmark tab
- **Reproducibility**: YAML configs, TensorBoard + CSV/JSON logs, 22 passing `pytest` tests.

---

## 13. Conclusion & Future Work

- **Summary**: Implemented ViT from scratch, proved the inductive-bias vs. transfer-learning trade-off across CIFAR-10 and CIFAR-100, quantified patch/depth/head/augmentation effects, and built an interactive explainability demo.
- **Next Steps**: 200-epoch DeiT-style training with RandAugment, Shifted Patch Tokenization (SPT), multi-seed confidence intervals, and Tiny ImageNet evaluation.
