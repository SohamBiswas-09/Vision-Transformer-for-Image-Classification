# Vision Transformer for Image Classification: Implementation, Training and Comparative Evaluation Using PyTorch

A research-oriented PyTorch implementation and empirical study of **Vision Transformers (ViT)** for image classification on CIFAR-10. Rather than wrapping a pretrained black-box model, this repository implements the core Vision Transformer architecture **from scratch**—patch embedding, learnable `[CLS]` token, 1D positional embeddings, scaled dot-product Multi-Head Self-Attention (MHSA), and Pre-Normalization Transformer encoder blocks—and conducts controlled comparative and ablation experiments against a custom CNN baseline and a fine-tuned pretrained `ViT-B/16`.

---

## 1. Project Overview

This repository provides:
- **Custom Vision Transformer (from scratch)** in pure PyTorch (`src/models/patch_embedding.py`, `attention.py`, `transformer_encoder.py`, `vit.py`).
- **Custom CNN Baseline** (`src/models/cnn.py`) and optional CIFAR-adapted ResNet-18 comparison.
- **Pretrained Vision Transformer Fine-Tuning Pipeline** (`src/models/pretrained_vit.py`) using Torchvision's `vit_b_16` (`IMAGENET1K_V1` weights, BSD-3-Clause license), clearly separated from the from-scratch ViT.
- **Reproducible Training & Evaluation Framework** (`src/training/`) supporting mixed-precision (AMP), cosine learning-rate scheduling with warmup, gradient accumulation, early stopping, TensorBoard logging, and CSV/JSON experiment artifacts.
- **Six Controlled Experiments** (`src/experiments/`) evaluating architecture comparisons, patch size, encoder depth, attention head count, data augmentation, and transfer learning.
- **Diagnostic Attention Visualizations** (`src/visualization/attention_maps.py`) showing head-wise and layer-wise `[CLS]`-to-patch attention overlays for correctly and incorrectly classified images.
- **Interactive Streamlit Demo** (`app/streamlit_app.py`), **M.Tech Technical Report** (`docs/TECHNICAL_REPORT.md`), **Presentation Deck** (`docs/PRESENTATION_SLIDES.md`), and **Unit Test Suite** (`tests/`, 22 tests covering CPU, CUDA, Grad-CAM, Attention Rollout, DropPath, and Mixup/CutMix).

---

## 2. Problem Statement & Research Questions

Convolutional Neural Networks (CNNs) encode strong visual inductive biases—locality, weight sharing, and translation equivariance—that make them highly sample-efficient on small datasets such as CIFAR-10. Vision Transformers replace convolutions with global self-attention over non-overlapping image patches, trading built-in spatial inductive bias for architectural generality and long-range modeling capacity.

This project investigates six research questions under controlled, seeded experimental conditions:

1. **Spatial Representation**: How does a Vision Transformer learn spatial relationships between image patches via positional embeddings and self-attention?
2. **CNN vs. ViT**: How does a from-scratch ViT compare with a custom CNN baseline on CIFAR-10?
3. **Patch Granularity**: How does patch size (`2×2`, `4×4`, `8×8`) affect accuracy, latency, and $O(N^2)$ training cost?
4. **Encoder Depth & Multi-Head Capacity**: How do the number of Transformer encoder layers (`2`, `4`, `6`) and attention heads (`2`, `4`, `8`) affect performance?
5. **Data Augmentation**: How does data augmentation influence ViT generalization and train-test overfitting gaps?
6. **From Scratch vs. Transfer Learning**: How does training a custom ViT from scratch compare with fine-tuning a pretrained `ViT-B/16`?

---

## 3. Vision Transformer Architecture (From Scratch)

Following Dosovitskiy et al. (*An Image is Worth 16×16 Words*, ICLR 2021), our custom `VisionTransformer` processes an RGB image $x \in \mathbb{R}^{C \times H \times W}$ through five modular stages:

1. **Patch Embedding (`PatchEmbedding`)**: Splits the image into $N = (H/P) \times (W/P)$ non-overlapping patches of size $P \times P$ and projects each flattened patch of dimension $C \cdot P^2$ into an embedding dimension $D$. Both strided `Conv2d(C, D, kernel_size=P, stride=P)` and explicit `unfold + Linear` projections are implemented and unit-tested.
2. **Learnable `[CLS]` Token**: A trainable parameter $x_{\text{cls}} \in \mathbb{R}^{1 \times 1 \times D}$ is prepended to the sequence of $N$ patch embeddings, producing a sequence of length $N + 1$.
3. **Learnable Positional Embeddings**: Because self-attention is permutation-equivariant, a trainable 1D tensor $E_{\text{pos}} \in \mathbb{R}^{1 \times (N+1) \times D}$ is added to the token sequence so the model can retain spatial patch coordinates.
4. **Multi-Head Self-Attention (`MultiHeadSelfAttention`)**: Projects normalized tokens into Queries ($Q$), Keys ($K$), and Values ($V$) split across $h$ heads of dimension $d_k = D / h$, computing:
   $$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
   Softmax is computed in `float32` for numerical stability under AMP, and attention weights of shape `(B, h, N+1, N+1)` can be returned for diagnostic visualization.
5. **Pre-LN Transformer Encoder Block (`TransformerEncoderBlock`)**: Each block applies Layer Normalization *before* MHSA and before the two-layer GELU MLP with residual skip connections:
   $$z'_l = \text{MHSA}(\text{LN}(z_{l-1})) + z_{l-1}, \qquad z_l = \text{MLP}(\text{LN}(z'_l)) + z'_l$$
   Finally, `LayerNorm` is applied to the final `[CLS]` representation $z_L^{(0)}$, followed by a linear classification head producing logits for the 10 CIFAR-10 classes.

---

## 4. Architecture Diagram

```mermaid
flowchart LR
    A["Input Image<br/>(B, 3, 32, 32)"] --> B["Patch Embedding<br/>P×P Patches → N=(32/P)² Tokens<br/>(B, N, D)"]
    B --> C["Prepend Learnable [CLS] Token<br/>(B, N+1, D)"]
    C --> D["Add Learnable Positional Embeddings<br/>+ Embedding Dropout"]
    D --> E["Transformer Encoder × L Blocks<br/>(Pre-LN → MHSA → Residual → Pre-LN → GELU MLP → Residual)"]
    E --> F["Extract [CLS] Token<br/>+ Final LayerNorm (B, D)"]
    F --> G["Linear Classification Head<br/>(B, 10 Logits)"]
```

---

## 5. CNN vs. ViT Conceptual Comparison

| Property | Custom CNN Baseline (`CustomCNN`) | Custom ViT (From Scratch) | Pretrained `ViT-B/16` (Fine-Tuned) |
|---|---|---|---|
| **Core Operator** | 3×3 Local Convolutions + MaxPool | Global Multi-Head Self-Attention | Global Multi-Head Self-Attention |
| **Inductive Bias** | Strong (locality, translation equivariance) | Minimal (learned from data) | Pre-learned from ImageNet-1K (1.28M images) |
| **Receptive Field** | Grows hierarchically across stages | Global from Layer 1 | Global from Layer 1 |
| **Input Resolution** | `32 × 32` | `32 × 32` (`4×4` patches → 64 tokens) | `224 × 224` (`16×16` patches → 196 tokens) |
| **Sample Efficiency on CIFAR-10** | High | Moderate (requires stronger regularization) | Very High (transfer learning) |

---

## 6. Dataset & Preprocessing

- **Primary Benchmark**: CIFAR-10 (`torchvision.datasets.CIFAR10`), 60,000 RGB images (`32 × 32`), 10 classes (`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`).
- **Reproducible Splits (`seed=42`)**:
  - **Train**: 45,000 images (class-stratified 90% of official training set)
  - **Validation**: 5,000 images (class-stratified 10% of official training set; used for model selection and early stopping)
  - **Test**: 10,000 images (official test split; strictly held out until final evaluation)
- **Normalization**:
  - CIFAR-10 RGB mean `(0.4914, 0.4822, 0.4465)`, std `(0.2470, 0.2435, 0.2616)` for from-scratch models.
  - ImageNet RGB mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` with `224 × 224` resizing for pretrained `ViT-B/16`.
- **Training Augmentations**: `RandomCrop(size, padding=size//8, padding_mode="reflect")`, `RandomHorizontalFlip(p=0.5)`, and optional `ColorJitter(0.2, 0.2, 0.2, 0.05)` / `RandomRotation(15)`.
- Optional dataset loader hooks for **CIFAR-100** and **Tiny ImageNet** are included in `src/data/dataset.py`.

---

## 7. Installation

Tested on Windows with **Python 3.11.15**, **PyTorch 2.6.0+cu124**, and an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**.

```bash
git clone https://github.com/SohamBiswas-09/Vision-Transformer-for-Image-Classification.git
cd Vision-Transformer-for-Image-Classification

# Create virtual environment (uv or python -m venv)
uv venv .venv --python 3.11
# Activate on Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Activate on Linux/macOS: source .venv/bin/activate

# Install CUDA-enabled PyTorch (adjust index-url for your CUDA version or CPU)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install remaining dependencies
uv pip install -r requirements.txt
```

---

## 8. Training & Evaluation Instructions

```bash
# 1. Train Custom CNN Baseline (downloads CIFAR-10 if --download is passed)
python -m src.training.train --config configs/cnn_config.yaml --download

# 2. Train Custom Vision Transformer From Scratch
python -m src.training.train --config configs/vit_config.yaml

# 3. Fine-tune Pretrained ViT-B/16 & Generate 3-Way Comparison
python -m src.experiments.compare_models

# 4. Run Ablation Experiments
python -m src.experiments.patch_size
python -m src.experiments.encoder_depth
python -m src.experiments.augmentation

# 5. Generate Attention Visualizations
python -m src.visualization.generate_attention_gallery

# 6. Evaluate Any Saved Checkpoint Standalone
python -m src.training.evaluate --config configs/vit_config.yaml --checkpoint checkpoints/vit_scratch_cifar10_best.pt

# 7. Run Unit Tests
pytest -v
```

---

## 9. Actual Experimental Results

All experiments below were executed on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)** using PyTorch `2.6.0+cu124` with Automatic Mixed Precision (AMP) and fixed seed `42`. All reported test metrics were computed on the strictly held-out **10,000-image CIFAR-10 test set**.

### Experiments 1 & 6: Custom CNN, ResNet-18, Custom ViT (From Scratch & Regularized) & Pretrained ViT-B/16

| Model | Test Accuracy | Precision (Macro) | Recall (Macro) | Macro-F1 | Best Val Acc | Epochs | Train Time (s) | Trainable Params | Latency (ms/img) | Checkpoint (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Custom CNN Baseline** | **90.62%** | 0.9060 | 0.9062 | 0.9056 | 91.36% | 25 | 351.2 | 1,411,786 | 0.11 | 5.41 |
| **ResNet-18 (CIFAR-Adapted)** | **92.22%** | 0.9223 | 0.9222 | 0.9222 | 92.68% | 25 | 669.8 | 11,173,962 | 0.30 | 42.70 |
| **Custom ViT (From Scratch)** | **82.32%** | 0.8227 | 0.8232 | 0.8223 | 82.72% | 40 | 1007.9 | 3,195,146 | 0.41 | 12.23 |
| **Custom ViT + DropPath/Mixup/CutMix** | **82.94%** | 0.8290 | 0.8294 | 0.8278 | 83.28% | 60 | 1667.8 | 3,195,146 | 0.49 | 12.23 |
| **Pretrained ViT-B/16 (Fine-Tuned)** | **96.60%** | 0.9669 | 0.9660 | 0.9661 | 96.94% | 3 | 1774.9 | 85,806,346 | 10.79 | 327.39 |

#### Cross-Dataset Generalization: CIFAR-100 Benchmark (20 Epochs, 450 Train Samples/Class)

| Model | Dataset | Test Accuracy | Macro-F1 | Best Val Acc | Trainable Params | Train Time (s) |
|---|---|---:|---:|---:|---:|---:|
| **Custom CNN Baseline** | CIFAR-100 | **62.15%** | 0.6153 | 63.26% | 1,434,916 | 260.1 |
| **Custom ViT (From Scratch)** | CIFAR-100 | **50.12%** | 0.4936 | 50.54% | 3,218,276 | 518.5 |

**Scientific Interpretation**:
- Trained from scratch on 45,000 `32 × 32` images, the **Custom CNN Baseline (90.62%)** and **ResNet-18 (92.22%)** outperform the **Custom ViT (82.32%)** by `+8.30%` and `+9.90%` respectively. Adding Stochastic Depth (`DropPath=0.1`) + Mixup (`0.2`) + CutMix (`0.5`) over 60 epochs improves the from-scratch ViT to **82.94%** while lowering validation loss (`0.8766` vs. `0.8983`).
- On **CIFAR-100** (10× fewer samples per class), the from-scratch CNN advantage widens from `+8.30%` to **`+12.03%`** (`62.15%` vs. `50.12%`), directly quantifying ViT sample-efficiency sensitivity without pretraining.
- With large-scale ImageNet-1K pretraining (`ViT_B_16_Weights.IMAGENET1K_V1`), **Pretrained ViT-B/16** reaches **96.60%** test accuracy in just 3 epochs (1 frozen head warmup + 2 full fine-tuning epochs using micro-batch 16 × 4 gradient accumulation steps), outperforming ResNet-18 by `+4.38%` and from-scratch ViT by `+14.28%`—at the cost of `85.8M` parameters and `~100×` higher per-image inference latency (`10.79 ms` vs. `0.11 ms`).

![Model Comparison](results/figures/model_comparison.png)

| Custom CNN Baseline | Custom ViT (From Scratch) | Pretrained ViT-B/16 |
|---|---|---|
| ![CNN Curves](results/figures/cnn_training_curves.png) | ![ViT Curves](results/figures/vit_training_curves.png) | ![Pretrained ViT Curves](results/figures/pretrained_vit_training_curves.png) |
| ![CNN CM](results/figures/cnn_confusion_matrix.png) | ![ViT CM](results/figures/vit_confusion_matrix.png) | ![Pretrained ViT CM](results/figures/pretrained_vit_confusion_matrix.png) |

---

### Experiment 2: Patch Size Ablation (`embed_dim=192`, `depth=4`, `heads=6`, 10 epochs)

| Patch Size | Tokens ($N$) | Best Val Acc | Test Accuracy | Macro-F1 | Trainable Params | Train Time (s) | Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2 × 2` | 256 | 71.98% | **71.27%** | 0.7080 | 1,242,442 | 709.2 | 0.6911 |
| `4 × 4` | 64 | 69.64% | **68.79%** | 0.6836 | 1,212,490 | 253.5 | 0.2669 |
| `8 × 8` | 16 | 61.60% | **60.44%** | 0.6011 | 1,230,922 | 259.2 | 0.2732 |

- Smaller `2 × 2` patches preserve finer spatial granularity on `32 × 32` images (`+10.83%` over `8 × 8`), but quadruple token count from `64` to `256`, causing a `~2.8×` increase in training time and `~2.6×` higher inference latency due to quadratic $O(N^2)$ self-attention. `4 × 4` offers the best compute-accuracy trade-off.

![Patch Size Ablation](results/figures/exp_patch_size.png)

---

### Experiment 3: Transformer Encoder Depth (`patch=4×4`, `embed_dim=192`, `heads=6`, 10 epochs)

| Encoder Depth | Best Val Acc | Test Accuracy | Macro-F1 | Trainable Params | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| 2 layers | 66.00% | **64.68%** | 0.6415 | 618,442 | 244.4 |
| 4 layers | 69.72% | **68.79%** | 0.6836 | 1,212,490 | 243.1 |
| 6 layers | 70.26% | **69.80%** | 0.6940 | 1,806,538 | 253.4 |

- Increasing depth from 2 → 4 layers yields `+4.11%` test accuracy; increasing 4 → 6 yields a further `+1.01%` with diminishing returns within a 10-epoch budget.

![Encoder Depth Ablation](results/figures/exp_encoder_depth.png)

---

### Experiment 4: Attention Head Count (`patch=4×4`, `embed_dim=192`, `depth=4`, 10 epochs)

| Attention Heads | Head Dim ($d_k$) | Best Val Acc | Test Accuracy | Macro-F1 | Train Time (s) |
|---|---:|---:|---:|---:|---:|
| 2 heads | 96 | 68.54% | **66.80%** | 0.6635 | 266.6 |
| 4 heads | 48 | 68.78% | **68.15%** | 0.6776 | 251.4 |
| 8 heads | 24 | 69.62% | **69.04%** | 0.6865 | 246.7 |

- At identical parameter count (`1.21M`), splitting `embed_dim=192` into 8 heads improves test accuracy by `+2.24%` over 2 heads, enabling parallel specialization across distinct spatial/color subspaces.

![Attention Heads Ablation](results/figures/exp_attention_heads.png)

---

### Experiment 5: Data Augmentation Impact (`patch=4×4`, `embed_dim=192`, `depth=4`, `heads=6`, 10 epochs)

| Augmentation Policy | Final Train Acc | Best Val Acc | Test Accuracy | Train − Test Gap | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| No Augmentation | 76.90% | 69.96% | 69.50% | **+7.40%** | 0.6936 |
| RandomCrop + HorizontalFlip | 68.69% | **70.04%** | 69.30% | **−0.61%** | 0.6900 |
| Crop + Flip + ColorJitter | 66.83% | 69.64% | 68.79% | **−1.96%** | 0.6836 |

- Without augmentation, the ViT rapidly memorizes training samples (`+7.40%` train-test gap by epoch 10). Adding `RandomCrop + Flip` eliminates overfitting while matching validation accuracy, and adding `ColorJitter` provides stronger regularization that benefits longer schedules (used in our 40-epoch `vit_scratch_cifar10` run reaching `82.32%` with only a `3.4%` train-test gap).

![Augmentation Ablation](results/figures/exp_augmentation.png)

---

## 10. Attention Visualizations

We extract `[CLS]`-to-patch attention weights from all layers and heads of the trained custom ViT (`src/visualization/attention_maps.py`).

> **Scientific Caveat**: Self-attention maps are **diagnostic visualizations** showing which patch value vectors receive higher linear weights from the `[CLS]` token in a given layer and head. Because residual connections, MLP blocks, and multi-layer mixing transform representations non-linearly, attention weights should **not** automatically be interpreted as strict causal explanations of predictions.

| Head-wise Attention (Correct Prediction) | Head-wise Attention (Misclassification) |
|---|---|
| ![Heads Correct](results/figures/attention_heads_correct.png) | ![Heads Incorrect](results/figures/attention_heads_incorrect.png) |

| Layer-wise Progression (Correct Samples) | Layer-wise Progression (Misclassified Samples) |
|---|---|
| ![Layers Correct](results/figures/attention_layers_correct.png) | ![Layers Incorrect](results/figures/attention_layers_incorrect.png) |

### CNN Grad-CAM vs. ViT Attention Rollout

Side-by-side comparison of gradient-weighted activation maps (`CNNGradCAM` on the final convolutional stage of `CustomCNN`) against multi-layer `Attention Rollout` (Abnar & Zuidema, 2020) across all 6 Transformer encoder blocks:

![Grad-CAM vs Attention Rollout](results/figures/explainability_gradcam_vs_rollout.png)

### Academic Deliverables

- **Technical Report**: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- **Presentation Slides (Marp/Markdown)**: [docs/PRESENTATION_SLIDES.md](docs/PRESENTATION_SLIDES.md)

---

## 11. Interactive Streamlit Application

Run the interactive demonstration locally (requires trained checkpoints in `checkpoints/`):

```bash
streamlit run app/streamlit_app.py
```

Features:
- Select from a built-in **CIFAR-10 test sample gallery** or upload any RGB image.
- Choose between **Custom CNN Baseline**, **Custom ViT (From Scratch)**, and **Pretrained ViT-B/16**.
- View class probability distributions and **side-by-side CNN vs. ViT predictions**.
- Interactively inspect **layer-wise and head-wise diagnostic attention maps** on the Custom ViT.
- View held-out **Research Evaluation Metrics** in a dedicated tab clearly separated from single-image demo predictions.

---

## 12. Repository Structure

```text
Vision-Transformer-for-Image-Classification/
├── app/                         # Streamlit interactive demo
├── checkpoints/                 # Best model weights (gitignored except .gitkeep)
├── configs/                     # YAML configs (cnn, vit, experiments)
├── data/                        # Dataset download dir (raw data gitignored)
├── notebooks/                   # 01_dataset, 02_vit_arch, 03_experiment_analysis
├── results/
│   ├── experiment_logs/         # Epoch-wise CSV logs & TensorBoard runs
│   ├── figures/                 # Curves, confusion matrices, ablations, attention maps
│   └── metrics/                 # Full JSON & CSV evaluation reports
├── src/
│   ├── data/                    # Dataset loaders & preprocessing pipelines
│   ├── experiments/             # Comparative & ablation experiment scripts
│   ├── models/                  # Custom CNN, from-scratch ViT modules, Pretrained ViT
│   ├── training/                # Reusable Trainer, train.py, evaluate.py
│   ├── utils/                   # Seeding, YAML config, metrics & latency profiling
│   └── visualization/           # Attention map extraction & plotting utilities
├── tests/                       # Pytest unit tests (19 tests, CPU + CUDA)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 13. Limitations

- **Hardware & Epoch Budget**: All experiments were run on a single 4 GB VRAM GPU (`RTX 3050 Laptop`). From-scratch ViTs on CIFAR-10 typically benefit from 150–300 epochs with stronger augmentations (RandAugment, Mixup, CutMix, Stochastic Depth) to close the gap with CNNs.
- **Single-Seed Runs**: Main and ablation experiments use a single fixed seed (`42`) for reproducibility; multi-seed confidence intervals were not run due to compute constraints.
- **Attention Rollout vs. Raw Layer Attention**: Visualizations display per-layer and per-head `[CLS]` attention rather than full gradient-weighted attention rollout.

---

## 14. Future Improvements

- Add **Mixup / CutMix / RandAugment** and **Stochastic Depth (DropPath)** to study how modern regularization closes the from-scratch ViT vs. CNN gap on small datasets.
- Implement **Shifted Patch Tokenization (SPT)** and **Locality Self-Attention (LSA)** for small-scale ViTs.
- Extend benchmark evaluation to **CIFAR-100** and **Tiny ImageNet** using the existing configurable dataset loaders.
- Add **Attention Rollout** and **Grad-CAM** (for the CNN baseline) to compare spatial attribution across architectures.

---

## License

Released under the [MIT License](LICENSE). Pretrained `ViT-B/16` weights (`IMAGENET1K_V1`) are provided by PyTorch/Torchvision under the BSD-3-Clause license.
