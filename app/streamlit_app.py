"""Interactive Streamlit Demonstration for Vision Transformer vs. CNN Image Classification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import CIFAR10_CLASSES
from src.data.preprocessing import CIFAR10_MEAN, CIFAR10_STD, IMAGENET_MEAN, IMAGENET_STD
from src.models.cnn import CustomCNN
from src.models.pretrained_vit import PretrainedViT
from src.models.vit import VisionTransformer
from src.utils.config import load_config
from src.visualization.attention_maps import extract_cls_attention_maps, upsample_attention_map
from src.visualization.explainability import CNNGradCAM, compute_attention_rollout

st.set_page_config(
    page_title="Vision Transformer (ViT) vs CNN — CIFAR-10 Lab",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def load_models() -> dict[str, tuple[torch.nn.Module, int, tuple[float, ...], tuple[float, ...]]]:
    """Load available trained checkpoints on CPU/CUDA for interactive inference."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded: dict[str, tuple[torch.nn.Module, int, tuple[float, ...], tuple[float, ...]]] = {}

    cnn_ckpt = ROOT_DIR / "checkpoints" / "cnn_baseline_cifar10_best.pt"
    if cnn_ckpt.exists():
        cnn_cfg = load_config(ROOT_DIR / "configs" / "cnn_config.yaml")["model"]
        cnn = CustomCNN(num_classes=int(cnn_cfg["num_classes"]), dropout=float(cnn_cfg["dropout"]))
        state = torch.load(cnn_ckpt, map_location=device, weights_only=False)
        cnn.load_state_dict(state["model_state_dict"])
        cnn.to(device).eval()
        loaded["Custom CNN Baseline"] = (cnn, 32, CIFAR10_MEAN, CIFAR10_STD)

    vit_ckpt = ROOT_DIR / "checkpoints" / "vit_scratch_cifar10_best.pt"
    if vit_ckpt.exists():
        vit_cfg = load_config(ROOT_DIR / "configs" / "vit_config.yaml")["model"]
        vit = VisionTransformer(
            image_size=int(vit_cfg["image_size"]),
            patch_size=int(vit_cfg["patch_size"]),
            in_channels=int(vit_cfg.get("in_channels", 3)),
            num_classes=int(vit_cfg["num_classes"]),
            embed_dim=int(vit_cfg["embed_dim"]),
            depth=int(vit_cfg["depth"]),
            num_heads=int(vit_cfg["num_heads"]),
            mlp_dim=int(vit_cfg["mlp_dim"]),
            dropout=float(vit_cfg.get("dropout", 0.1)),
            emb_dropout=float(vit_cfg.get("emb_dropout", 0.1)),
        )
        state = torch.load(vit_ckpt, map_location=device, weights_only=False)
        vit.load_state_dict(state["model_state_dict"])
        vit.to(device).eval()
        loaded["Custom ViT (From Scratch)"] = (vit, 32, CIFAR10_MEAN, CIFAR10_STD)

    pre_ckpt = ROOT_DIR / "checkpoints" / "pretrained_vit_b16_cifar10_best.pt"
    if pre_ckpt.exists():
        pre_vit = PretrainedViT(num_classes=10, pretrained=False)
        state = torch.load(pre_ckpt, map_location=device, weights_only=False)
        pre_vit.load_state_dict(state["model_state_dict"])
        pre_vit.to(device).eval()
        loaded["Pretrained ViT-B/16 (Fine-Tuned)"] = (pre_vit, 224, IMAGENET_MEAN, IMAGENET_STD)

    return loaded


@st.cache_resource
def load_sample_gallery() -> list[tuple[str, Image.Image]]:
    """Load one representative CIFAR-10 test image per class if local data exists."""
    data_dir = ROOT_DIR / "data"
    if not (data_dir / "cifar-10-batches-py").exists():
        return []
    ds = datasets.CIFAR10(root=str(data_dir), train=False, download=False)
    seen: set[int] = set()
    gallery: list[tuple[str, Image.Image]] = []
    for img, label in ds:
        if label not in seen:
            seen.add(label)
            gallery.append((CIFAR10_CLASSES[label], img))
        if len(seen) == len(CIFAR10_CLASSES):
            break
    return gallery


def preprocess_pil(
    image: Image.Image,
    image_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> torch.Tensor:
    tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return tf(image.convert("RGB"))


@torch.no_grad()
def predict_single(
    model: torch.nn.Module,
    image: Image.Image,
    image_size: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> tuple[str, np.ndarray]:
    device = next(model.parameters()).device
    tensor = preprocess_pil(image, image_size, mean, std).unsqueeze(0).to(device)
    logits = model(tensor)
    probs = torch.softmax(logits[0], dim=-1).cpu().numpy()
    return CIFAR10_CLASSES[int(np.argmax(probs))], probs


def main() -> None:
    st.title("Vision Transformer (ViT) vs. CNN — CIFAR-10 Research Demo")
    st.caption(
        "Interactive demo for single-image inference and diagnostic self-attention visualization. "
        "Note: Demo predictions on individual images are illustrative and distinct from the "
        "held-out 10,000-image CIFAR-10 research benchmark metrics below."
    )

    tab_demo, tab_metrics = st.tabs(["Interactive Prediction & Attention", "Research Evaluation Metrics"])

    with tab_demo:
        models_map = load_models()
        if not models_map:
            st.warning(
                "No trained checkpoints found in `checkpoints/`. Run training first "
                "(e.g., `python -m src.training.train --config configs/vit_config.yaml`)."
            )
            return

        col_left, col_right = st.columns([1, 2])
        with col_left:
            source = st.radio("Image Source", ["CIFAR-10 Sample Gallery", "Upload Image"])
            selected_image: Image.Image | None = None
            true_label_note = ""

            if source == "CIFAR-10 Sample Gallery":
                gallery = load_sample_gallery()
                if not gallery:
                    st.info("Local CIFAR-10 dataset not found in `data/`. Please upload an image instead.")
                else:
                    names = [f"{i}: {cls_name}" for i, (cls_name, _) in enumerate(gallery)]
                    choice = st.selectbox("Choose a CIFAR-10 test sample", names)
                    idx = int(choice.split(":")[0])
                    true_label_note, selected_image = gallery[idx]
            else:
                uploaded = st.file_uploader("Upload an RGB image (PNG/JPG)", type=["png", "jpg", "jpeg"])
                if uploaded is not None:
                    selected_image = Image.open(uploaded).convert("RGB")

            model_choice = st.selectbox("Primary Model", list(models_map.keys()))

            if selected_image is not None:
                st.image(
                    selected_image.resize((192, 192), Image.NEAREST),
                    caption=f"Input Image{f' (True CIFAR-10 class: {true_label_note})' if true_label_note else ''}",
                )

        with col_right:
            if selected_image is None:
                st.info("Select a gallery sample or upload an image to run inference.")
            else:
                model, img_size, mean, std = models_map[model_choice]
                pred_class, probs = predict_single(model, selected_image, img_size, mean, std)

                st.subheader(f"Prediction ({model_choice}): `{pred_class}` ({probs.max():.2%})")
                prob_df = pd.DataFrame(
                    {"Class": CIFAR10_CLASSES, "Probability": probs}
                ).sort_values("Probability", ascending=False)
                st.bar_chart(prob_df.set_index("Class"))

                # Side-by-side CNN vs ViT comparison
                if len(models_map) > 1:
                    st.markdown("#### Side-by-Side Model Comparison (Demo Prediction)")
                    comp_rows = []
                    for name, (m, sz, mu, sd) in models_map.items():
                        p_cls, p_vec = predict_single(m, selected_image, sz, mu, sd)
                        comp_rows.append(
                            {
                                "Model": name,
                                "Predicted Class": p_cls,
                                "Confidence": f"{p_vec.max():.2%}",
                            }
                        )
                    st.table(pd.DataFrame(comp_rows))

                # Attention visualization for custom ViT
                if "Custom ViT (From Scratch)" in models_map:
                    st.markdown("#### Custom ViT Diagnostic CLS-to-Patch Attention Map")
                    st.caption(
                        "Attention maps show which image patches receive higher [CLS] self-attention "
                        "weights in the selected layer/head; they are diagnostic rather than causal explanations."
                    )
                    vit_model, vit_size, vit_mean, vit_std = models_map["Custom ViT (From Scratch)"]
                    device = next(vit_model.parameters()).device
                    vit_tensor = preprocess_pil(selected_image, vit_size, vit_mean, vit_std)
                    _, _, layer_grids = extract_cls_attention_maps(vit_model, vit_tensor, device)

                    c1, c2 = st.columns(2)
                    layer_idx = c1.slider("Transformer Layer", 1, len(layer_grids), len(layer_grids)) - 1
                    num_heads = layer_grids[layer_idx].shape[0]
                    head_option = c2.selectbox(
                        "Attention Head", ["Mean across heads"] + [f"Head {h + 1}" for h in range(num_heads)]
                    )

                    if head_option == "Mean across heads":
                        grid = layer_grids[layer_idx].mean(axis=0)
                    else:
                        head_idx = int(head_option.split()[-1]) - 1
                        grid = layer_grids[layer_idx][head_idx]

                    amap = upsample_attention_map(grid, target_size=128)
                    img_vis = np.asarray(selected_image.resize((128, 128))) / 255.0

                    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
                    axes[0].imshow(img_vis)
                    axes[0].set_title("Input (Resized)")
                    axes[0].axis("off")

                    axes[1].imshow(amap, cmap="inferno")
                    axes[1].set_title(f"Attention (L{layer_idx + 1}, {head_option})")
                    axes[1].axis("off")

                    axes[2].imshow(img_vis)
                    axes[2].imshow(amap, cmap="inferno", alpha=0.55)
                    axes[2].set_title("Overlay")
                    axes[2].axis("off")

                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    # Side-by-side CNN Grad-CAM vs ViT Attention Rollout
                    if "Custom CNN Baseline" in models_map:
                        st.markdown("#### Explainability Comparison: CNN Grad-CAM vs. ViT Attention Rollout")
                        cnn_model, cnn_size, cnn_mean, cnn_std = models_map["Custom CNN Baseline"]
                        cnn_tensor = preprocess_pil(selected_image, cnn_size, cnn_mean, cnn_std)
                        gradcam = CNNGradCAM(cnn_model, cnn_model.features[-1].block[3])
                        try:
                            _, _, cam = gradcam.compute(cnn_tensor)
                        finally:
                            gradcam.remove_hooks()
                        cam_up = upsample_attention_map(cam, target_size=128)

                        with torch.no_grad():
                            _, raw_attn_maps = vit_model.forward_with_attention(
                                vit_tensor.unsqueeze(0).to(device)
                            )
                            rollout_grid = compute_attention_rollout(raw_attn_maps, head_fusion="mean")
                        rollout_up = upsample_attention_map(rollout_grid, target_size=128)

                        fig2, ax2 = plt.subplots(1, 3, figsize=(9, 3))
                        ax2[0].imshow(img_vis)
                        ax2[0].set_title("Input")
                        ax2[0].axis("off")

                        ax2[1].imshow(img_vis)
                        ax2[1].imshow(cam_up, cmap="jet", alpha=0.5)
                        ax2[1].set_title("CNN Grad-CAM")
                        ax2[1].axis("off")

                        ax2[2].imshow(img_vis)
                        ax2[2].imshow(rollout_up, cmap="inferno", alpha=0.55)
                        ax2[2].set_title("ViT Attention Rollout")
                        ax2[2].axis("off")

                        fig2.tight_layout()
                        st.pyplot(fig2)
                        plt.close(fig2)

    with tab_metrics:
        st.subheader("Held-Out CIFAR-10 Test Set Evaluation (10,000 Images)")
        comp_csv = ROOT_DIR / "results" / "metrics" / "model_comparison.csv"
        if comp_csv.exists():
            st.dataframe(pd.read_csv(comp_csv), use_container_width=True)
        else:
            st.info("Run comparative evaluation to populate `results/metrics/model_comparison.csv`.")

        fig_dir = ROOT_DIR / "results" / "figures"
        figure_files = [
            ("Model Comparison", "model_comparison.png"),
            ("Patch Size Ablation", "exp_patch_size.png"),
            ("Encoder Depth Ablation", "exp_encoder_depth.png"),
            ("Attention Heads Ablation", "exp_attention_heads.png"),
            ("Data Augmentation Ablation", "exp_augmentation.png"),
        ]
        cols = st.columns(2)
        for idx, (label, fname) in enumerate(figure_files):
            fpath = fig_dir / fname
            if fpath.exists():
                cols[idx % 2].image(str(fpath), caption=label, use_container_width=True)


if __name__ == "__main__":
    main()
