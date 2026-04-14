"""
depth_estimation.py
-------------------
Single Image Depth Estimation using MiDaS CNN (software inference).

Usage:
    python depth_estimation.py --input <path_to_image> [--output <output_path>]

Requirements:
    torch, torchvision, opencv-python, Pillow, matplotlib
"""

import argparse
import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def load_midas_model(model_type="MiDaS_small"):
    """
    Load a pretrained MiDaS model from torch.hub.
    model_type options: 'MiDaS_small', 'DPT_Large', 'DPT_Hybrid'
    """
    print(f"[INFO] Loading MiDaS model: {model_type}")
    model = torch.hub.load("intel-isl/MiDaS", model_type)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[INFO] Model loaded on: {device}")
    return model, device


def load_transforms(model_type="MiDaS_small"):
    """Load the appropriate MiDaS transforms for preprocessing."""
    midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    if model_type in ("DPT_Large", "DPT_Hybrid"):
        return midas_transforms.dpt_transform
    return midas_transforms.small_transform


def preprocess_image(image_path, transform, device):
    """
    Load and preprocess a single RGB image for MiDaS inference.
    Steps: load → BGR→RGB → normalize → tensorize
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)
    return img_rgb, input_batch


def estimate_depth(model, input_batch, original_shape):
    """
    Run MiDaS inference and resize depth map to original image dimensions.
    Returns normalized depth map (0–1).
    """
    with torch.no_grad():
        prediction = model(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=original_shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    # Normalize to [0, 1]
    depth_min, depth_max = depth_map.min(), depth_map.max()
    if depth_max - depth_min > 1e-8:
        depth_map = (depth_map - depth_min) / (depth_max - depth_min)
    return depth_map


def save_and_visualize(original_img, depth_map, output_path):
    """Save the depth map and display side-by-side comparison."""
    # Save depth map as grayscale PNG
    depth_uint8 = (depth_map * 255).astype(np.uint8)
    cv2.imwrite(output_path, depth_uint8)
    print(f"[INFO] Depth map saved to: {output_path}")

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(original_img)
    axes[0].set_title("Input RGB Image")
    axes[0].axis("off")

    axes[1].imshow(depth_map, cmap="inferno")
    axes[1].set_title("Predicted Depth Map")
    axes[1].axis("off")

    plt.tight_layout()
    vis_path = output_path.replace(".png", "_comparison.png")
    plt.savefig(vis_path, dpi=150)
    plt.show()
    print(f"[INFO] Comparison saved to: {vis_path}")


def main():
    parser = argparse.ArgumentParser(description="MiDaS Single Image Depth Estimation")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument(
        "--output", default="depth_output.png", help="Path to save depth map"
    )
    parser.add_argument(
        "--model_type",
        default="MiDaS_small",
        choices=["MiDaS_small", "DPT_Large", "DPT_Hybrid"],
        help="MiDaS model variant",
    )
    args = parser.parse_args()

    model, device = load_midas_model(args.model_type)
    transform = load_transforms(args.model_type)

    original_img, input_batch = preprocess_image(args.input, transform, device)
    depth_map = estimate_depth(model, input_batch, original_img.shape)
    save_and_visualize(original_img, depth_map, args.output)


if __name__ == "__main__":
    main()
