"""
preprocess.py
-------------
Image preprocessing utilities for Single Image Depth Estimation.

Handles:
- Image loading and resizing
- Pixel normalization
- Data augmentation (random crop, flip, rotation, noise)
- Depth map normalization
"""

import cv2
import numpy as np
from PIL import Image
import random


def load_image(path, target_size=None):
    """Load an image and optionally resize it. Returns numpy array (RGB)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if target_size:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
    return img


def normalize_image(img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """
    Normalize image pixels to ImageNet statistics.
    Input: uint8 numpy array (H, W, 3)
    Output: float32 numpy array normalized to ~[-2, 2]
    """
    img = img.astype(np.float32) / 255.0
    img = (img - np.array(mean)) / np.array(std)
    return img


def normalize_depth(depth_map):
    """Normalize depth map to [0, 1] range."""
    d_min, d_max = depth_map.min(), depth_map.max()
    if d_max - d_min < 1e-8:
        return np.zeros_like(depth_map, dtype=np.float32)
    return ((depth_map - d_min) / (d_max - d_min)).astype(np.float32)


def random_horizontal_flip(img, depth, p=0.5):
    """Randomly flip image and depth map horizontally."""
    if random.random() < p:
        img = cv2.flip(img, 1)
        depth = cv2.flip(depth, 1)
    return img, depth


def random_crop(img, depth, crop_size):
    """Randomly crop image and depth map to crop_size (h, w)."""
    h, w = img.shape[:2]
    ch, cw = crop_size
    if h < ch or w < cw:
        raise ValueError(f"Image ({h}x{w}) smaller than crop size ({ch}x{cw})")
    top = random.randint(0, h - ch)
    left = random.randint(0, w - cw)
    img = img[top : top + ch, left : left + cw]
    depth = depth[top : top + ch, left : left + cw]
    return img, depth


def add_gaussian_noise(img, sigma=5.0):
    """Add Gaussian noise for data augmentation."""
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy


def preprocess_for_inference(image_path, input_size=(384, 384)):
    """
    Full preprocessing pipeline for inference.
    Returns: normalized float32 CHW tensor ready for model input.
    """
    img = load_image(image_path, target_size=input_size)
    img_norm = normalize_image(img)
    # HWC → CHW
    img_chw = np.transpose(img_norm, (2, 0, 1))
    # Add batch dimension
    img_batch = np.expand_dims(img_chw, axis=0)
    return img_batch.astype(np.float32)
