import cv2
import numpy as np


def make_overlay(image_rgb, depth):
    valid = depth > 0
    overlay = image_rgb.copy()
    if np.any(valid):
        # Inverse depth gives nearby points warmer colours.
        values = np.zeros_like(depth, dtype=np.uint8)
        scaled = np.clip(255.0 * (1.0 - depth[valid] / 80.0), 0, 255)
        values[valid] = scaled.astype(np.uint8)
        colored = cv2.applyColorMap(values, cv2.COLORMAP_JET)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        overlay[valid] = (0.45 * overlay[valid] + 0.55 * colored[valid]).astype(np.uint8)
    return cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)


def save_depth(depth, path):
    out = np.zeros_like(depth, dtype=np.uint8)
    valid = depth > 0
    if np.any(valid):
        inv = 1.0 / np.maximum(depth[valid], 1e-3)
        inv = (inv - inv.min()) / (inv.max() - inv.min() + 1e-8)
        out[valid] = (255 * inv).astype(np.uint8)
    cv2.imwrite(str(path), cv2.applyColorMap(out, cv2.COLORMAP_JET))
