import cv2
import numpy as np

def create_overlay(image_rgb, binary_mask):
    """
    Creates a visual overlay where the predicted water mask is
    colored blue over the original RGB satellite image.
    """

    if binary_mask.max() > 1:
        binary_mask = (binary_mask > 127).astype(np.uint8)

    overlay = image_rgb.copy()

    water_color = [0, 112, 255]

    overlay[binary_mask == 1] = water_color

    alpha = 0.5
    blended = cv2.addWeighted(
        overlay,
        alpha,
        image_rgb,
        1 - alpha,
        0
    )

    return blended