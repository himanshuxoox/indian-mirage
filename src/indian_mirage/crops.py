"""Cut text-line crops out of a photo the same way PaddleOCR's OCR pipeline does.

The fixed-detector evaluation (Phase 1) runs the PP-OCRv5 detector once, saves
its boxes, and lets every recognizer read the same crops. For the PaddleOCR
recognizer to score the same on our crops as inside its own pipeline, the crops
must be identical, so this file follows PaddleX's ``CropByPolys`` (quad mode)
step for step: minimum-area rectangle around the box, corners ordered, a
perspective warp with cubic interpolation and replicated borders, and a 90°
turn for tall crops.

Phase 2 adds the pipeline's text-line orientation step: when its classifier
says a line is upside down, PaddleOCR turns the crop by 180° before reading it
(``rotate_like_paddlex``).

Adapted from PaddleX 3.7 (paddlex/inference/pipelines/components/common/
crop_image_regions.py and warp_image.py), Apache License 2.0, Copyright (c) 2024
PaddlePaddle Authors.

Images are numpy arrays as OpenCV loads them (H x W x 3, BGR, uint8).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _cv2():
    import cv2  # comes with paddleocr / opencv; imported lazily so the module loads without it
    return cv2


def order_minarea_box(poly: Sequence[Sequence[float]]) -> np.ndarray:
    """Minimum-area rectangle around ``poly``, corners ordered TL, TR, BR, BL (float32, 4 x 2)."""
    cv2 = _cv2()
    rect = cv2.minAreaRect(np.array(poly).astype(np.int32))
    points = sorted(list(cv2.boxPoints(rect)), key=lambda p: p[0])
    # the two left-most points: the upper one is top-left
    if points[1][1] > points[0][1]:
        index_a, index_d = 0, 1
    else:
        index_a, index_d = 1, 0
    # the two right-most points: the upper one is top-right
    if points[3][1] > points[2][1]:
        index_b, index_c = 2, 3
    else:
        index_b, index_c = 3, 2
    return np.array([points[index_a], points[index_b], points[index_c], points[index_d]], dtype=np.float32)


def rotate_crop(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Perspective-warp the quadrilateral ``box`` (TL, TR, BR, BL) to an upright rectangle."""
    cv2 = _cv2()
    box = np.asarray(box, dtype=np.float32)
    if box.shape != (4, 2):
        raise ValueError(f"box must be 4 x 2, got {box.shape}")
    width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(box, target)
    crop = cv2.warpPerspective(img, matrix, (width, height),
                               borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    if crop.shape[0] and crop.shape[1] and crop.shape[0] / crop.shape[1] >= 1.5:
        crop = np.rot90(crop)  # tall box: assume vertical text, turn it on its side
    return crop


def crop_quad(img: np.ndarray, poly: Sequence[Sequence[float]]) -> np.ndarray:
    """One text-line crop for a detected box, identical to PaddleOCR's pipeline crop."""
    return rotate_crop(img, order_minarea_box(poly))


def is_empty(crop: np.ndarray) -> bool:
    """PaddleOCR drops boxes whose crop has no pixels; so do we."""
    return crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0


def rotate_like_paddlex(image: np.ndarray, angle: float) -> np.ndarray:
    """Turn ``image`` by ``angle`` degrees (counter-clockwise) exactly as PaddleX's ``rotate_image``.

    The output canvas grows to hold the turned image; cubic interpolation, black
    border. For 180° this is a flip plus a one-pixel shift with a black edge, not
    ``np.rot90``, and we keep that so recognizers read the same pixels as the pipeline.
    """
    if angle < 0 or angle >= 360:
        raise ValueError("angle should be in range [0, 360)")
    if angle < 1e-7:
        return image
    cv2 = _cv2()
    h, w = image.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = np.abs(mat[0, 0]), np.abs(mat[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    mat[0, 2] += (new_w - w) / 2
    mat[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(image, mat, (new_w, new_h), flags=cv2.INTER_CUBIC)


def apply_orientation(crop: np.ndarray, indicator: int) -> np.ndarray:
    """The crop the recognizer reads after the orientation step.

    ``indicator`` is the pipeline's per-line value: 1 = upside down (turn 180°),
    0 = upright, -1 = orientation step switched off.
    """
    return rotate_like_paddlex(crop, 180) if int(indicator) == 1 else crop
