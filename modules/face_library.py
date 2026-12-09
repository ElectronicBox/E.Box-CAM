"""Folder-based source-face library.

Scans a user-chosen folder for images, groups them by subfolder, and
provides cached thumbnails for the UI.  Only the top level of
subfolders is considered (one level deep), which matches the
"Iranian Actors / American" categorization use case.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from modules import imread_unicode
from modules.gpu_processing import gpu_cvt_color

# Reuse the canonical extension set so dialogs and scanner can't drift.
from modules.globals import IMAGE_EXTENSIONS


# Sentinel label for images that live directly in the chosen folder.
ROOT_LABEL = "Uncategorized"


def _is_image_file(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def scan_face_library(root: str) -> List[Dict]:
    """Return [{'label': str, 'path': str, 'images': [str, ...]}, ...].

    Images directly under *root* go into a ``ROOT_LABEL`` group.
    Each immediate subfolder becomes its own labelled group.
    Subfolders with no images are skipped.
    Non-image files are ignored.
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        return []

    groups: List[Dict] = []

    # Loose images at the root of the chosen folder
    root_images = sorted(
        os.path.join(root, f)
        for f in os.listdir(root)
        if os.path.isfile(os.path.join(root, f)) and _is_image_file(f)
    )
    if root_images:
        groups.append({
            "label": ROOT_LABEL,
            "path": root,
            "images": root_images,
        })

    # One level of subfolders
    for entry in sorted(os.listdir(root)):
        sub = os.path.join(root, entry)
        if not os.path.isdir(sub):
            continue
        imgs = sorted(
            os.path.join(sub, f)
            for f in os.listdir(sub)
            if os.path.isfile(os.path.join(sub, f)) and _is_image_file(f)
        )
        if imgs:
            groups.append({
                "label": entry,
                "path": sub,
                "images": imgs,
            })

    return groups


@lru_cache(maxsize=512)
def load_thumbnail(path: str, size: int = 72) -> np.ndarray:
    """Return a BGR thumbnail of *path* (cached by path+size).

    Uses centre-crop so all thumbnails are square, which keeps the grid tidy.
    Returns a grey placeholder on failure rather than raising.
    """
    img = imread_unicode(path)
    if img is None:
        return np.full((size, size, 3), 60, dtype=np.uint8)

    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = img[y0:y0 + side, x0:x0 + side]

    # gpu_resize keeps the CUDA path when available; INTER_AREA is best
    # for downscaling and matches the grid's use case.
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)