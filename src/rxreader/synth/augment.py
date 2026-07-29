import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # silence the version-check message

import random

import albumentations as A
import numpy as np
from PIL import Image


def phone_photo(img: Image.Image, rng: random.Random) -> Image.Image:
    """Perspective, +-4 deg rotation, blur, noise, brightness/contrast and JPEG; seeded from rng."""
    # Pad with paper before the warp so perspective/rotation cannot cut into the text, then shrink back.
    arr = np.asarray(img.convert("RGB"))
    pad = int(max(arr.shape[:2]) * 0.15)
    arr = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    paper = tuple(int(v) for v in arr[0, 0])
    aug = A.Compose(
        [
            A.Perspective(scale=(0.01, 0.04), fill=paper, p=1),
            A.Rotate(limit=(-4, 4), fill=paper, p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=0.7),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.8),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1),
            A.ImageCompression(quality_range=(40, 90), p=1),
        ],
        seed=rng.randrange(2**31),
    )
    out = Image.fromarray(aug(image=arr)["image"])
    return out.resize(img.size, Image.LANCZOS)
