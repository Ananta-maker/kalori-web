"""Dipakai bersama oleh training dan server agar hasilnya konsisten."""
import numpy as np
from PIL import Image, ImageOps

def preprocess(source):
    img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
    img = ImageOps.fit(img, (224, 224), Image.BILINEAR)          # potong tengah jadi persegi
    return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0   # (3, 224, 224)
