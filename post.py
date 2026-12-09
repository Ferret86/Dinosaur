#!/usr/bin/env python3
"""Schritt 8 – Post-Processing: Glow/Bloom, Kontrast, Farbgrading, Vignette, Filmkorn."""
import sys, numpy as np
from PIL import Image, ImageFilter


def blur(arr, r):
    im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32) / 255.0


def post(inp, out, seed=3, bloom=0.55, grain=0.022, vignette=0.45, contrast=0.12):
    img = np.asarray(Image.open(inp).convert('RGB'), dtype=np.float32) / 255.0
    h, w, _ = img.shape
    lum = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    # Glow: helle Bereiche weichzeichnen und addieren (warm getönt = Halation)
    hi = np.clip((img - 0.50) / 0.5, 0, 1) * (lum[..., None] > 0.5)
    g = blur(hi, w * 0.006) * 0.6 + blur(hi, w * 0.022) * 0.9 + blur(hi, w * 0.06) * 0.8
    g *= np.array([1.0, 0.86, 0.70], dtype=np.float32)
    img = 1 - (1 - img) * (1 - np.clip(g * bloom, 0, 1))
    # Kontrast (S-Kurve) + leichte Teal/Orange-Teilung
    img = np.clip(img, 0, 1)
    s = img * img * (3 - 2 * img)
    img = img * (1 - contrast) + s * contrast * 2.0 - contrast * img * 0
    l2 = (img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))[..., None]
    shadows = (1 - l2) ** 2
    img = img + shadows * np.array([-0.008, 0.004, 0.022], dtype=np.float32)
    img = img + l2 ** 2 * np.array([0.02, 0.008, -0.015], dtype=np.float32)
    # leichte chromatische Aberration zum Bildrand
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - w / 2) / (w / 2)
    sh = (dx * 1.6).astype(np.float32)
    def shift(c, k):
        xs = np.clip((xx + k * sh).astype(int), 0, w - 1)
        return img[yy, xs, c]
    img = np.stack([shift(0, 1), img[..., 1], shift(2, -1)], axis=-1)
    # Vignette
    ry = (yy - h / 2) / (h / 2); rx = (xx - w / 2) / (w / 2)
    v = 1 - vignette * np.clip((rx ** 2 * 0.8 + ry ** 2) / 1.7, 0, 1) ** 1.2
    img = img * v[..., None]
    # Filmkorn (luminanz-abhängig)
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (h, w)).astype(np.float32)
    n = blur(np.repeat(((n * 0.5 + 0.5))[..., None], 3, -1), 0.6)[..., 0] - 0.5
    lum2 = img @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    amp = grain * (0.5 + 1.2 * (1 - np.abs(lum2 - 0.4) * 1.4).clip(0, 1))
    img = img + (n * amp * 3.0)[..., None]
    Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)).save(out)


if __name__ == '__main__':
    post(sys.argv[1], sys.argv[2])
