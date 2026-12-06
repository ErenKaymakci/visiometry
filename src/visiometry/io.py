"""Minimal image I/O. PGM (P5, 8/16-bit) and .npy are built in; other formats use Pillow."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def write_pgm(path, image: np.ndarray) -> None:
    img = np.asarray(image)
    if img.ndim != 2 or img.dtype not in (np.uint8, np.uint16):
        raise ValueError("write_pgm needs a 2D uint8 or uint16 array")
    maxval = 255 if img.dtype == np.uint8 else 65535
    h, w = img.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n{maxval}\n".encode("ascii"))
        f.write(img.astype(">u2").tobytes() if maxval > 255 else img.tobytes())


def read_pgm(path) -> np.ndarray:
    data = Path(path).read_bytes()
    tokens, pos, n = [], 0, len(data)
    while len(tokens) < 4:
        while pos < n and data[pos : pos + 1].isspace():
            pos += 1
        if pos >= n:
            raise ValueError("truncated PGM header")
        if data[pos : pos + 1] == b"#":
            nl = data.find(b"\n", pos)
            if nl < 0:
                raise ValueError("truncated PGM header")
            pos = nl + 1
            continue
        end = pos
        while end < n and not data[end : end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    pos += 1  # single whitespace after maxval
    if tokens[0] != b"P5":
        raise ValueError("only binary PGM (P5) is supported")
    w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    dt = np.uint8 if maxval < 256 else np.dtype(">u2")
    if len(data) - pos < w * h * np.dtype(dt).itemsize:
        raise ValueError("truncated PGM pixel data")
    img = np.frombuffer(data, dtype=dt, count=w * h, offset=pos).reshape(h, w)
    return img.astype(np.uint16) if maxval >= 256 else img.copy()


def imread(path) -> np.ndarray:
    """Read an image as a 2D grayscale array (8/16-bit preserved where possible)."""
    p = Path(path)
    if p.suffix.lower() in (".pgm", ".pnm"):
        return read_pgm(p)
    if p.suffix.lower() == ".npy":
        return np.load(p)
    try:
        from PIL import Image
    except ImportError as e:
        raise ImportError("reading this format needs Pillow: pip install Pillow") from e
    im = Image.open(p)
    if im.mode not in ("L", "I;16", "I", "F"):
        im = im.convert("L")
    return np.asarray(im)
