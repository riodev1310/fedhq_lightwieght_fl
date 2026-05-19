from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def save_rgb_png(path: str | Path, rgb: np.ndarray) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, channels = arr.shape
    if channels != 3:
        raise ValueError("Expected HxWx3 RGB image")
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))
    data = b"\x89PNG\r\n\x1a\n"
    data += _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    data += _chunk(b"IDAT", zlib.compress(raw, level=9))
    data += _chunk(b"IEND", b"")
    path.write_bytes(data)
    return str(path)


def save_heatmap_png(values: np.ndarray, path: str | Path, size: int = 320) -> str:
    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim != 2:
        vals = vals.reshape(1, -1)
    lo, hi = float(vals.min()), float(vals.max())
    norm = np.zeros_like(vals) if hi == lo else (vals - lo) / (hi - lo)
    cell_h = max(1, size // max(norm.shape[0], 1))
    cell_w = max(1, size // max(norm.shape[1], 1))
    img = np.ones((cell_h * norm.shape[0], cell_w * norm.shape[1], 3), dtype=np.uint8) * 255
    for r in range(norm.shape[0]):
        for c in range(norm.shape[1]):
            v = int(255 - 180 * norm[r, c])
            img[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = np.array([v, v, 255], dtype=np.uint8)
    return save_rgb_png(path, img)


def save_line_png(values: np.ndarray, path: str | Path, width: int = 640, height: int = 320) -> str:
    vals = np.asarray(values, dtype=np.float64)
    img = np.ones((height, width, 3), dtype=np.uint8) * 255
    if len(vals) == 0:
        return save_rgb_png(path, img)
    lo, hi = float(vals.min()), float(vals.max())
    ys = np.full(len(vals), height // 2) if hi == lo else (height - 24 - ((vals - lo) / (hi - lo)) * (height - 48)).astype(int)
    xs = np.linspace(24, width - 24, len(vals)).astype(int)
    for i in range(1, len(vals)):
        _draw_line(img, int(xs[i - 1]), int(ys[i - 1]), int(xs[i]), int(ys[i]), (33, 93, 177))
    for x, y in zip(xs, ys):
        img[max(0, y - 2) : min(height, y + 3), max(0, x - 2) : min(width, x + 3)] = np.array([33, 93, 177], dtype=np.uint8)
    return save_rgb_png(path, img)


def _draw_line(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if 0 <= y0 < img.shape[0] and 0 <= x0 < img.shape[1]:
            img[y0, x0] = np.array(color, dtype=np.uint8)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy
