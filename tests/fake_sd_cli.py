#!/usr/bin/env python3
"""Имитация sd-cli: тот же вывод прогресса (\\r, MB/s, it/s), что у настоящего движка, и PNG на выходе."""
import sys
import time


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


if "--list-devices" in sys.argv:
    print("CUDA0\tNVIDIA GeForce RTX 4070 (fake)")
    print("CPU\tFake CPU")
    sys.exit(0)

steps = int(arg("--steps", "20"))
out = arg("-o", "output.png")
prompt = open(arg("--prompt-file"), encoding="utf-8").read()
w, h = int(arg("-W", "512")), int(arg("-H", "512"))
print("[INFO ] stable-diffusion.cpp fake", flush=True)
for i in range(1, 11):
    sys.stdout.write(f"\r|{'#' * (i * 5):<50}| {i:2d}/10 -  512.00MB/s\x1b[K" + ("\n" if i == 10 else ""))
    sys.stdout.flush()
    time.sleep(0.05)
for i in range(1, steps + 1):
    sys.stdout.write(f"\r|{'=' * int(i / steps * 50):<50}| {i:2d}/{steps} -   9.80it/s\x1b[K" + ("\n" if i == steps else ""))
    sys.stdout.flush()
    time.sleep(0.04)
print("[INFO ] decoding 1 latents", flush=True)
from PIL import Image, ImageDraw  # noqa: E402

im = Image.new("RGB", (w, h))
px = im.load()
for y in range(h):
    for x in range(0, w, 4):
        c = (int(180 + 60 * x / w), int(150 + 70 * y / h), 120)
        for dx in range(4):
            if x + dx < w:
                px[x + dx, y] = c
ImageDraw.Draw(im).text((24, 24), prompt[:80], fill=(40, 40, 40))
im.save(out)
print(f"[INFO ] save result image to '{out}'", flush=True)
