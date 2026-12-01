#!/usr/bin/env python3
"""Имитация sd-cli: тот же вывод прогресса (\\r, MB/s, it/s), что у настоящего движка, и PNG на выходе."""
import json
import os
import sys
import time


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


if "--list-devices" in sys.argv:
    print("CUDA0\tNVIDIA GeForce RTX 4070 (fake)")
    print("CPU\tFake CPU")
    sys.exit(0)

with open(os.environ.get("FAKE_SD_LOG", "/tmp/fake-sd-args.log"), "a", encoding="utf-8") as f:
    f.write(json.dumps(sys.argv[1:], ensure_ascii=False) + "\n")
if arg("-M") == "upscale":  # увеличение ×4
    from PIL import Image
    with Image.open(arg("-i")) as im:
        im.resize((im.width * 4, im.height * 4), Image.BICUBIC).save(arg("-o", "output.png"))
    print("[INFO ] upscaled", flush=True)
    sys.exit(0)
steps = int(arg("--steps", "20"))
out = arg("-o", "output.png")
prompt = open(arg("--prompt-file"), encoding="utf-8").read()
with open(os.environ.get("FAKE_SD_LOG", "/tmp/fake-sd-args.log"), "a", encoding="utf-8") as f:
    f.write("PROMPT " + json.dumps(prompt, ensure_ascii=False) + "\n")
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
if arg("-M") == "vid_gen":  # видео: готовый крошечный ролик
    import shutil
    shutil.copyfile(os.environ["FAKE_WEBM"], out)
    print(f"[INFO ] save result video to '{out}'", flush=True)
    sys.exit(0)
from PIL import Image, ImageDraw  # noqa: E402

if arg("-r"):  # правка картинки: та же картинка с отметкой
    im = Image.open(arg("-r")).convert("RGB").resize((w, h))
    ImageDraw.Draw(im).rectangle([8, 8, 60, 60], fill=(255, 255, 255))
elif "plain" in prompt and "background" in prompt:  # просьба «без фона»: предмет на ровном светлом фоне
    im = Image.new("RGB", (w, h), (226, 226, 224))
    d = ImageDraw.Draw(im)
    d.polygon([(w // 2, h // 8), (w // 4, h * 3 // 4), (w * 3 // 4, h * 3 // 4)], fill=(34, 92, 52))
    d.rectangle([w // 2 - w // 40, h * 3 // 4, w // 2 + w // 40, h * 7 // 8], fill=(92, 60, 36))
else:
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(0, w, 4):
            c = (int(180 + 60 * x / w), int(150 + 70 * y / h), 120)
            for dx in range(4):
                if x + dx < w:
                    px[x + dx, y] = c
    ImageDraw.Draw(im).text((24, 24), prompt[:80], fill=(40, 40, 40))
n = int(arg("-b", "1"))
if n == 1:
    im.save(out)
else:
    base, ext = os.path.splitext(out)
    for k in range(n):
        im.save(f"{base}_{k}{ext}")
print(f"[INFO ] save result image to '{out}'", flush=True)
