"""Двигатель «Картинок» — stable-diffusion.cpp (sd-cli) с CUDA.

Движок и модели скачиваются из программы. Каждая картинка рисуется отдельным
процессом sd-cli: он загружает модель, рисует и выходит, сам освобождая
видеопамять, — поэтому с языковой моделью они не мешают друг другу.
"""
import json
import logging
import random
import re
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
from collections import deque

from . import paths
from .tasks import Cancelled, download, remote_size

log = logging.getLogger("silm.images")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Windows: процесс не стартовал — нет нужной .dll. У sd-cli (сборка CUDA) это nvcuda.dll из драйвера NVIDIA.
DLL_NOT_FOUND = 0xC0000135
NO_DRIVER = ("Нет драйвера NVIDIA — без него движок картинок не запускается. "
             "Установите драйвер видеокарты с nvidia.com и перезапустите SilmAI.")


class NoDriver(RuntimeError):
    pass


def _no_dll(code):
    return code is not None and (code & 0xFFFFFFFF) == DLL_NOT_FOUND

# Версия движка закреплена: файлы и ключи командной строки проверены для неё.
ENGINE_TAG = "master-1158-b3319c0"
ENGINE_BASE = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{ENGINE_TAG}/"
ENGINE_FILES = ["sd-master-b3319c0-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip"]
ENGINE_SIZE = 991_543_566
EXE_NAME = "sd-cli.exe" if paths.WINDOWS else "sd-cli"

HF = "https://huggingface.co/"
CATALOG = {
    "sdxl": {
        "title": "SDXL 1.0",
        "note": "Базовая модель Stability AI. Её можно дообучить на ваш стиль прямо на RTX 4070",
        "size": 7_272_719_498,
        "files": [
            ("sd_xl_base_1.0.safetensors", HF + "stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors"),
            ("sdxl_vae-fp16-fix.safetensors", HF + "madebyollin/sdxl-vae-fp16-fix/resolve/main/sdxl_vae.safetensors"),
        ],
        "args": ["-m", "{sd_xl_base_1.0.safetensors}", "--vae", "{sdxl_vae-fp16-fix.safetensors}"],
        "steps": 28, "cfg": 6.0, "sampler": "dpm++2m", "scheduler": "karras",
    },
    # Z-Image Turbo (Tongyi Lab, Apache 2.0): файлы и ключи — по docs/models/z_image.md закреплённой версии движка.
    # Веса в оперативной памяти (--offload-to-cpu), на видеокарту — по очереди: так 12 ГБ хватает с запасом.
    "zimage": {
        "title": "Z-Image Turbo",
        "note": "Фотореализм — быстрее и реалистичнее SDXL. Модель Tongyi Lab (Alibaba)",
        "size": 10_225_000_000,
        "files": [
            ("z_image_turbo-Q8_0.gguf", HF + "leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q8_0.gguf"),
            ("Qwen3-4B-Instruct-2507-Q6_K.gguf",
             HF + "unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q6_K.gguf"),
            ("ae.safetensors", HF + "Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors"),
        ],
        "args": ["--diffusion-model", "{z_image_turbo-Q8_0.gguf}", "--llm", "{Qwen3-4B-Instruct-2507-Q6_K.gguf}",
                 "--vae", "{ae.safetensors}", "--offload-to-cpu"],
        "steps": 8, "cfg": 1.0, "sampler": None, "scheduler": None, "negative": False,
        "facts": [{"icon": "bolt", "text": "8 шагов"}, {"icon": "doc", "text": "Apache 2.0"}],
    },
}
CUSTOM_DEFAULTS = {"steps": 28, "cfg": 6.0, "sampler": "dpm++2m", "scheduler": "karras"}
RATIOS = {"1:1": (1024, 1024), "3:2": (1216, 832), "2:3": (832, 1216), "16:9": (1344, 768), "9:16": (768, 1344)}
NEGATIVE = "blurry, low quality, jpeg artifacts, distorted, deformed, watermark, signature, text, logo"
PROGRESS = re.compile(r"(\d+)/(\d+)\s*-\s*[\d.]+\s*(it/s|s/it|MB/s|GB/s)")
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
CUSTOM_EXT = (".safetensors", ".gguf", ".ckpt")
CURRENT = []  # процесс sd-cli, который рисует сейчас


def kill_current():
    for proc in list(CURRENT):
        if proc.poll() is None:
            proc.kill()


# ---------- движок ----------

def _meta():
    try:
        return json.loads((paths.ENGINE / "engine.json").read_text("utf-8"))
    except (OSError, ValueError):
        return {}


def engine_status():
    meta = _meta()
    installed = (paths.ENGINE / EXE_NAME).exists() and bool(meta)
    return {"installed": installed, "tag": meta.get("tag"), "outdated": installed and meta.get("tag") != ENGINE_TAG,
            "gpu": meta.get("gpu"), "devices": meta.get("devices", []), "driver": meta.get("driver", True),
            "size": ENGINE_SIZE}


def install_engine(task):
    tmp = paths.MODELS_DIR / "tmp" if paths.MODELS_DIR else paths.TMP  # архив ≈ 1 ГБ — на тот же диск, что и модели
    tmp.mkdir(parents=True, exist_ok=True)
    urls = [ENGINE_BASE + f for f in ENGINE_FILES]
    sizes = [remote_size(u) for u in urls]
    total = sum(sizes) if all(sizes) else ENGINE_SIZE
    base = 0
    zips = []
    for url, name, size in zip(urls, ENGINE_FILES, sizes):
        dest = tmp / name
        if not (dest.exists() and size and dest.stat().st_size == size):
            task.progress(base, total, f"Скачиваю {name}")
            download(url, dest, task, base, total)
        base += size or dest.stat().st_size
        zips.append(dest)
    task.progress(total, total, "Распаковываю")
    fresh = paths.ENGINE.with_name("sd.new")
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename.replace("\\", "/").split("/")[-1]
                with zf.open(info) as src, open(fresh / name, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    exe = fresh / EXE_NAME
    if not exe.exists():
        raise RuntimeError(f"В архиве движка нет {EXE_NAME}")
    if not paths.WINDOWS:
        exe.chmod(0o755)
    shutil.rmtree(paths.ENGINE, ignore_errors=True)
    fresh.replace(paths.ENGINE)
    for z in zips:
        z.unlink(missing_ok=True)
    task.progress(total, total, "Проверяю видеокарту")
    meta = {"tag": ENGINE_TAG, "installed": int(time.time())}
    meta.update(_probe())
    (paths.ENGINE / "engine.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
    log.info("Движок установлен: %s, устройства %s, драйвер %s", ENGINE_TAG, meta["devices"], meta["driver"])


def _probe():
    """Какие устройства видит движок. Без драйвера NVIDIA движок не стартует — это не ошибка установки."""
    try:
        devices = list_devices()
    except NoDriver:
        return {"devices": [], "gpu": None, "driver": False}
    gpu = next((d for n, d in devices if not n.upper().startswith("CPU")), None)
    return {"devices": devices, "gpu": gpu, "driver": True}


def refresh_devices():
    """При запуске программы: если видеокарту ещё не видели (например, драйвер поставили позже) — спросить снова."""
    st = engine_status()
    if not st["installed"] or (st["devices"] and st["driver"]):
        return
    meta = _meta()
    meta.update(_probe())
    (paths.ENGINE / "engine.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")


def list_devices():
    try:
        out = subprocess.run([str(paths.ENGINE / EXE_NAME), "--list-devices"], cwd=paths.ENGINE, capture_output=True,
                             stdin=subprocess.DEVNULL, timeout=90, creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError("Движок не ответил за 90 секунд") from e
    except OSError as e:
        raise RuntimeError(f"Движок не запустился: {e}") from e
    if _no_dll(out.returncode):
        raise NoDriver(NO_DRIVER)
    text = out.stdout.decode("utf-8", "replace")
    if out.returncode != 0:
        tail = (text + out.stderr.decode("utf-8", "replace")).strip().splitlines()[-5:]
        raise RuntimeError("Движок не запустился: " + " / ".join(tail))
    devices = []
    for line in text.splitlines():
        if "\t" in line:
            name, desc = line.split("\t", 1)
            devices.append([name.strip(), desc.strip()])
    return devices


# ---------- модели ----------

def _model_dir(mid):
    return paths.IMAGE_MODELS / mid


def models():
    out = []
    for mid, m in CATALOG.items():
        d = _model_dir(mid)
        out.append({"id": mid, "title": m["title"], "note": m["note"], "size": m["size"], "custom": False,
                    "installed": all((d / name).exists() for name, _ in m["files"]), "facts": m.get("facts", [])})
    if paths.IMAGE_MODELS.exists():
        for f in sorted(paths.IMAGE_MODELS.iterdir()):
            if f.is_file() and f.suffix.lower() in CUSTOM_EXT:
                out.append({"id": "file:" + f.name, "title": f.stem, "note": "Своя модель из папки models\\image",
                            "size": f.stat().st_size, "custom": True, "installed": True})
    return out


def model_ready(mid):
    return any(m["id"] == mid and m["installed"] for m in models())


def download_model(mid, task):
    m = CATALOG[mid]
    d = _model_dir(mid)
    d.mkdir(parents=True, exist_ok=True)
    urls = [(name, url) for name, url in m["files"] if not (d / name).exists()]
    sizes = [remote_size(url) for _, url in urls]
    total = sum(sizes) if all(sizes) else 0
    base = 0
    for (name, url), size in zip(urls, sizes):
        task.progress(base, total or None, f"Скачиваю {name}")
        download(url, d / name, task, base, total)
        base += size or (d / name).stat().st_size


def _resolve(mid):
    if mid.startswith("file:"):
        f = paths.IMAGE_MODELS / mid[5:]
        if not f.exists():
            raise RuntimeError("Файл модели не найден")
        return ["-m", str(f)], CUSTOM_DEFAULTS
    m = CATALOG.get(mid)
    if not m:
        raise RuntimeError("Неизвестная модель картинок")
    d = _model_dir(mid)
    args = [a[1:-1] if a.startswith("{") else a for a in m["args"]]
    args = [str(d / a) if a.endswith((".safetensors", ".gguf")) else a for a in args]
    return args, m


# ---------- рисование ----------

def generate(mid, prompt, ratio, out, on_event, cancel, seed=None, negative=NEGATIVE):
    exe = paths.ENGINE / EXE_NAME
    if not exe.exists():
        raise RuntimeError("Движок картинок не установлен — откройте настройки")
    args, p = _resolve(mid)
    w, h = RATIOS.get(ratio, RATIOS["1:1"])
    seed = random.randint(1, 2**31 - 1) if seed is None else int(seed)
    tag = uuid.uuid4().hex[:8]
    pf, nf = paths.TMP / f"prompt-{tag}.txt", paths.TMP / f"negative-{tag}.txt"
    pf.write_text(prompt, "utf-8")
    nf.write_text(negative, "utf-8")
    cmd = [str(exe), *args, "--prompt-file", str(pf)]
    if p.get("negative", True):  # при cfg 1 (Z-Image Turbo) отрицательное описание не используется
        cmd += ["--negative-prompt-file", str(nf)]
    cmd += ["-W", str(w), "-H", str(h), "--steps", str(p["steps"]), "--cfg-scale", str(p["cfg"])]
    if p.get("sampler"):
        cmd += ["--sampling-method", p["sampler"]]
    if p.get("scheduler"):
        cmd += ["--scheduler", p["scheduler"]]
    cmd += ["-s", str(seed), "-o", str(out)]
    log.info("sd-cli %s %dx%d seed=%d", mid, w, h, seed)
    proc = subprocess.Popen(cmd, cwd=paths.ENGINE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, creationflags=NO_WINDOW)

    def watch():
        while proc.poll() is None:
            if cancel.wait(0.3):
                proc.kill()
                return

    CURRENT.append(proc)
    threading.Thread(target=watch, daemon=True, name="sd-watch").start()
    tail = deque(maxlen=30)
    buf = b""
    phase = None
    try:
        while True:
            chunk = proc.stdout.read1(4096)
            if not chunk:
                break
            buf += chunk
            *lines, buf = re.split(rb"[\r\n]", buf)
            for raw in lines:
                line = ANSI.sub("", raw.decode("utf-8", "replace")).strip()
                if not line:
                    continue
                m = PROGRESS.search(line)
                if not m:
                    tail.append(line)
                    if "decod" in line.lower() and phase == "sample":
                        phase = "decode"
                        on_event({"t": "status", "d": "Проявляю картинку…"})
                    continue
                step, steps, unit = int(m.group(1)), int(m.group(2)), m.group(3)
                if unit in ("MB/s", "GB/s"):
                    if phase != "load":
                        phase = "load"
                    on_event({"t": "progress", "phase": "load", "step": step, "steps": steps})
                elif phase != "decode":
                    phase = "sample"
                    on_event({"t": "progress", "phase": "sample", "step": step, "steps": steps})
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
        if proc in CURRENT:
            CURRENT.remove(proc)
        pf.unlink(missing_ok=True)
        nf.unlink(missing_ok=True)
    if cancel.is_set():
        raise Cancelled()
    if _no_dll(proc.returncode):
        raise RuntimeError(NO_DRIVER)
    if proc.returncode != 0 or not out.exists():
        log.error("sd-cli код %s:\n%s", proc.returncode, "\n".join(tail))
        hint = " · ".join(list(tail)[-4:])
        raise RuntimeError(f"Движок завершился с ошибкой (код {proc.returncode}). {hint}")
    return {"seed": seed, "width": w, "height": h}
