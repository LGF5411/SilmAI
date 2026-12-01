"""Где лежат файлы программы.

Ресурсы (интерфейс, шрифты, исходные правила) едут внутри SilmAI.exe, а всё, что
программа создаёт или скачивает (чаты, проекты, навыки, модели, движок, примеры
для обучения), лежит в %LOCALAPPDATA%\\SilmAI — так обновление exe ничего не стирает.
SILM_HOME переопределяет эту папку (для проверок и переносной версии).
"""
import os
import sys
from pathlib import Path

from . import APP_NAME

FROZEN = bool(getattr(sys, "frozen", False))
WINDOWS = os.name == "nt"


def resource(*parts):
    base = getattr(sys, "_MEIPASS", None) or Path(__file__).resolve().parent.parent
    return Path(base).joinpath(*parts)


def _home():
    if os.environ.get("SILM_HOME"):
        return Path(os.environ["SILM_HOME"])
    if WINDOWS:
        local = Path(os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local"))
        new, old = local / APP_NAME, local / "Silm"
        if old.is_dir() and not new.exists():  # папка версии 0.2 (до переименования) — переносим целиком
            try:
                old.rename(new)
            except OSError:
                return old
        return new
    return Path.home() / ".local" / "share" / APP_NAME.lower()


HOME = _home()
CHATS = HOME / "chats"
FILES = HOME / "files"
DATASET = HOME / "dataset"
DATASET_IMAGES = DATASET / "images"
PROMPTS = HOME / "prompts"
PROJECTS = HOME / "projects"
SKILLS = HOME / "skills"
TMP = HOME / "tmp"
LOG = HOME / "silm.log"
SETTINGS = HOME / "settings.json"
STORAGE = HOME / "storage.json"  # своя папка моделей (например, D:\\SilmAI) — меняет только перенос в storage.py
MODELS_DIR = None
ENGINE = IMAGE_MODELS = CUTOUT = UPSCALE = LORAS = TRAIN = None


def apply_models_dir(root):
    """Куда смотрят движок и модели: своя папка (D:\\SilmAI → engine\\sd, image, cutout) или папка данных."""
    global MODELS_DIR, ENGINE, IMAGE_MODELS, CUTOUT, UPSCALE, LORAS, TRAIN
    MODELS_DIR = Path(root) if root else None
    if MODELS_DIR:
        ENGINE, IMAGE_MODELS, CUTOUT = MODELS_DIR / "engine" / "sd", MODELS_DIR / "image", MODELS_DIR / "cutout"
        UPSCALE, LORAS, TRAIN = MODELS_DIR / "upscale", MODELS_DIR / "loras", MODELS_DIR / "train"
    else:
        ENGINE, IMAGE_MODELS, CUTOUT = HOME / "engine" / "sd", HOME / "models" / "image", HOME / "models" / "cutout"
        UPSCALE, LORAS, TRAIN = HOME / "models" / "upscale", HOME / "models" / "loras", HOME / "train"


def _saved_models_dir():
    try:
        import json
        return json.loads(STORAGE.read_text("utf-8")).get("models_dir") or None
    except (OSError, ValueError):
        return None


apply_models_dir(_saved_models_dir())


def ensure():
    for d in (CHATS, FILES, DATASET_IMAGES, PROMPTS, PROJECTS, SKILLS, TMP):
        d.mkdir(parents=True, exist_ok=True)
    for d in (ENGINE, IMAGE_MODELS, CUTOUT, UPSCALE, LORAS):  # своя папка моделей может быть на отключённом диске — не падаем
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass


def clean_tmp(max_age=3600):
    """Убрать старые профили браузера для снимков и забытые файлы описаний."""
    import shutil
    import time
    now = time.time()
    for p in TMP.glob("*"):
        try:
            if now - p.stat().st_mtime > max_age and (p.name.startswith(("shot-", "prompt-", "negative-"))):
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        except OSError:
            pass
