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
ENGINE = HOME / "engine" / "sd"
IMAGE_MODELS = HOME / "models" / "image"
CUTOUT = HOME / "models" / "cutout"
DATASET = HOME / "dataset"
DATASET_IMAGES = DATASET / "images"
PROMPTS = HOME / "prompts"
PROJECTS = HOME / "projects"
SKILLS = HOME / "skills"
TMP = HOME / "tmp"
LOG = HOME / "silm.log"
SETTINGS = HOME / "settings.json"


def ensure():
    for d in (CHATS, FILES, ENGINE, IMAGE_MODELS, CUTOUT, DATASET_IMAGES, PROMPTS, PROJECTS, SKILLS, TMP):
        d.mkdir(parents=True, exist_ok=True)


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
