"""Настройки (settings.json) и правила моделей (prompts/*.txt)."""
import json
import threading

from . import paths

DEFAULTS = {
    "designer_model": "qwen3.5:9b",
    "image_model": "sdxl",
    "image_style": "",
    "style_strength": 0.6,  # сила своего стиля: 0,4 слабо · 0,6 средне · 0,85 сильно
    "think": True,
    "translate": True,
    "scene_blend": True,
    "context_tokens": 16384,
}
PROMPT_NAMES = ("designer", "critique", "image", "check")
_lock = threading.Lock()


def load():
    data = dict(DEFAULTS)
    try:
        saved = json.loads(paths.SETTINGS.read_text("utf-8"))
        data.update({k: v for k, v in saved.items() if k in DEFAULTS and type(v) is type(DEFAULTS[k])})
    except (OSError, ValueError):
        pass
    return data


def update(patch):
    with _lock:
        cur = load()
        for k, v in (patch or {}).items():
            if k in DEFAULTS and type(v) is type(DEFAULTS[k]):
                cur[k] = v
        tmp = paths.SETTINGS.with_suffix(".tmp")
        tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=2), "utf-8")
        tmp.replace(paths.SETTINGS)
        return cur


def prompt_default(name):
    return paths.resource("prompts", f"{name}.txt").read_text("utf-8").strip()


def prompt(name):
    custom = paths.PROMPTS / f"{name}.txt"
    try:
        text = custom.read_text("utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    return prompt_default(name)


def set_prompt(name, text):
    if name not in PROMPT_NAMES:
        raise ValueError(name)
    custom = paths.PROMPTS / f"{name}.txt"
    if text is None or not text.strip() or text.strip() == prompt_default(name):
        custom.unlink(missing_ok=True)
    else:
        custom.write_text(text.strip() + "\n", "utf-8")


def prompts():
    return {n: {"text": prompt(n), "custom": (paths.PROMPTS / f"{n}.txt").exists()} for n in PROMPT_NAMES}
