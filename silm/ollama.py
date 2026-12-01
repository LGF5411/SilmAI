"""Двигатель «Дизайнера» — Ollama, запущенная в фоне на этом компьютере."""
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import requests

log = logging.getLogger("silm.ollama")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DOWNLOAD_URL = "https://ollama.com/download"

RECOMMENDED = [
    {"name": "qwen3.5:9b", "note": "Быстрая, видит картинки — основная модель Дизайнера"},
    {"name": "gemma4:12b", "note": "Крупнее и медленнее, тоже видит картинки · 7,6 ГБ"},
]
STATUS_RU = {
    "pulling manifest": "Получаю список файлов",
    "verifying sha256 digest": "Проверяю файлы",
    "writing manifest": "Записываю",
    "removing any unused layers": "Убираю лишнее",
    "success": "Готово",
}


def _base():
    port = 11434
    host = os.environ.get("OLLAMA_HOST", "").strip().split("://")[-1].strip("/")
    if ":" in host:
        try:
            port = int(host.rsplit(":", 1)[1])
        except ValueError:
            pass
    return f"http://127.0.0.1:{port}"


BASE = _base()
_proc = None
_caps = {}


def exe():
    found = shutil.which("ollama")
    if found:
        return found
    if os.name == "nt":
        cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if cand.exists():
            return str(cand)
    return None


def version():
    try:
        r = requests.get(f"{BASE}/api/version", timeout=1.5)
        return r.json().get("version") if r.ok else None
    except (requests.RequestException, ValueError):
        return None


def ensure_running(wait=15.0):
    """Если Ollama установлена, но не запущена — тихо запустить её."""
    global _proc
    if version():
        return True
    path = exe()
    if not path:
        return False
    if _proc is None or _proc.poll() is not None:
        try:
            _proc = subprocess.Popen([path, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
            log.info("Запустил ollama serve (%s)", path)
        except OSError as e:
            log.warning("Не удалось запустить Ollama: %s", e)
            return False
    deadline = time.time() + wait
    while time.time() < deadline:
        time.sleep(0.4)
        if version():
            return True
    return False


def shutdown():
    """Выгрузить модели и остановить Ollama, если её запускала Silm."""
    unload_all()
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()


def capabilities(name, digest=""):
    key = (name, digest)
    if key in _caps:
        return _caps[key]
    try:
        r = requests.post(f"{BASE}/api/show", json={"model": name}, timeout=8)
        caps = (r.json().get("capabilities") or []) if r.ok else []
    except (requests.RequestException, ValueError):
        caps = []
    if caps:
        _caps[key] = caps
    return caps


def models():
    try:
        tags = requests.get(f"{BASE}/api/tags", timeout=4).json().get("models", [])
    except (requests.RequestException, ValueError):
        return []
    out = []
    for m in tags:
        caps = capabilities(m["name"], m.get("digest", ""))
        if caps and "completion" not in caps:
            continue  # модели-эмбеддинги в чат не годятся
        out.append({"name": m["name"], "size": m.get("size", 0),
                    "vision": "vision" in caps, "thinking": "thinking" in caps})
    return sorted(out, key=lambda m: m["name"])


def pull(name, task):
    layers = {}
    with requests.post(f"{BASE}/api/pull", json={"model": name, "stream": True}, stream=True, timeout=(10, 600)) as r:
        if not r.ok:
            raise RuntimeError(_error_text(r))
        for raw in r.iter_lines():
            if not raw:
                continue
            p = json.loads(raw)
            if p.get("error"):
                raise RuntimeError(p["error"])
            status = p.get("status", "")
            if p.get("digest") and p.get("total"):
                layers[p["digest"]] = (p.get("completed") or 0, p["total"])
            done = sum(c for c, _ in layers.values())
            total = sum(t for _, t in layers.values())
            msg = STATUS_RU.get(status, "Скачиваю" if status.startswith("pulling") else status)
            task.progress(done, total, msg)
            if status == "success":
                break
    _caps.clear()


def delete(name):
    r = requests.delete(f"{BASE}/api/delete", json={"model": name}, timeout=30)
    if not r.ok:
        raise RuntimeError(_error_text(r))
    _caps.clear()


def unload_all():
    try:
        for m in requests.get(f"{BASE}/api/ps", timeout=3).json().get("models", []):
            requests.post(f"{BASE}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
    except (requests.RequestException, ValueError):
        pass


def chat(model, messages, *, think=None, num_ctx=16384, keep_alive="30m", stream=True, timeout=900):
    body = {"model": model, "messages": messages, "stream": stream, "keep_alive": keep_alive,
            "options": {"num_ctx": num_ctx}}
    if think is not None:
        body["think"] = think
    return requests.post(f"{BASE}/api/chat", json=body, stream=stream, timeout=(5, timeout))


def _error_text(r):
    try:
        return r.json().get("error") or r.text
    except ValueError:
        return r.text or f"HTTP {r.status_code}"
