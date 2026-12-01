"""Обучение своего стиля (LoRA) для SilmAI Turbo на фото человека.

Тренер — AI Toolkit (ostris, MIT) закреплённой версии в папке моделей: <папка>\\train\\ai-toolkit.
Окружение ставит его же manager (uv, Python 3.12, torch под видеокарту, зависимости, MinGit) — без веб-интерфейса
и Node.js. Учим Z-Image Turbo (Tongyi-MAI/Z-Image-Turbo в формате diffusers, ≈ 21 ГБ один раз в train\\hf) с адаптером
ostris v2: готовый LoRA работает с нашим GGUF Turbo за те же 8 шагов (sd-cli --lora-model-dir + <lora:имя:сила>).
Настройки — как у AI Toolkit для 12 ГБ: qfloat8 для модели и текстового кодировщика, low_vram, 512/768 px, ранг 16.
"""
import base64
import io
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import zipfile
from pathlib import Path

from . import ollama, paths
from .tasks import Cancelled, download, no_space, NoSpace

log = logging.getLogger(__name__)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

AITK_COMMIT = "e811eda3e4ab1684542eafc63ad3648d8dc532d9"  # ostris/ai-toolkit, 01.12.2026
AITK_URL = f"https://codeload.github.com/ostris/ai-toolkit/zip/{AITK_COMMIT}"
UV_VERSION = "0.13.11"
UV_URL = f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-x86_64-pc-windows-msvc.zip"
BASE_REPO = "Tongyi-MAI/Z-Image-Turbo"
ADAPTER = "ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors"
ENV_NEED = 9_000_000_000    # uv, Python, torch, библиотеки, MinGit
BASE_NEED = 22_000_000_000  # базовая модель для обучения — один раз
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
LENGTHS = {"short": 1500, "normal": 2500, "long": 3500}
MIN_PHOTOS, MAX_PHOTOS = 5, 150
STRENGTH = 0.85  # сила стиля при рисовании
# Видеопамять 12 ГБ: текстовый кодировщик (Qwen3-4B) всегда держим в оперативной памяти и подаём на видеокарту по слоям,
# саму модель — целиком на видеокарте; если всё равно не хватило — следующая попытка выгружает и её часть.
# Без этого на RTX 4070 кэш подписей упал: PyTorch занял 26 ГБ (12 видеопамяти + общая память Windows).
OFFLOAD = (0.0, 0.5, 1.0)  # доля слоёв модели в оперативной памяти — по попыткам
OOM = re.compile(r"out of memory|OutOfMemoryError|CUDA error: out of memory", re.I)
SLUG = re.compile(r"[^a-z0-9]+")
TRANSLIT = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
                          "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
                          "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch",
                          "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya", "õ": "o", "ä": "a", "ö": "o",
                          "ü": "u"})

CAPTION = ("Write one caption in English for this photo. It will be used to train an image model. Start with "
           "\"{trigger}, a photograph of\" and say plainly what is visible: the main subject, the place, the light and "
           "time of day, colours, materials and the camera angle. 15 to 40 words, one line, no opinions and no words such "
           "as beautiful, stunning, realistic or 8k. Answer with the caption only.")

SETUP = '''"""SilmAI: окружение AI Toolkit без веб-интерфейса — uv, MinGit, venv, torch под видеокарту, зависимости."""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from manager import detect as detect_mod, env, gitwin, spec as spec_mod, uvbin  # noqa: E402
from manager.util import REPO_ROOT, venv_python  # noqa: E402


def main():
    detection = detect_mod.detect()
    spec = spec_mod.build_spec(detection)
    print("SILM_STEP spec " + str(spec.backend), flush=True)
    uvbin.ensure_uv()
    print("SILM_STEP git", flush=True)
    gitwin.ensure_git()
    os.environ["PATH"] = os.path.join(REPO_ROOT, ".mingit", "cmd") + os.pathsep + os.environ.get("PATH", "")
    print("SILM_STEP venv", flush=True)
    env.ensure_venv(spec)
    env.write_sitecustomize(spec=spec)
    print("SILM_STEP torch", flush=True)
    changed = env.ensure_torch(spec)
    print("SILM_STEP requirements", flush=True)
    env.ensure_requirements(spec, force=changed)
    env.write_sitecustomize(spec=spec)
    code = ("import json, torch, diffusers, peft; "
            "print(json.dumps({'torch': torch.__version__, 'cuda': torch.cuda.is_available(), "
            "'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}))")
    r = subprocess.run([venv_python(), "-c", code], capture_output=True, text=True)
    lines = (r.stdout or "").strip().splitlines()
    print("SILM_CHECK " + (lines[-1] if lines else "{}"), flush=True)
    if r.returncode != 0:
        print((r.stderr or "")[-3000:], flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
'''


# ---------- где что лежит ----------

def toolkit():
    return paths.TRAIN / "ai-toolkit"


def venv_python():
    v = toolkit() / ".venv"
    return v / "Scripts" / "python.exe" if paths.WINDOWS else v / "bin" / "python3"


def marker():
    return paths.TRAIN / "ready.json"


def hf_home():
    return paths.TRAIN / "hf"


def _read_json(p):
    try:
        return json.loads(Path(p).read_text("utf-8"))
    except (OSError, ValueError):
        return None


def base_downloaded():
    d = hf_home() / "hub" / ("models--" + BASE_REPO.replace("/", "--")) / "snapshots"
    try:
        return any(f.name.endswith(".safetensors") for f in d.rglob("*"))
    except OSError:
        return False


def status():
    m = _read_json(marker()) or {}
    ready = m.get("root") == str(paths.TRAIN) and venv_python().exists() and (toolkit() / "run.py").exists()
    return {"installed": bool(ready), "moved": bool(m) and not ready, "need": ENV_NEED, "base_need": BASE_NEED,
            "base_downloaded": base_downloaded(), "torch": m.get("torch"), "gpu": m.get("gpu"),
            "lengths": LENGTHS, "styles": styles()}


def styles():
    out = []
    try:
        files = sorted(paths.LORAS.glob("*.safetensors"))
    except OSError:
        return out
    for f in files:
        meta = _read_json(f.with_suffix(".json")) or {}
        out.append({"name": f.stem, "title": meta.get("title") or f.stem, "trigger": meta.get("trigger") or "",
                    "base": meta.get("base") or "zimage", "photos": meta.get("photos"), "steps": meta.get("steps"),
                    "created": meta.get("created"), "size": f.stat().st_size})
    return out


def style(name):
    return next((s for s in styles() if s["name"] == name), None)


def delete_style(name):
    if not name or not re.fullmatch(r"[a-z0-9_]{1,40}", name):
        raise ValueError("неверное имя")
    for ext in (".safetensors", ".json"):
        (paths.LORAS / f"{name}{ext}").unlink(missing_ok=True)
    for d in (paths.TRAIN / "output" / name, paths.TRAIN / "datasets" / name):
        shutil.rmtree(d, ignore_errors=True)
    (paths.TRAIN / "jobs" / f"{name}.json").unlink(missing_ok=True)


def slug(title):
    s = SLUG.sub("_", (title or "").lower().translate(TRANSLIT)).strip("_")[:32]
    return s or "style"


def need_bytes(kind):
    """Сколько места нужно: установке — окружение; обучению — базовая модель, если её ещё нет."""
    if kind == "trainer":
        return 0 if status()["installed"] else ENV_NEED
    return (0 if base_downloaded() else BASE_NEED) + 1_000_000_000


# ---------- процессы ----------

def _env():
    env = os.environ.copy()
    for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONEXECUTABLE", "PIP_CONFIG_FILE",
              "PIP_REQUIRE_VIRTUALENV", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYENV_ROOT", "PYENV_VERSION"):
        env.pop(k, None)
    tk, tmp = toolkit(), paths.TRAIN / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update({
        # всё тяжёлое — в папке моделей, не на диске C: интерпретатор, кэш пакетов, временные файлы, базовая модель
        "UV_PYTHON_INSTALL_DIR": str(tk / ".uv" / "python"),
        "UV_CACHE_DIR": str(paths.TRAIN / "uv-cache"),
        "PIP_CACHE_DIR": str(paths.TRAIN / "pip-cache"),
        "HF_HOME": str(hf_home()),
        "TEMP": str(tmp), "TMP": str(tmp), "TMPDIR": str(tmp),
        "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "NO_ALBUMENTATIONS_UPDATE": "1",
        "PATH": os.pathsep.join([str(tk / ".uv"), str(tk / ".mingit" / "cmd"), env.get("PATH", "")]),
    })
    return env


def _kill(p):
    if p.poll() is not None:
        return
    try:
        if paths.WINDOWS:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, creationflags=NO_WINDOW)
        else:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        pass


def _run(task, cmd, cwd, on_line, log_path=None):
    """Запустить процесс, отдавать его строки (tqdm пишет через \\r); при остановке задачи — убить всё дерево."""
    kw = {"cwd": str(cwd), "env": _env(), "stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.STDOUT}
    if paths.WINDOWS:
        # скрытая консоль, которую наследуют дочерние uv, pip, git, nvidia-smi — без мелькающих чёрных окон
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        kw["startupinfo"] = si
        kw["creationflags"] = subprocess.CREATE_NEW_CONSOLE | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen([str(c) for c in cmd], **kw)
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            if task.cancel_event.is_set():
                _kill(p)
                return
    threading.Thread(target=watch, daemon=True).start()
    tail, buf = [], b""
    lf = open(log_path, "ab") if log_path else None
    try:
        while True:
            chunk = p.stdout.read1(65536)
            if not chunk:
                break
            if lf:
                lf.write(chunk)
                lf.flush()
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for raw in parts:
                s = raw.decode("utf-8", "replace").strip()
                if s:
                    tail.append(s)
                    del tail[:-60]
                    on_line(s)
        if buf.strip():
            s = buf.decode("utf-8", "replace").strip()
            tail.append(s)
            on_line(s)
        code = p.wait()
    except BaseException:
        _kill(p)
        raise
    finally:
        stop.set()
        if lf:
            lf.close()
    if task.cancel_event.is_set():
        raise Cancelled()
    return code, tail


def _why(tail, default):
    """Понятная причина по последним строкам вывода."""
    text = "\n".join(tail)
    if OOM.search(text):
        return ("Не хватило видеопамяти даже в самом экономном режиме. Закройте программы, которые используют "
                "видеокарту (игры, браузер с видео), и запустите снова.")
    if no_space(text):
        return "На диске закончилось место."
    if re.search(r"(ConnectionError|ReadTimeout|Max retries exceeded|getaddrinfo failed|SSLError)", text):
        return "Оборвалась связь при скачивании — запустите снова, скачивание продолжится."
    last = [s for s in tail if not s.startswith(("SILM_", "  0%", "100%"))][-3:]
    return default + (": " + " / ".join(x[:160] for x in last) if last else "")


# ---------- установка ----------

def _extract_toolkit(z, dest):
    tmp = dest.with_name("ai-toolkit-new")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            rel = info.filename.split("/", 1)[1] if "/" in info.filename else ""
            if not rel:
                continue
            target = tmp / rel
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    dest.mkdir(parents=True, exist_ok=True)
    for item in tmp.iterdir():  # своё окружение (.venv, .uv, .mingit) остаётся на месте
        target = dest / item.name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        shutil.move(str(item), str(target))
    shutil.rmtree(tmp, ignore_errors=True)


def install(task):
    t, tk = paths.TRAIN, toolkit()
    t.mkdir(parents=True, exist_ok=True)
    old = _read_json(marker())
    if old and old.get("root") != str(t):  # папку моделей перенесли: окружение привязано к старому пути
        task.progress(0, 0, "Убираю окружение со старого места")
        for d in (tk / ".venv", tk / ".uv" / "python"):
            shutil.rmtree(d, ignore_errors=True)
    marker().unlink(missing_ok=True)

    if (_read_json(t / "toolkit.json") or {}).get("commit") != AITK_COMMIT or not (tk / "run.py").exists():
        task.progress(0, 0, "Скачиваю AI Toolkit")
        z = t / "ai-toolkit.zip"
        download(AITK_URL, z, task)
        task.progress(0, 0, "Распаковываю AI Toolkit")
        _extract_toolkit(z, tk)
        z.unlink(missing_ok=True)
        (t / "toolkit.json").write_text(json.dumps({"commit": AITK_COMMIT}), "utf-8")

    uv = tk / ".uv" / ("uv.exe" if paths.WINDOWS else "uv")
    if not uv.exists():
        uv.parent.mkdir(parents=True, exist_ok=True)
        if paths.WINDOWS:
            task.progress(0, 0, "Скачиваю uv")
            z = t / "uv.zip"
            download(UV_URL, z, task)
            with zipfile.ZipFile(z) as zf:
                name = next(n for n in zf.namelist() if n.endswith("uv.exe"))
                with zf.open(name) as src, open(uv, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            z.unlink(missing_ok=True)
        else:
            found = shutil.which("uv")
            if not found:
                raise RuntimeError("нет uv")
            shutil.copy2(found, uv)

    task.progress(0, 0, "Скачиваю Python 3.12")
    code, tail = _run(task, [uv, "python", "install", "3.12"], tk, lambda s: None)
    if code != 0:
        raise RuntimeError(_why(tail, "Python не установился"))
    code, tail = _run(task, [uv, "python", "find", "3.12", "--managed-python"], tk, lambda s: None)
    py = next((s for s in reversed(tail) if s.lower().endswith(("python.exe", "python3", "python"))), None)
    if code != 0 or not py:
        raise RuntimeError(_why(tail, "Не нашёлся Python 3.12"))

    (tk / "silm_setup.py").write_text(SETUP, "utf-8")
    stage = {"text": "Готовлю окружение"}
    names = {"git": "Скачиваю Git (MinGit)", "venv": "Создаю окружение Python",
             "torch": "Скачиваю torch для видеокарты (≈ 3 ГБ)", "requirements": "Ставлю библиотеки обучения"}
    check = {}

    def on_line(s):
        if s.startswith("SILM_STEP "):
            stage["text"] = names.get(s.split()[1], stage["text"])
            task.progress(0, 0, stage["text"])
        elif s.startswith("SILM_CHECK "):
            try:
                check.update(json.loads(s[11:]))
            except ValueError:
                pass
        else:
            task.progress(0, 0, f"{stage['text']} · {s[:90]}")
    code, tail = _run(task, [py, "silm_setup.py"], tk, on_line, t / "install.log")
    if code != 0:
        raise RuntimeError(_why(tail, "Окружение обучения не установилось"))
    if not check.get("cuda"):
        raise RuntimeError("torch установился, но не видит видеокарту (CUDA). Обновите драйвер NVIDIA и установите снова.")
    marker().write_text(json.dumps({"root": str(t), "torch": check.get("torch"), "gpu": check.get("gpu"),
                                    "commit": AITK_COMMIT, "at": time.time()}, ensure_ascii=False), "utf-8")
    log.info("Обучение установлено: torch %s, %s", check.get("torch"), check.get("gpu"))


# ---------- набор фото ----------

def _big_enough(f):
    from PIL import Image
    try:
        with Image.open(f) as im:  # читается только заголовок
            return min(im.size) >= 384
    except OSError:
        return False


def photos_in(folder):
    d = Path(folder)
    if not d.is_dir():
        raise RuntimeError("Папка с фото не найдена")
    out = sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXT and _big_enough(f))
    if len(out) < MIN_PHOTOS:
        raise RuntimeError(f"В папке {len(out)} подходящих фото (от 384 px по короткой стороне) — нужно хотя бы {MIN_PHOTOS}, лучше 20–40")
    return out[:MAX_PHOTOS]


def _vision_model(preferred):
    ms = [m for m in ollama.models() if m.get("vision")]
    return next((m["name"] for m in ms if m["name"] == preferred), ms[0]["name"] if ms else None)


def _caption(model, jpg_bytes, trigger):
    small = _small(jpg_bytes)
    msgs = [{"role": "user", "content": CAPTION.format(trigger=trigger), "images": [base64.b64encode(small).decode()]}]
    info = next((m for m in ollama.models() if m["name"] == model), None)
    r = ollama.chat(model, msgs, think=False if info and info.get("thinking") else None, keep_alive="5m",
                    stream=False, timeout=240, num_ctx=4096)
    if not r.ok:
        raise RuntimeError(ollama._error_text(r))
    text = ((r.json().get("message") or {}).get("content") or "").strip().strip('"')
    text = re.sub(r"(?is)^.*?</think>", "", text).strip().splitlines()[0] if text else ""
    if not text:
        return f"{trigger}, a photograph"
    return text if text.lower().startswith(trigger) else f"{trigger}, {text[0].lower() + text[1:]}"


def _small(jpg_bytes, side=768):
    from PIL import Image
    with Image.open(io.BytesIO(jpg_bytes)) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return buf.getvalue()


def prepare(task, name, folder, trigger, designer_model):
    """Фото → набор: JPEG до 1536 px и подпись к каждому (Дизайнер со зрением)."""
    from PIL import Image, ImageOps
    src = photos_in(folder)
    ds = paths.TRAIN / "datasets" / name
    manifest = [[f.name, f.stat().st_size] for f in src]
    if (_read_json(ds / "manifest.json") or {}).get("photos") == manifest and len(list(ds.glob("*.txt"))) == len(src):
        return len(src)  # тот же набор уже готов — продолжаем обучение без новых подписей
    shutil.rmtree(ds, ignore_errors=True)
    ds.mkdir(parents=True)
    model = _vision_model(designer_model)
    if model and not ollama.ensure_running():
        model = None
    skipped = 0
    for i, f in enumerate(src, 1):
        task.progress(0, 0, f"Готовлю фото {i} из {len(src)}" + (" и подписываю их (Дизайнер)" if model else ""))
        try:
            with Image.open(f) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                if min(im.size) < 384:
                    skipped += 1
                    continue
                im.thumbnail((1536, 1536))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=95)
        except OSError:
            skipped += 1
            continue
        data = buf.getvalue()
        out = ds / f"{i:03d}.jpg"
        out.write_bytes(data)
        caption = f"{trigger}, a photograph"
        if model:
            try:
                caption = _caption(model, data, trigger)
            except Exception as e:  # noqa: BLE001 — без подписи тоже учится, просто хуже
                log.warning("Подпись к %s не вышла: %s", f.name, e)
        out.with_suffix(".txt").write_text(caption, "utf-8")
    if model:
        ollama.unload_all()
    n = len(list(ds.glob("*.jpg")))
    if n < MIN_PHOTOS:
        raise RuntimeError(f"Подходящих фото {n} (слишком маленькие или не открываются) — нужно хотя бы {MIN_PHOTOS}")
    (ds / "manifest.json").write_text(json.dumps({"photos": manifest, "skipped": skipped}), "utf-8")
    return n


# ---------- обучение ----------

# Правки в нашей копии AI Toolkit (накладываются перед каждым обучением, повторно — без вреда).
# Кэш подписей: тулкит кодирует по 16 подписей за раз без no_grad — на RTX 4070 это заняло 12–26 ГБ и упало
# даже с полной выгрузкой модели. По одной подписи и без графа градиентов — сотни мегабайт.
PATCHES = [("toolkit/dataloader_mixins.py", [
    ("TEXT_EMBED_CACHE_BATCH = 16", "TEXT_EMBED_CACHE_BATCH = 1"),
    ("                    embeds = self.sd.encode_prompt([c for _, c in chunk])\n",
     "                    with torch.no_grad():  # SilmAI\n"
     "                        embeds = self.sd.encode_prompt([c for _, c in chunk])\n"),
])]


def patch_toolkit():
    done = []
    for rel, pairs in PATCHES:
        f = toolkit() / rel
        try:
            text = f.read_text("utf-8")
        except OSError:
            continue
        new = text
        for a, b in pairs:
            if b not in new and a in new:
                new = new.replace(a, b)
        if new != text:
            f.write_text(new, "utf-8")
            done.append(rel)
    if done:
        log.info("AI Toolkit: наложены правки памяти (%s)", ", ".join(done))
    return done

def job(name, dataset, steps, trigger, offload=0.0):
    """Задание AI Toolkit: Z-Image Turbo + адаптер v2, настройки для видеокарты 12 ГБ (offload — доля слоёв модели
    в оперативной памяти; текстовый кодировщик там всегда)."""
    return {
        "job": "extension",
        "config": {
            "name": name,
            "process": [{
                "type": "diffusion_trainer",
                "training_folder": str(paths.TRAIN / "output"),
                "sqlite_db_path": str(paths.TRAIN / "no-ui.db"),  # файла нет — без базы веб-интерфейса
                "device": "cuda",
                "trigger_word": trigger,
                "performance_log_every": 10,
                "network": {"type": "lora", "linear": 16, "linear_alpha": 16,
                            "network_kwargs": {"ignore_if_contains": []}},
                "save": {"dtype": "bf16", "save_every": 250, "max_step_saves_to_keep": 2, "save_format": "diffusers",
                         "push_to_hub": False},
                "datasets": [{"folder_path": str(dataset), "caption_ext": "txt", "caption_dropout_rate": 0.05,
                              "cache_latents_to_disk": True, "is_reg": False, "network_weight": 1,
                              "resolution": [512, 768], "flip_x": False, "flip_y": False, "num_repeats": 1}],
                "train": {"batch_size": 1, "steps": steps, "gradient_accumulation": 1, "train_unet": True,
                          "train_text_encoder": False, "gradient_checkpointing": True, "noise_scheduler": "flowmatch",
                          "optimizer": "adamw8bit", "timestep_type": "weighted", "content_or_style": "balanced",
                          "optimizer_params": {"weight_decay": 0.0001}, "unload_text_encoder": False,
                          "cache_text_embeddings": True, "lr": 0.0001, "ema_config": {"use_ema": False},
                          "dtype": "bf16", "disable_sampling": True, "loss_type": "mse"},
                "logging": {"log_every": 1, "use_ui_logger": False},
                "model": {"name_or_path": BASE_REPO, "arch": "zimage:turbo", "quantize": True, "qtype": "qfloat8",
                          "quantize_te": True, "qtype_te": "qfloat8", "low_vram": True,
                          "layer_offloading": True, "layer_offloading_text_encoder_percent": 1.0,
                          "layer_offloading_transformer_percent": offload,
                          "assistant_lora_path": ADAPTER, "model_kwargs": {}},
            }],
        },
        "meta": {"name": name, "version": "1.0"},
    }


STEP = re.compile(r"(\d+)/(\d+) \[(?:[\d:]+)<([\d:]+)")
PCT = re.compile(r"^(.{0,80}?):\s+(\d+)%\|")


def _eta(s):
    parts = [int(x) for x in s.split(":")]
    sec = parts[-1] + parts[-2] * 60 + (parts[-3] * 3600 if len(parts) == 3 else 0)
    m = max(1, round(sec / 60))
    return f"≈ {m // 60} ч {m % 60} мин" if m >= 60 else f"≈ {m} мин"


def train(task, spec, gpu_lock, designer_model):
    """Набор → обучение в AI Toolkit → готовый LoRA в models\\loras."""
    title = (spec.get("title") or "").strip()[:60] or "Мой стиль"
    name = spec.get("name") or slug(title)
    steps = LENGTHS.get(spec.get("length"), LENGTHS["normal"])
    trigger = f"silm_{name}"
    task.unit = "steps"
    task.stop_message = "Остановлено — при следующем запуске обучение продолжится с последней сохранённой точки"
    if not status()["installed"]:
        raise RuntimeError("Обучение не установлено — установите его на странице «Модели»")
    task.progress(0, steps, "Готовлю фото")
    n = prepare(task, name, spec.get("folder") or "", trigger, designer_model)
    jobs = paths.TRAIN / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    jp = jobs / f"{name}.json"
    jp.write_text(json.dumps(job(name, paths.TRAIN / "datasets" / name, steps, trigger), ensure_ascii=False, indent=2), "utf-8")

    task.progress(0, steps, "Жду, пока освободится видеокарта")
    while not gpu_lock.acquire(timeout=1):
        task.progress(0, steps)
    try:
        ollama.unload_all()
        state = {"text": "Загружаю модель" if base_downloaded() else "Скачиваю базовую модель для обучения (≈ 21 ГБ, один раз)"}
        task.progress(0, steps, state["text"])

        def on_line(s):
            m = STEP.search(s)
            if m and ("loss" in s or "lr:" in s or int(m.group(2)) == steps):
                done, total = int(m.group(1)), int(m.group(2))
                task.progress(done, total, f"Шаг {done} из {total} · осталось {_eta(m.group(3))}")
                return
            low = s.lower()
            pm = PCT.search(s)
            if pm and (".safetensors" in low or "fetching" in low or "download" in low):
                state["text"] = f"Скачиваю базовую модель (один раз): {pm.group(2)} %"
            elif "quantiz" in low:
                state["text"] = "Сжимаю модель под видеокарту 12 ГБ"
            elif "caching" in low and ("latent" in low or "text" in low or "embed" in low):
                state["text"] = "Готовлю фото к обучению"
            elif "loading" in low and ("transformer" in low or "model" in low or "vae" in low or "text" in low):
                state["text"] = "Загружаю модель"
            task.progress(task.done, steps, state["text"])
        out_dir = paths.TRAIN / "output" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        ds = paths.TRAIN / "datasets" / name
        patch_toolkit()
        (paths.TRAIN / "offload.json").unlink(missing_ok=True)  # уровни 0.9.1 мерили не то: падал кэш подписей
        first = min(int((_read_json(paths.TRAIN / "vram.json") or {}).get("level", 0)), len(OFFLOAD) - 1)
        for attempt in range(first, len(OFFLOAD)):  # уровень, который уже понадобился на этой видеокарте, — сразу
            part = OFFLOAD[attempt]
            jp.write_text(json.dumps(job(name, ds, steps, trigger, part), ensure_ascii=False, indent=2), "utf-8")
            code, tail = _run(task, [venv_python(), "run.py", jp], toolkit(), on_line, out_dir / "silm-train.log")
            if code == 0 or not OOM.search("\n".join(tail)) or attempt == len(OFFLOAD) - 1:
                break
            (paths.TRAIN / "vram.json").write_text(json.dumps({"level": attempt + 1}), "utf-8")
            log.warning("Обучение %s: не хватило видеопамяти — пробую, вынеся %d %% модели в оперативную память",
                        name, round(OFFLOAD[attempt + 1] * 100))
            state["text"] = "Не хватило видеопамяти — пробую экономнее: часть модели в оперативной памяти"
            task.progress(task.done, steps, state["text"])
    finally:
        gpu_lock.release()
    final = paths.TRAIN / "output" / name / f"{name}.safetensors"
    if code != 0 or not final.exists():
        reason = _why(tail, "Обучение не завершилось")
        if no_space("\n".join(tail)):
            raise NoSpace(reason)
        raise RuntimeError(reason)
    paths.LORAS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(final, paths.LORAS / f"{name}.safetensors")
    (paths.LORAS / f"{name}.json").write_text(json.dumps({
        "name": name, "title": title, "trigger": trigger, "base": "zimage", "photos": n, "steps": steps,
        "created": time.time()}, ensure_ascii=False, indent=2), "utf-8")
    task.progress(steps, steps, "Стиль готов — выберите его в меню картинок")
    log.info("Стиль %s обучен: %s фото, %s шагов", name, n, steps)
