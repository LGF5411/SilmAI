"""Где лежат модели: выбор диска, проверка места и перенос моделей SilmAI (движок, картинки, видео, удаление фона,
увеличение) и Ollama на другой диск.

Порядок безопасный: сначала копия и сверка размеров, потом переключение путей, и только потом удаление
старых файлов. Если копирование сорвалось — новая папка чистится, старые модели остаются на месте.
Модели Ollama: та же папка + переменная пользователя OLLAMA_MODELS (так её читает и сама Ollama из трея).
"""
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import ollama, paths
from .tasks import Cancelled, NoSpace, drive_label, gb, no_space

log = logging.getLogger(__name__)
CHUNK = 16 << 20
MARGIN = 1 << 30  # сколько оставить свободным после скачивания, чтобы не забить диск до нуля
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_cache = {"t": 0.0, "data": None}


# ---------- переменная OLLAMA_MODELS ----------

def _user_env(name):
    if not paths.WINDOWS:
        return None
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _set_user_env(name, value):
    """Постоянная переменная пользователя (как «Изменить переменные среды для своей учётной записи»)."""
    if not paths.WINDOWS:
        return
    import ctypes
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as k:
        winreg.SetValueEx(k, name, 0, winreg.REG_SZ, value)
    hwnd_broadcast, wm_settingchange, smto_abortifhung = 0xFFFF, 0x001A, 0x0002
    ctypes.windll.user32.SendMessageTimeoutW(hwnd_broadcast, wm_settingchange, 0, "Environment",
                                             smto_abortifhung, 2000, ctypes.byref(ctypes.c_size_t()))


def ollama_models_dir():
    """Где сейчас модели Ollama: OLLAMA_MODELS (у процесса или пользователя) или ~/.ollama/models."""
    v = os.environ.get("OLLAMA_MODELS") or _user_env("OLLAMA_MODELS")
    return Path(os.path.expandvars(v)) if v else Path.home() / ".ollama" / "models"


def apply_env():
    """При запуске: своя папка моделей задана, а переменной у процесса нет — Ollama, которую запустит SilmAI,
    должна смотреть туда же."""
    if paths.MODELS_DIR and not os.environ.get("OLLAMA_MODELS") and (paths.MODELS_DIR / "ollama").is_dir():
        os.environ["OLLAMA_MODELS"] = str(paths.MODELS_DIR / "ollama")


# ---------- размеры ----------

def dir_size(p):
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def _free(p):
    q = Path(p)
    while not q.exists() and q.parent != q:
        q = q.parent
    try:
        return shutil.disk_usage(q).free
    except OSError:
        return None


def drives():
    """Несъёмные диски с местом: [{root, label, free, total, system}]. Вне Windows — один корень."""
    out = []
    if paths.WINDOWS:
        import ctypes
        k32 = ctypes.windll.kernel32
        sysd = (os.environ.get("SystemDrive") or "C:").rstrip("\\").upper()
        mask = k32.GetLogicalDrives()
        for i in range(26):
            if not mask >> i & 1:
                continue
            root = f"{chr(65 + i)}:\\"
            if k32.GetDriveTypeW(ctypes.c_wchar_p(root)) != 3:  # только DRIVE_FIXED: без флешек, сети и CD
                continue
            try:
                u = shutil.disk_usage(root)
            except OSError:
                continue
            name = ctypes.create_unicode_buffer(261)
            k32.GetVolumeInformationW(ctypes.c_wchar_p(root), name, 261, None, None, None, None, 0)
            out.append({"root": root, "label": name.value, "free": u.free, "total": u.total,
                        "system": root[:2].upper() == sysd})
        return out
    try:
        u = shutil.disk_usage(Path.home())
        out.append({"root": "/", "label": "", "free": u.free, "total": u.total, "system": True})
    except OSError:
        pass
    return out


def drive_of(p, items=None):
    """Корень диска, на котором лежит путь (самый длинный подходящий)."""
    q = Path(p)
    best = None
    for d in items if items is not None else drives():
        r = Path(d["root"])
        if (q == r or q.is_relative_to(r)) and (best is None or len(str(r)) > len(str(best))):
            best = r
    return str(best) if best else (q.anchor or str(q))


def short_of_space(need, where=None):
    """None — место есть; иначе ответ для интерфейса (код space)."""
    where = Path(where or paths.MODELS_DIR or paths.HOME)
    free = _free(where)
    if not need or free is None or free >= need + MARGIN:
        return None
    drive = drive_of(where)
    return {"error": f"На диске {drive_label(drive)} не хватает места: нужно {gb(need + MARGIN)}, свободно {gb(free)}.",
            "code": "space", "need": need + MARGIN, "free": free, "drive": drive}


def ensure_space(need, where=None):
    short = short_of_space(need, where)
    if short:
        raise NoSpace(short["error"])


def keep():
    """«Оставить здесь»: выбор диска сделан, больше не спрашиваем."""
    if not paths.STORAGE.exists():
        paths.STORAGE.write_text(json.dumps({"models_dir": str(paths.MODELS_DIR) if paths.MODELS_DIR else None},
                                            ensure_ascii=False, indent=2), "utf-8")
    _cache["data"] = None


def _silm_parts():
    return [("engine", paths.ENGINE, Path("engine") / "sd"), ("image", paths.IMAGE_MODELS, Path("image")),
            ("cutout", paths.CUTOUT, Path("cutout")), ("upscale", paths.UPSCALE, Path("upscale")),
            ("loras", paths.LORAS, Path("loras")), ("train", paths.TRAIN, Path("train"))]


def status(fresh=False):
    if not fresh and _cache["data"] and time.time() - _cache["t"] < 5:
        return _cache["data"]
    root = paths.MODELS_DIR or paths.HOME
    ol = ollama_models_dir()
    ds = drives()
    data = {
        "root": str(root), "custom": paths.MODELS_DIR is not None, "available": root.exists(),
        "asked": paths.STORAGE.exists(), "drives": ds,
        "silm": sum(dir_size(p) for _, p, _ in _silm_parts()), "free": _free(root), "drive": drive_of(root, ds),
        "ollama_dir": str(ol), "ollama": dir_size(ol),
        "ollama_free": _free(ol), "ollama_drive": drive_of(ol, ds),
    }
    _cache.update(t=time.time(), data=data)
    return data


def target_for(picked):
    """Выбрали «D:\\» или «D:\\Games» — кладём в подпапку SilmAI, чтобы не мусорить в корне диска."""
    p = Path(picked).expanduser()
    return p if p.name.lower() == "silmai" else p / "SilmAI"


# ---------- перенос ----------

def _inside(a, b):
    try:
        Path(a).resolve().relative_to(Path(b).resolve())
        return True
    except ValueError:
        return False


def _same_device(a, b):
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return False


def stop_ollama():
    """Освободить файлы моделей Ollama: выгрузить модели и остановить сервер (и Ollama из трея)."""
    ollama.shutdown()
    deadline = time.time() + 5
    while ollama.version() and time.time() < deadline:
        time.sleep(0.4)
    if ollama.version() and paths.WINDOWS:
        for image in ("ollama app.exe", "ollama.exe"):
            subprocess.run(["taskkill", "/F", "/IM", image], capture_output=True, creationflags=NO_WINDOW)
        deadline = time.time() + 10
        while ollama.version() and time.time() < deadline:
            time.sleep(0.4)
    if ollama.version():
        raise RuntimeError("Не получилось остановить Ollama — закройте её в трее и повторите")


def _copy(src, dst, task, done, total, label):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        while True:
            buf = fi.read(CHUNK)
            if not buf:
                break
            fo.write(buf)
            done += len(buf)
            task.progress(done, total, label)
    shutil.copystat(src, dst)
    if os.path.getsize(src) != os.path.getsize(dst):
        raise RuntimeError(f"Файл скопировался не полностью: {src.name}")
    return done


def move(task, picked, include_ollama=True):
    target = target_for(picked)
    if not target.is_absolute():
        raise RuntimeError("Нужен полный путь к папке, например D:\\SilmAI")
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".silm-write-test"
        probe.write_text("ok", "utf-8")
        probe.unlink()
    except OSError as e:
        raise RuntimeError(f"В папку {target} нельзя записать: {e}") from e

    plan = []  # (часть, откуда, куда)
    for name, src, rel in _silm_parts():
        plan.append((name, Path(src), target / rel))
    ol_src = ollama_models_dir()
    if include_ollama:
        plan.append(("ollama", ol_src, target / "ollama"))
    for name, src, dst in plan:
        if src.exists() and src.resolve() != dst.resolve() and (_inside(dst, src) or _inside(src, dst)):
            raise RuntimeError(f"Новая папка внутри старой ({src}) — выберите другую")
    work = [(n, s, d) for n, s, d in plan if s.exists() and s.resolve() != d.resolve() and any(s.iterdir())]
    total = sum(dir_size(s) for _, s, _ in work)
    free = _free(target) or 0
    if work and not all(_same_device(s, target) for _, s, _ in work) and total + (1 << 30) > free:
        raise NoSpace(f"На диске {drive_label(drive_of(target))} не хватит места для переноса: нужно {gb(total + (1 << 30))}, "
                      f"свободно {gb(free)}")
    log.info("Перенос моделей в %s: %d ГБ, Ollama %s", target, total // 10**9, include_ollama)

    from . import cutout
    cutout.unload()  # отпустить файл модели удаления фона
    ollama_stopped = False
    if any(n == "ollama" for n, _, _ in work) or (include_ollama and ollama.version()):
        task.progress(0, total, "Останавливаю Ollama")
        stop_ollama()
        ollama_stopped = True

    created = []
    try:
        done = 0
        for name, src, dst in work:
            label = {"engine": "движок", "image": "модели картинок", "cutout": "удаление фона", "upscale": "увеличение", "ollama": "модели Ollama"}[name]
            for f in sorted(src.rglob("*")):
                if not f.is_file():  # недокачанные .part тоже: скачивание продолжится на новом месте
                    continue
                out = dst / f.relative_to(src)
                if out.exists() and out.stat().st_size == f.stat().st_size:
                    done += f.stat().st_size
                    continue
                created.append(out)
                done = _copy(f, out, task, done, total, f"Переношу {label}: {f.name}")
    except BaseException as e:
        for f in created:
            try:
                f.unlink()
            except OSError:
                pass
        if ollama_stopped:
            ollama.ensure_running()
        if isinstance(e, OSError) and no_space(e):
            raise NoSpace(f"На диске {drive_label(drive_of(target))} не хватило места для переноса. "
                          "Модели остались на старом месте.") from e
        raise

    # переключение: с этого места SilmAI и Ollama смотрят в новую папку
    paths.STORAGE.write_text(json.dumps({"models_dir": str(target)}, ensure_ascii=False, indent=2), "utf-8")
    paths.apply_models_dir(target)
    if include_ollama:
        os.environ["OLLAMA_MODELS"] = str(target / "ollama")
        (target / "ollama").mkdir(parents=True, exist_ok=True)
        _set_user_env("OLLAMA_MODELS", str(target / "ollama"))
    task.progress(total, total, "Удаляю старые копии")
    for name, src, dst in work:
        shutil.rmtree(src, ignore_errors=True)
    paths.ensure()
    if ollama_stopped:
        ollama.ensure_running()
    _cache["data"] = None
    log.info("Модели перенесены в %s", target)


def busy_reason(gpu_busy):
    """Скачивания перенос не держит (они останавливаются и продолжаются на новом месте), работа модели — держит."""
    if gpu_busy:
        return "Сейчас работает модель — дождитесь ответа или картинки"
    return None


__all__ = ["status", "move", "target_for", "apply_env", "ollama_models_dir", "busy_reason", "drives", "drive_of",
           "short_of_space", "ensure_space", "keep", "Cancelled"]
