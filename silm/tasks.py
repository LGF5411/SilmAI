"""Фоновые задачи (скачивание моделей и движка) и докачиваемая загрузка файлов."""
import errno
import logging
import threading
import time
import uuid

import requests

from . import __version__

log = logging.getLogger("silm.tasks")
UA = {"User-Agent": f"SilmAI/{__version__}"}


class Cancelled(Exception):
    pass


class NoSpace(RuntimeError):
    """Не хватает места на диске: интерфейс предложит другой диск."""
    code = "space"


SPACE_WORDS = ("no space left", "not enough space", "disk full", "недостаточно места", "нет места")


def no_space(e):
    """Ошибка «диск заполнен»: ENOSPC (Linux) или ERROR_DISK_FULL / ERROR_HANDLE_DISK_FULL (Windows)."""
    if isinstance(e, OSError) and (e.errno == errno.ENOSPC or getattr(e, "winerror", None) in (39, 112)):
        return True
    return any(w in str(e).lower() for w in SPACE_WORDS)


def drive_label(p):
    """«C:\\» → «C:»; «/» остаётся «/»."""
    s = str(p)
    return s.rstrip("\\/") or s


def gb(n):
    return f"{n / 1e9:.1f}".replace(".", ",") + " ГБ"


class Task:
    def __init__(self, kind, key, title, spec=None):
        self.id = uuid.uuid4().hex[:8]
        self.kind, self.key, self.title = kind, key, title
        self.spec = spec  # с чем запускали: после переноса моделей скачивание запускается заново
        self.code = ""
        self.unit = "bytes"  # bytes — скачивание; steps — шаги обучения
        self.stop_message = "Остановлено — при следующем запуске скачивание продолжится"
        self.state = "running"
        self.done = self.total = 0
        self.speed = 0.0
        self.message = self.error = ""
        self.finished = None
        self.cancel_event = threading.Event()
        self._mark = (time.time(), 0)

    def progress(self, done, total=None, message=None):
        if self.cancel_event.is_set():
            raise Cancelled()
        now = time.time()
        t0, d0 = self._mark
        if now - t0 >= 0.7:
            inst = max(0.0, (done - d0) / (now - t0))
            self.speed = inst if not self.speed else self.speed * 0.6 + inst * 0.4
            self._mark = (now, done)
        self.done = done
        if total is not None:
            self.total = total
        if message is not None:
            self.message = message

    def public(self):
        return {k: getattr(self, k) for k in ("id", "kind", "key", "title", "state", "done", "total", "speed", "message", "error", "code", "spec", "unit")}


_tasks = {}
_lock = threading.Lock()


def start(kind, key, title, fn, spec=None):
    """Запустить задачу; если такая же уже идёт — вернуть её."""
    with _lock:
        for t in _tasks.values():
            if t.key == key and t.state == "running":
                return t
        # старая остановленная или упавшая задача с тем же ключом больше не нужна: показываем новую
        for tid in [t.id for t in _tasks.values() if t.key == key]:
            _tasks.pop(tid, None)
        task = Task(kind, key, title, spec)
        _tasks[task.id] = task

    def run():
        try:
            fn(task)
            task.state = "done"
            task.message = "Готово"
        except Cancelled:
            task.state = "cancelled"
            task.message = task.stop_message
        except Exception as e:  # noqa: BLE001
            log.exception("Задача %s упала", key)
            task.state = "error"
            task.error = str(e) or type(e).__name__
            task.code = getattr(e, "code", "") or ""
        finally:
            task.finished = time.time()

    threading.Thread(target=run, name=f"task-{kind}", daemon=True).start()
    return task


def listing():
    now = time.time()
    with _lock:
        for tid in [t.id for t in _tasks.values() if t.finished and now - t.finished > 120]:
            _tasks.pop(tid, None)
        return [t.public() for t in _tasks.values()]


def pause(kinds):
    """Остановить идущие скачивания (перед переносом моделей) → [(id, spec)] для повторного запуска."""
    out = []
    with _lock:
        for t in _tasks.values():
            if t.state == "running" and t.kind in kinds:
                t.cancel_event.set()
                out.append((t.id, t.spec))
    return out


def wait_stopped(ids, timeout=90):
    deadline = time.time() + timeout
    while time.time() < deadline:
        with _lock:
            if not any(t.state == "running" for t in _tasks.values() if t.id in ids):
                return True
        time.sleep(0.2)
    return False


def cancel(task_id):
    t = _tasks.get(task_id)
    if t:
        t.cancel_event.set()
    return bool(t)


def running(key):
    return any(t.key == key and t.state == "running" for t in _tasks.values())


def remote_size(url):
    try:
        r = requests.head(url, allow_redirects=True, timeout=20, headers=UA)
        return int(r.headers.get("Content-Length") or 0) if r.ok else 0
    except (requests.RequestException, ValueError):
        return 0


def download(url, dest, task, base=0, grand_total=0):
    """Скачать url в dest через dest.part с докачкой. Прогресс — накопительно от base."""
    part = dest.with_name(dest.name + ".part")
    pos = part.stat().st_size if part.exists() else 0
    headers = dict(UA)
    if pos:
        headers["Range"] = f"bytes={pos}-"
    with requests.get(url, stream=True, headers=headers, timeout=(20, 120), allow_redirects=True) as r:
        if r.status_code == 416 and pos:
            part.replace(dest)
            return
        if r.status_code >= 400:
            raise RuntimeError(f"Сервер ответил {r.status_code} на {url.split('/')[2]}")
        if pos and r.status_code != 206:
            pos = 0
        size = pos + int(r.headers.get("Content-Length") or 0)
        total = grand_total or (base + size)
        try:
            with open(part, "ab" if pos else "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        pos += len(chunk)
                        task.progress(base + pos, total)
        except OSError as e:
            if not no_space(e):
                raise
            part.unlink(missing_ok=True)  # не оставляем диск забитым до нуля
            raise NoSpace(f"На диске {drive_label(dest.anchor or dest.parent)} закончилось место.") from e
    if size and pos < size:
        raise RuntimeError("Связь оборвалась. Нажмите кнопку ещё раз — файл докачается с того же места.")
    part.replace(dest)
