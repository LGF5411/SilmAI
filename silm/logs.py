"""Журнал программы: %LOCALAPPDATA%\\SilmAI\\silm.log.

У окна SilmAI.exe нет консоли (sys.stdout = None), поэтому любой print или
сообщение сервера уронили бы программу — направляем их в журнал.
"""
import logging
import sys
import threading

from . import paths

log = logging.getLogger("silm")


def setup():
    paths.HOME.mkdir(parents=True, exist_ok=True)
    try:
        if paths.LOG.exists() and paths.LOG.stat().st_size > 2_000_000:
            paths.LOG.replace(paths.LOG.with_name("silm.old.log"))
    except OSError:
        pass
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) for h in root.handlers):
        fh = logging.FileHandler(paths.LOG, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    if sys.stdout is None or sys.stderr is None:
        stream = open(paths.LOG, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    elif not any(type(h) is logging.StreamHandler for h in root.handlers):
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        root.addHandler(sh)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    def hook(t, v, tb):
        log.error("Необработанная ошибка", exc_info=(t, v, tb))

    def thread_hook(a):
        name = a.thread.name if a.thread else "?"
        log.error("Ошибка в потоке %s", name, exc_info=(a.exc_type, a.exc_value, a.exc_traceback))

    sys.excepthook = hook
    threading.excepthook = thread_hook
