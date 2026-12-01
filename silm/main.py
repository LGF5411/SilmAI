"""Запуск Silm: сервер + окно программы (WebView2). Без окна — в браузере."""
import logging
import sys
import threading
import time
import webbrowser

from . import APP_NAME, __version__, images, logs, ollama, paths, server, storage

log = logging.getLogger("silm")
BROWSER_IDLE = 180  # в режиме браузера: закрыться, если вкладку закрыли


def open_window(url):
    import webview
    webview.settings["ALLOW_DOWNLOADS"] = True
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    window = webview.create_window(APP_NAME, url, width=1400, height=900, min_size=(1000, 660),
                                   background_color="#F6F4EF", text_select=True)
    server.WINDOW = window
    webview.start(gui="edgechromium" if paths.WINDOWS else None, private_mode=False,
                  storage_path=str(paths.HOME / "webview"))


def cleanup():
    server.IMAGE_CANCEL.set()
    images.kill_current()

    def stop():
        try:
            ollama.shutdown()
        except Exception:  # noqa: BLE001
            log.exception("Ollama не остановилась")

    t = threading.Thread(target=stop, daemon=True, name="ollama-stop")
    t.start()
    t.join(6)
    log.info("SilmAI закрыта")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    logs.setup()
    quiet_errors()
    paths.ensure()
    paths.clean_tmp()
    log.info("%s %s запускается, данные: %s", APP_NAME, __version__, paths.HOME)
    if "--selftest" in argv or "--selftest-window" in argv:
        from . import selftest
        return selftest.run(argv)

    storage.apply_env()
    srv = server.start()
    url = f"{srv.url}/?t={server.TOKEN}"
    threading.Thread(target=ollama.ensure_running, daemon=True, name="ollama-start").start()
    threading.Thread(target=_refresh_devices, daemon=True, name="devices").start()

    if "--browser" not in argv:
        try:
            open_window(url)
            cleanup()
            return 0
        except Exception:  # noqa: BLE001
            log.exception("Окно программы не открылось — открываю в браузере")
            server.WINDOW = None

    print(f"{APP_NAME}: {url}")
    if "--no-open" not in argv:
        webbrowser.open(url)
    server.LAST_PING[0] = time.time()
    try:
        while time.time() - server.LAST_PING[0] < BROWSER_IDLE or "--no-open" in argv:
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    cleanup()
    return 0


def quiet_errors():
    """Windows: без системных окон «не найден файл .dll» и «программа не отвечает» — ни у SilmAI, ни у дочерних
    процессов (режим наследуется). Иначе sd-cli на ПК без драйвера NVIDIA висел бы, ожидая нажатия «ОК»
    в окне, которого никто не видит; теперь он сразу завершается с кодом 0xC0000135."""
    if paths.WINDOWS:
        import ctypes
        sem_failcriticalerrors, sem_nogpfaulterrorbox, sem_noopenfileerrorbox = 0x0001, 0x0002, 0x8000
        ctypes.windll.kernel32.SetErrorMode(sem_failcriticalerrors | sem_nogpfaulterrorbox | sem_noopenfileerrorbox)


def _refresh_devices():
    """Если движок установлен, а видеокарту ещё не видели — спросить снова и запомнить."""
    try:
        images.refresh_devices()
    except Exception:  # noqa: BLE001
        log.warning("Список устройств не получен", exc_info=True)
