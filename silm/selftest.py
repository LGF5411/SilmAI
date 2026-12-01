"""Самопроверка собранного SilmAI.exe (её запускает сборка на GitHub на настоящем Windows).

SilmAI.exe --selftest [--with-engine]  — сервер, защита API, снимок через Edge, (движок)
SilmAI.exe --selftest-window          — окно WebView2 открывается и показывает интерфейс
Итог: selftest.json и selftest.log в папке данных; код выхода 0 — всё хорошо.
"""
import json
import logging
import sys
import threading
import time

import requests

from . import __version__, images, paths, server, tasks

log = logging.getLogger("silm.selftest")


def run(argv):
    results = []

    def check(name, fn):
        t0 = time.time()
        try:
            info = fn()
            results.append({"name": name, "ok": True, "info": info, "sec": round(time.time() - t0, 1)})
        except Exception as e:  # noqa: BLE001
            log.exception("Проверка %s упала", name)
            results.append({"name": name, "ok": False, "error": f"{type(e).__name__}: {e}", "sec": round(time.time() - t0, 1)})

    if "--selftest-window" in argv:
        check("window", _window)
    else:
        check("webview-import", _webview_import)
        srv = server.start()
        h = {"X-Silm-Token": server.TOKEN}
        check("api-state", lambda: _state(srv, h))
        check("api-token", lambda: _token(srv))
        check("drives", lambda: _drives(srv, h))
        check("render", lambda: _render(srv, h))
        check("cutout-runtime", _cutout_runtime)
        check("trainer", _trainer)
        if "--with-engine" in argv:
            check("engine", _engine)
        srv.stop()

    ok = all(r["ok"] for r in results)
    report = {"version": __version__, "ok": ok, "results": results}
    (paths.HOME / "selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    text = "\n".join(f"{'OK ' if r['ok'] else 'FAIL'} {r['name']} ({r['sec']} s): {r.get('info') if r['ok'] else r['error']}"
                     for r in results)
    (paths.HOME / "selftest.log").write_text(text + f"\nИТОГ: {'OK' if ok else 'FAIL'}\n", "utf-8")
    log.info("Самопроверка:\n%s", text)
    return 0 if ok else 1


def _webview_import():
    import webview  # noqa: F401
    if not paths.WINDOWS:
        return "pywebview загружен (не Windows — WebView2 не проверяется)"
    from webview.platforms import edgechromium, winforms  # noqa: F401 — pythonnet и DLL WebView2
    return "pywebview + WinForms + EdgeChromium загружены"


def _state(srv, h):
    st = requests.get(f"{srv.url}/api/state", headers=h, timeout=60).json()
    page = requests.get(f"{srv.url}/", timeout=10)
    if page.status_code != 200 or "Silm" not in page.text:
        raise RuntimeError("страница не отдаётся")
    for font in ("onest-cyrillic-wght-normal.woff2", "onest-latin-wght-normal.woff2", "google-sans-flex-latin-wght-normal.woff2"):
        r = requests.get(f"{srv.url}/static/fonts/{font}", timeout=10)
        if r.status_code != 200 or len(r.content) < 10_000:
            raise RuntimeError(f"нет шрифта {font} в программе")
    return {"version": st["version"], "ollama": st["ollama"]["running"], "browser": st["browser"]}


def _drives(srv, h):
    """Диски для выбора папки моделей: есть системный, место считается, папка моделей на одном из них."""
    sto = requests.get(f"{srv.url}/api/storage?fresh=1", headers=h, timeout=60).json()
    ds = sto["drives"]
    if not ds or not any(d["system"] for d in ds) or not all(d["total"] > 0 for d in ds):
        raise RuntimeError(f"диски не найдены: {ds}")
    if sto["drive"].lower() not in [d["root"].lower() for d in ds]:
        raise RuntimeError(f"папка моделей {sto['root']} не на найденном диске ({sto['drive']})")
    return [f"{d['root']} {d['free'] // 10**9}/{d['total'] // 10**9} ГБ{' системный' if d['system'] else ''}" for d in ds]


def _trainer():
    """Обучение стиля: задание AI Toolkit собирается, сценарий установки компилируется, пути в папке моделей."""
    from . import trainer
    job = trainer.job("selftest", paths.TRAIN / "datasets" / "selftest", 100, "silm_selftest")
    json.dumps(job)
    compile(trainer.SETUP, "silm_setup.py", "exec")
    if not str(trainer.venv_python()).startswith(str(paths.TRAIN)):
        raise RuntimeError("окружение обучения не в папке моделей")
    return {"arch": job["config"]["process"][0]["model"]["arch"], "status": {k: v for k, v in trainer.status().items() if k in ("installed", "need")}}


def _token(srv):
    code = requests.get(f"{srv.url}/api/state", timeout=10).status_code
    if code != 403:
        raise RuntimeError(f"API без токена ответил {code}")
    return "403 без токена"


def _render(srv, h):
    html = ("<!doctype html><html><head><meta name=viewport content='width=device-width'></head>"
            "<body style='margin:0'><div style='height:100vh;background:#3d6b5f'></div>"
            "<p style='font:20px sans-serif;padding:40px'>Silm — проверка снимка</p></body></html>")
    r = requests.post(f"{srv.url}/api/render", headers=h, json={"html": html, "width": 1440}, timeout=120).json()
    if "error" in r:
        raise RuntimeError(r["error"])
    head = (paths.FILES / r["name"]).read_bytes()[:24]
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError("снимок — не PNG")
    size = (int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big"))
    # 100vh = 900 px + абзац: если бы окно растянулось на всю страницу, высота была бы другой
    if size[0] != 1440 or not 950 <= size[1] <= 1300:
        raise RuntimeError(f"неверный размер снимка {size}")
    return {"size": size, "browser": r.get("browser"), "fallback": r.get("fallback", False)}


def _cutout_runtime():
    """ONNX Runtime, numpy и Pillow собраны в exe и работают (сама модель удаления фона скачивается позже)."""
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    from . import cutout
    providers = ort.get_available_providers()
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError(f"нет CPUExecutionProvider: {providers}")
    # крошечная модель (Sigmoid) — проверяет, что библиотеки ONNX Runtime загружаются внутри exe
    import base64
    tiny = base64.b64decode("CAg6SgoPCgF4EgF5IgdTaWdtb2lkEg1zaWxtLXNlbGZ0ZXN0WhMKAXgSDgoMCAESCAoCCAEKAggDYhMKAXkSDgoMCAESCAoCCAEKAggDQgQKABAN")
    out = ort.InferenceSession(tiny, providers=["CPUExecutionProvider"]).run(None, {"x": np.zeros((1, 3), np.float32)})[0]
    if abs(float(out.mean()) - 0.5) > 1e-4:
        raise RuntimeError(f"ONNX Runtime посчитал неверно: {out}")
    a = np.random.rand(64, 48, 3).astype(np.float32)
    fg = cutout.refine_foreground(a, (a[:, :, :1] > 0.5).astype(np.float32))
    Image.fromarray((fg * 255).astype(np.uint8)).save(paths.TMP / "selftest-cutout.png")
    return {"onnxruntime": ort.__version__, "numpy": np.__version__}


def _engine():
    task = tasks.Task("engine", "engine", "selftest")
    images.install_engine(task)
    st = images.engine_status()
    if not st["installed"] or (st["driver"] and not st["devices"]):
        raise RuntimeError(f"движок не готов: {st}")
    if not st["driver"]:  # сборочная машина GitHub без NVIDIA: движок скачан и распакован, запуск сразу сообщил «нет драйвера»
        return {"driver": False, "note": "нет драйвера NVIDIA — на сборочной машине это нормально"}
    return {"devices": st["devices"], "gpu": st["gpu"]}


def _window():
    import webview
    srv = server.start()
    url = f"{srv.url}/?t={server.TOKEN}"
    seen = {}

    def probe(window):
        for _ in range(60):
            time.sleep(1)
            try:
                seen["ui"] = window.evaluate_js("document.querySelector('#send') ? document.title : 'no-ui'")
                if seen["ui"] and seen["ui"] != "no-ui":
                    break
            except Exception as e:  # noqa: BLE001
                seen["err"] = str(e)
        window.destroy()

    timer = threading.Timer(90, lambda: [w.destroy() for w in webview.windows])
    timer.start()
    window = webview.create_window("SilmAI selftest", url, width=1200, height=800)
    server.WINDOW = window
    webview.start(probe, window, gui="edgechromium" if paths.WINDOWS else None)
    timer.cancel()
    srv.stop()
    if not seen.get("ui") or seen["ui"] == "no-ui":
        raise RuntimeError(f"интерфейс не появился: {seen}")
    return {"title": seen["ui"]}


if __name__ == "__main__":
    sys.exit(run(sys.argv[1:]))
