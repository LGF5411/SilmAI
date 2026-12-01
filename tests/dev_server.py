"""Запуск Silm против имитаций: python tests/dev_server.py <порт silm> <порт ollama> <порт зеркала>.

Подменяет адреса Ollama, движка и моделей на локальные — код программы не меняется.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SILM_HOME", "/tmp/silm-dev")

from silm import cutout, images, ollama, server  # noqa: E402

port, oport, mport = (int(x) for x in sys.argv[1:4])
ollama.BASE = f"http://127.0.0.1:{oport}"
mirror = f"http://127.0.0.1:{mport}"
images.ENGINE_BASE = f"{mirror}/redirect/"
images.ENGINE_FILES = ["sd-engine.zip", "cudart.zip"]
images.CATALOG["sdxl"]["files"] = [("sd_xl_base_1.0.safetensors", f"{mirror}/redirect/sdxl.bin"),
                                   ("sdxl_vae-fp16-fix.safetensors", f"{mirror}/f/vae.bin")]
images.CATALOG["zimage"]["files"] = [("z_image_turbo-Q8_0.gguf", f"{mirror}/f/zimage.bin"),
                                     ("Qwen3-4B-Instruct-2507-Q6_K.gguf", f"{mirror}/f/qwen.bin"),
                                     ("ae.safetensors", f"{mirror}/f/vae.bin")]
images.CATALOG["klein"]["files"] = [("flux-2-klein-4b-Q8_0.gguf", f"{mirror}/f/qwen.bin"),
                                    ("Qwen3-4B-Q6_K.gguf", f"{mirror}/f/vae.bin"),
                                    ("flux2-vae.safetensors", f"{mirror}/f/vae.bin")]
images.CATALOG["video"]["files"] = [("Wan2.2-TI2V-5B-Q8_0.gguf", f"{mirror}/f/qwen.bin"),
                                    ("umt5-xxl-encoder-Q8_0.gguf", f"{mirror}/f/vae.bin"),
                                    ("wan2.2_vae.safetensors", f"{mirror}/f/vae.bin")]
os.environ["FAKE_WEBM"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiny.webm")
images.UPSCALER["url"] = f"{mirror}/f/esrgan.bin"
cutout.MODEL["url"] = f"{mirror}/redirect/isnet-general-use.onnx"
server.TOKEN = "test-token"
# обучение: окружение не ставим (uv, torch), run.py — tests/fake_trainer.py, python — этот же интерпретатор
if os.environ.get("FAKE_TRAINER"):
    import json as _json
    import shutil as _shutil
    import sys as _sys
    import time as _time
    from silm import paths as _paths, trainer as _trainer

    def fake_install(task):
        tk = _trainer.toolkit()
        tk.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            task.progress(0, 0, f"Ставлю библиотеки обучения · шаг {i + 1}")
            _time.sleep(0.3)
        _shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_trainer.py"), tk / "run.py")
        py = _trainer.venv_python()
        py.parent.mkdir(parents=True, exist_ok=True)
        if not py.exists():
            os.symlink(_sys.executable, py)
        _trainer.marker().write_text(_json.dumps({"root": str(_paths.TRAIN), "torch": "2.13.0+cu130", "gpu": "RTX 4070 (fake)"}), "utf-8")
    _trainer.install = fake_install
# диски для проверки выбора диска: FAKE_DRIVES="/tmp=5e9:sys;/tmp/silm-dd=400e9" (корень=свободно[:sys])
if os.environ.get("FAKE_DRIVES"):
    from silm import storage
    fake = []
    for item in os.environ["FAKE_DRIVES"].split(";"):
        root, _, rest = item.partition("=")
        free, _, flag = rest.partition(":")
        os.makedirs(root, exist_ok=True)
        fake.append({"root": root, "label": "", "free": int(float(free)), "total": int(float(free)) * 2, "system": flag == "sys"})
    storage.drives = lambda: [dict(d) for d in fake]

    def fake_free(p):
        root = storage.drive_of(p, fake)
        return next((d["free"] for d in fake if d["root"] == root), None)
    storage._free = fake_free
from silm import logs, paths  # noqa: E402

logs.setup()
paths.ensure()
srv = server.start(port)
print("ready", srv.url, flush=True)
srv.thread.join()
