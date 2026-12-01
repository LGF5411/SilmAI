"""Обучение своего стиля против имитаций: установка (подмена), папка фото, подписи Дизайнера, задание AI Toolkit,
прогресс по шагам, остановка и продолжение с точки сохранения, стиль в меню и в sd-cli, удаление.

dev_server с FAKE_TRAINER=1 (tests/fake_trainer.py вместо AI Toolkit) — см. CLAUDE.md «Как проверять».
"""
import json
import os
import shutil
import sys
import time
import urllib.request

from PIL import Image
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:18765/?t=test-token"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/shots-train"
HOME = os.environ.get("SILM_HOME", "/tmp/silm-tr")
PHOTOS = "/tmp/train-photos"
NAME = "doma_tallinna"
os.makedirs(OUT, exist_ok=True)
errors, checks = [], []


def ok(name, cond, info=""):
    checks.append((name, bool(cond), info))
    print(("OK  " if cond else "FAIL"), name, info, flush=True)


# папка фото: 8 нормальных, одно слишком маленькое и посторонний файл
shutil.rmtree(PHOTOS, ignore_errors=True)
os.makedirs(PHOTOS)
for i in range(8):
    Image.new("RGB", (900 + i * 10, 640), (40 + i * 20, 120, 160 - i * 10)).save(f"{PHOTOS}/IMG_{i:04d}.jpg", quality=90)
Image.new("RGB", (200, 150), (0, 0, 0)).save(f"{PHOTOS}/tiny.png")
open(f"{PHOTOS}/notes.txt", "w").write("не фото")
for f in ("/tmp/fake-train-job.json", "/tmp/fake-train-starts.log", "/tmp/fake-sd-args.log", "/tmp/fake-train-oom.log"):
    if os.path.exists(f):
        os.remove(f)

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 1400, "height": 900})
    pg.on("console", lambda m: m.type == "error" and "status of 409" not in m.text and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL)
    pg.wait_for_selector("body.home .hero")
    pg.click(".nav [data-go=models]")

    # движок и SilmAI Turbo — чтобы потом рисовать со стилем
    pg.click("[data-task='{\"kind\":\"engine\"}']")
    pg.wait_for_function("S.st.images.engine.installed", timeout=60000)
    pg.click("[data-task*='\"zimage\"']")
    pg.wait_for_function("S.st.images.models.find(m => m.id === 'zimage').installed", timeout=90000)

    # 1. установка обучения
    pg.wait_for_selector("[data-task='{\"kind\":\"trainer\"}']")
    ok("раздел «Свой стиль картинок» с кнопкой «Установить»", "Свой стиль картинок" in pg.inner_text("#pageCol"))
    pg.locator("[data-task='{\"kind\":\"trainer\"}']").scroll_into_view_if_needed()
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/t01-install.png")
    pg.click("[data-task='{\"kind\":\"trainer\"}']")
    pg.wait_for_function("S.st.trainer.installed", timeout=30000)
    pg.wait_for_selector("#trTitle")
    ok("после установки — форма обучения", pg.locator("#trFolder").count() == 1 and pg.locator("[data-train-length]").count() == 3)

    # 2. обучение: название, папка, «Быстро»
    pg.fill("#trTitle", "Дома Таллинна")
    pg.fill("#trFolder", PHOTOS)
    pg.click("[data-train-length=short]")
    pg.locator("[data-train-go]").scroll_into_view_if_needed()
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/t02-form.png")
    pg.click("[data-train-go]")
    pg.wait_for_function("(tasksList().find(t => t.key === 'train') || {}).done >= 400", timeout=60000)
    ok("прогресс по шагам", "Шаг" in pg.inner_text("#pageCol") and "из 1500" in pg.inner_text("#pageCol"),
       pg.evaluate("(tasksList().find(t => t.key === 'train') || {}).message"))
    pg.locator(".task .bar").first.scroll_into_view_if_needed()
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/t03-training.png")

    # во время обучения видеокарта занята: картинки не рисуются
    res = pg.evaluate("""async () => { const r = await fetch('/api/image', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Silm-Token': TOKEN}, body: JSON.stringify({prompt: 'дом'})}); return await r.text(); }""")
    ok("во время обучения картинка не рисуется — понятная причина", "Идёт обучение стиля" in res, res[:160])

    job = json.load(open("/tmp/fake-train-job.json"))
    pr = job["config"]["process"][0]
    ok("задание AI Toolkit: Z-Image Turbo + адаптер v2, 12 ГБ",
       pr["model"]["arch"] == "zimage:turbo" and "zimage_turbo_training_adapter_v2" in pr["model"]["assistant_lora_path"]
       and pr["model"]["quantize"] and pr["model"]["low_vram"] and pr["train"]["steps"] == 1500
       and pr["datasets"][0]["resolution"] == [512, 768] and pr["network"]["linear"] == 16
       and pr["trigger_word"] == f"silm_{NAME}")
    oom = [json.loads(l) for l in open("/tmp/fake-train-oom.log")] if os.path.exists("/tmp/fake-train-oom.log") else []
    ok("нехватка видеопамяти: кодировщик в оперативной памяти, вторая попытка выносит половину модели",
       len(oom) == 1 and oom[0]["layer_offloading"] and oom[0]["layer_offloading_text_encoder_percent"] == 1.0
       and oom[0]["layer_offloading_transformer_percent"] == 0.0
       and pr["model"]["layer_offloading_transformer_percent"] == 0.5, str(oom)[:160])
    ds = f"{HOME}/train/datasets/{NAME}"
    caps = sorted(f for f in os.listdir(ds) if f.endswith(".txt"))
    ok("набор: 8 фото (маленькое и не-фото пропущены) с подписями от Дизайнера", len(caps) == 8
       and all(open(f"{ds}/{c}").read().startswith(f"silm_{NAME}, a photograph of a wooden house") for c in caps),
       open(f"{ds}/{caps[0]}").read() if caps else "")

    # 3. остановка и продолжение с точки сохранения
    pg.click("#pageCol .task [data-cancel]")
    pg.wait_for_function("(tasksList().find(t => t.key === 'train') || {}).state === 'cancelled'", timeout=20000)
    ok("остановка: сообщение про продолжение", "продолжится с последней сохранённой точки" in pg.inner_text("#pageCol"))
    pg.click("[data-train-again]")
    pg.wait_for_function("(tasksList().find(t => t.key === 'train') || {}).state === 'done'", timeout=90000)
    starts = open("/tmp/fake-train-starts.log").read().split()
    ok("продолжение с точки сохранения, а не с нуля", len(starts) == 4 and int(starts[3]) >= 250, " ".join(starts))
    lora = f"{HOME}/models/loras/{NAME}.safetensors"
    meta = json.load(open(f"{HOME}/models/loras/{NAME}.json")) if os.path.exists(lora) else {}
    ok("готовый стиль в models/loras", os.path.exists(lora) and meta.get("title") == "Дома Таллинна"
       and meta.get("photos") == 8 and meta.get("steps") == 1500 and meta.get("trigger") == f"silm_{NAME}")
    pg.wait_for_selector(f"[data-style-del='{NAME}']")
    pg.locator(f"[data-style-del='{NAME}']").scroll_into_view_if_needed()
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/t04-done.png")

    # 4. стиль в чате картинок: кнопка под полем → меню → в sd-cli
    pg.click("[data-go=new]")
    pg.click("[data-menu=model]")
    pg.click("[data-image-model='zimage']")
    pg.wait_for_selector("[data-menu=style]")
    ok("под полем кнопка «Без стиля»", "Без стиля" in pg.inner_text("[data-menu=style]"))
    pg.click("[data-menu=style]")
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/t05-style-menu.png")
    pg.click(f"[data-set-style='{NAME}']")
    pg.wait_for_function(f"S.st.settings.image_style === '{NAME}'")
    ok("стиль выбран и показан под полем", "Дома Таллинна" in pg.inner_text("[data-menu=style]"))
    pg.fill("#input", "дом у леса")
    pg.keyboard.press("Enter")
    pg.wait_for_function("!document.querySelector('#msgs .gen') && document.querySelectorAll('img.result').length >= 1", timeout=60000)
    log = open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines()
    args = json.loads([l for l in log if l.startswith("[")][-1])
    prompt = json.loads([l for l in log if l.startswith("PROMPT ")][-1][7:])
    ok("sd-cli получил папку стилей", "--lora-model-dir" in args and args[args.index("--lora-model-dir") + 1].endswith("models/loras"))
    ok("в описании слово-ключ и <lora:…:0.85>", prompt.startswith(f"silm_{NAME}, ") and prompt.endswith(f"<lora:{NAME}:0.85>"), prompt[:120])

    # 5. удаление стиля
    pg.click(".nav [data-go=models]")
    pg.click(f"[data-style-del='{NAME}']")
    pg.click(f"[data-style-del='{NAME}']")
    pg.wait_for_function("!S.st.trainer.styles.length", timeout=10000)
    ok("стиль удалён вместе с набором и точками", not os.path.exists(lora) and not os.path.exists(ds)
       and not os.path.exists(f"{HOME}/train/output/{NAME}") and pg.evaluate("S.st.settings.image_style") == "")

    ok("нет ошибок в консоли", not errors, "; ".join(errors[:3]))
    b.close()

bad = [c for c in checks if not c[1]]
print(f"\n{len(checks) - len(bad)}/{len(checks)} проверок прошло")
sys.exit(1 if bad else 0)
