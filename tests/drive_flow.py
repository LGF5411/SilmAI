"""Выбор диска для моделей против имитаций: вопрос перед первым скачиванием, нехватка места, перенос во время
скачивания, диск заполнился при переносе и при скачивании.

Нужны два tests/dev_server.py с FAKE_DRIVES и tmpfs на 40 МБ в /tmp/silm-small — см. CLAUDE.md «Как проверять».
"""
import json
import os
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:18765/?t=test-token"
URL2 = "http://127.0.0.1:18766/?t=test-token"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/shots-drive"
HOME = "/tmp/silm-dv"
D, E, SMALL, D2 = "/tmp/silm-dd/SilmAI", "/tmp/silm-de/SilmAI", "/tmp/silm-small/SilmAI", "/tmp/silm-dd2/SilmAI"
os.makedirs(OUT, exist_ok=True)
errors, checks = [], []


def ok(name, cond, info=""):
    checks.append((name, bool(cond), info))
    print(("OK  " if cond else "FAIL"), name, info, flush=True)


def files_in(root):
    return [os.path.join(r, f) for r, _, fs in os.walk(root) for f in fs]


def models_ready(pg, mid):
    return f"S.st.images.models.find(m => m.id === '{mid}').installed"


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 1400, "height": 900})
    # 409 «не хватает места» — ответ сервера, а не ошибка страницы: Chrome пишет его в консоль сам
    pg.on("console", lambda m: m.type == "error" and "status of 409" not in m.text and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL)
    pg.wait_for_selector("body.home .hero")
    pg.click(".nav [data-go=models]")
    pg.wait_for_selector("[data-move-to]")
    ok("на странице «Модели» видны диски с местом", pg.locator("[data-move-to]").count() == 3
       and "свободно 5,0 ГБ" in pg.inner_text("#pageCol"))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/d01-models-drives.png")

    # --- 1. первое скачивание спрашивает, куда качать; «Оставить здесь» запоминается
    pg.click("[data-task='{\"kind\":\"engine\"}']")
    pg.wait_for_selector(".overlay.ask")
    ok("перед первым скачиванием — вопрос «Куда скачивать модели?»", "Куда скачивать" in pg.inner_text(".overlay.ask h3"))
    ok("сразу предложен диск, где больше места", pg.evaluate("S.ask.pick") == "/tmp/silm-dd")
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/d02-ask-first.png")
    pg.click("[data-ask-drive='/tmp']")
    ok("на текущем диске кнопка «Скачать сюда»", "Скачать сюда" in pg.inner_text("[data-ask-go]"))
    pg.click("[data-ask-go]")
    pg.wait_for_function("S.st.images.engine.installed", timeout=30000)
    ok("движок скачан в папку программы", os.path.exists(f"{HOME}/engine/sd/sd-cli"))
    ok("выбор «оставить здесь» запомнен", json.load(open(f"{HOME}/storage.json")).get("models_dir") is None
       and pg.evaluate("S.storage.asked"))

    # --- 2. на текущем диске не хватает места → окно с другим диском → перенос и скачивание там
    pg.click("[data-task*='\"sdxl\"']")
    pg.wait_for_selector(".overlay.ask")
    ok("нехватка места: окно «Не хватает места»", "Не хватает места" in pg.inner_text(".overlay.ask h3"),
       pg.inner_text(".overlay.ask .dlg-head p"))
    ok("текущий диск выбрать нельзя", pg.locator("[data-ask-drive='/tmp']").is_disabled())
    ok("кнопка «Перенести и скачать»", "Перенести и скачать" in pg.inner_text("[data-ask-go]"))
    pg.click("[data-ask-ollama]")  # Ollama здесь — имитация, её не трогаем
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/d03-ask-no-space.png")
    pg.click("[data-ask-go]")
    pg.wait_for_function(models_ready(pg, "sdxl") + f" && S.storage && S.storage.root === '{D}'", timeout=90000)
    ok("движок переехал на D, старой копии нет", os.path.exists(f"{D}/engine/sd/sd-cli") and not os.path.exists(f"{HOME}/engine/sd/sd-cli"))
    ok("SDXL скачана сразу на D", os.path.exists(f"{D}/image/sdxl/sd_xl_base_1.0.safetensors")
       and not os.path.exists(f"{HOME}/models/image/sdxl"))
    ok("папка D запомнена", json.load(open(f"{HOME}/storage.json"))["models_dir"] == D)

    # --- 3. перенос во время скачивания: Z-Image качается → «Перенести сюда» → докачка на новом месте
    pg.click("[data-task*='\"zimage\"']")
    pg.wait_for_function("(tasksList().find(t => t.key === 'image:zimage') || {}).done > 4e6", timeout=20000)
    pg.click("[data-move-to='/tmp/silm-de']")
    pg.wait_for_selector("[data-move-go]:not([disabled])")
    ok("предупреждает, что скачивание продолжится", "продолжатся на новом месте" in pg.inner_text(".edit.move"))
    pg.click("[data-move-ollama]")
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/d04-move-while-downloading.png")
    pg.click("[data-move-go]")
    pg.wait_for_function(models_ready(pg, "zimage") + f" && S.storage && S.storage.root === '{E}'", timeout=90000)
    names = ("z_image_turbo-Q8_0.gguf", "Qwen3-4B-Instruct-2507-Q6_K.gguf", "ae.safetensors")
    ok("Z-Image докачана на E", all(os.path.exists(f"{E}/image/zimage/{n}") for n in names)
       and os.path.getsize(f"{E}/image/zimage/z_image_turbo-Q8_0.gguf") == 30_000_000)
    ok("на D ничего не осталось", not files_in(D))
    ranges = json.load(urllib.request.urlopen("http://127.0.0.1:18080/ranges"))["ranges"]
    ok("скачивание продолжилось с места (Range)", any(r.split(":")[0] in ("zimage.bin", "qwen.bin", "vae.bin") for r in ranges), str(ranges))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/d05-moved-to-e.png")

    # --- 4. на выбранном диске на деле места меньше (tmpfs 40 МБ) → понятная ошибка, всё осталось на E
    pg.click("[data-move-to='/tmp/silm-small']")
    pg.wait_for_selector("[data-move-go]:not([disabled])")
    pg.click("[data-move-ollama]")
    pg.click("[data-move-go]")
    pg.wait_for_function("(tasksList().find(t => t.key === 'move') || {}).state === 'error'", timeout=60000)
    ok("понятная ошибка, когда место кончилось при переносе", "не хватило места для переноса" in pg.inner_text("#pageCol"),
       pg.evaluate("(tasksList().find(t => t.key === 'move') || {}).error"))
    ok("модели остались на E", os.path.exists(f"{E}/image/zimage/ae.safetensors") and os.path.exists(f"{E}/engine/sd/sd-cli")
       and json.load(open(f"{HOME}/storage.json"))["models_dir"] == E)
    ok("на маленьком диске не осталось файлов", not files_in(SMALL))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/d06-move-no-space.png")
    pg.click("[data-go=new]")
    pg.click("[data-menu=model]")
    pg.click("[data-image-model='zimage']")
    pg.fill("#input", "Чашка капучино")
    pg.keyboard.press("Enter")
    pg.wait_for_function("!document.querySelector('#msgs .gen') && document.querySelectorAll('img.result').length >= 1", timeout=60000)
    ok("рисование работает из папки на E", True)

    # --- 5. второй запуск: папка моделей на диске, который заполнился во время скачивания
    pg.goto(URL2)
    pg.wait_for_selector("body.home .hero")
    pg.click(".nav [data-go=models]")
    pg.wait_for_selector("[data-task='{\"kind\":\"cutout\"}']")
    pg.click("[data-task='{\"kind\":\"cutout\"}']")
    pg.wait_for_selector("#pageCol [data-ask]", timeout=60000)
    ok("диск заполнился при скачивании: понятная ошибка", "закончилось место" in pg.inner_text("#pageCol"))
    ok("недокачанный файл удалён — диск не забит", not files_in(SMALL))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/d07-download-no-space.png")
    pg.click("#pageCol [data-ask]")
    pg.wait_for_selector(".overlay.ask")
    ok("кнопка «Выбрать другой диск» открывает выбор с другим диском", pg.evaluate("S.ask.pick") == "/tmp/silm-dd2")
    pg.click("[data-ask-ollama]")
    pg.click("[data-ask-go]")
    pg.wait_for_function(f"S.st.cutout.installed && S.storage && S.storage.root === '{D2}'", timeout=90000)
    ok("удаление фона скачано на другой диск", os.path.exists(f"{D2}/cutout/isnet-general-use.onnx"))

    ok("нет ошибок в консоли", not errors, "; ".join(errors[:3]))
    b.close()

bad = [c for c in checks if not c[1]]
print(f"\n{len(checks) - len(bad)}/{len(checks)} проверок прошло")
sys.exit(1 if bad else 0)
