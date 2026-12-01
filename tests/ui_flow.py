"""Полный проход по интерфейсу против имитаций (tests/dev_server.py должен быть запущен)."""
import json
import os
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:18765/?t=test-token"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/shots"
HOME = os.environ.get("SILM_HOME", "/tmp/silm-dev")
os.makedirs(OUT, exist_ok=True)
errors, checks = [], []


def ok(name, cond, info=""):
    checks.append((name, bool(cond), info))
    print(("OK  " if cond else "FAIL"), name, info, flush=True)


def jget(url):
    return json.load(urllib.request.urlopen(url))


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 1400, "height": 900})
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL)
    pg.wait_for_selector("#msgs .empty")
    pg.screenshot(path=f"{OUT}/01-chat-empty.png")

    # --- настройки: движок, модель картинок с остановкой и докачкой, скачивание модели Ollama
    pg.click(".foot [data-go=settings] >> nth=-1")
    pg.wait_for_selector("#sDesignerDyn .row")
    pg.screenshot(path=f"{OUT}/02-settings.png", full_page=True)
    pg.click("[data-task='{\"kind\":\"engine\"}']")
    pg.wait_for_function("document.querySelector('#sImagesDyn').innerText.includes('RTX 4070 (fake)')", timeout=30000)
    ok("движок установлен, видеокарта найдена", True)
    pg.click("[data-task*=image_model]")
    pg.wait_for_selector("#sImagesDyn [data-cancel]", timeout=10000)
    time.sleep(1.3)
    pg.screenshot(path=f"{OUT}/03-settings-downloading.png")
    pg.click("#sImagesDyn [data-cancel]")
    pg.wait_for_function("document.querySelector('#sImagesDyn').innerText.includes('Остановлено')", timeout=10000)
    part = f"{HOME}/models/image/sdxl/sd_xl_base_1.0.safetensors.part"
    ok("после остановки остался .part", os.path.exists(part), f"{os.path.getsize(part) if os.path.exists(part) else 0} байт")
    pg.click("[data-task*=image_model]")
    pg.wait_for_function("document.querySelector('#sImagesDyn').innerText.includes('основная')", timeout=40000)
    ranges = jget("http://127.0.0.1:18080/ranges")["ranges"]
    ok("докачка с места остановки (Range)", any(r.startswith("sdxl.bin:bytes=") and not r.endswith("=0-") for r in ranges), str(ranges))
    ok("файл модели целый", os.path.getsize(f"{HOME}/models/image/sdxl/sd_xl_base_1.0.safetensors") == 60_000_000)
    pg.click("[data-pull='gemma4:12b']")
    time.sleep(1.6)
    pg.screenshot(path=f"{OUT}/04-settings-pull.png")
    pg.wait_for_function("[...document.querySelectorAll('#sDesignerDyn .row b')].some(b => b.textContent === 'gemma4:12b')", timeout=20000)
    ok("gemma4:12b скачана через Ollama", True)
    pg.screenshot(path=f"{OUT}/05-settings-ready.png", full_page=True)

    # --- Дизайнер: ответ с размышлениями, предпросмотр, критика по снимку
    pg.click("[data-go=chat] >> nth=0")
    pg.fill("#input", "Сверстай первый экран сайта кофейни в Таллинне")
    pg.keyboard.press("Enter")
    pg.wait_for_selector("body.has-preview", timeout=20000)
    pg.wait_for_function("!document.querySelector('#msgs .status')", timeout=20000)
    pg.click("[data-act=think]")
    pg.screenshot(path=f"{OUT}/06-chat-answer.png")
    pg.click("#critique")
    pg.wait_for_selector(".msg.auto", timeout=40000)
    pg.wait_for_function("document.querySelectorAll('.msg.ai').length === 2 && !document.querySelector('#msgs .status')", timeout=40000)
    pg.screenshot(path=f"{OUT}/07-critique.png")
    log = jget("http://127.0.0.1:18434/log")
    chats = [e for e in log if "msgs" in e and e.get("stream") is not False]
    ok("критика отправила снимок модели", chats[-1]["msgs"][-1]["imgs"] == 1, str(chats[-1]["msgs"][-1]))
    ok("размышления включены", chats[-1]["think"] is True)

    # --- в обучение
    pg.click(".msg.ai >> nth=-1 >> [data-act=train]")
    pg.wait_for_selector(".overlay textarea")
    pg.fill(".overlay textarea", "Проблема: слабая ссылка «Посмотреть меню»\nГде: первый экран\nПочему: теряется\nКак исправить: кнопка с отступом 24px")
    pg.screenshot(path=f"{OUT}/08-train.png")
    pg.click("[data-dlg=save]")
    pg.wait_for_selector(".msg.ai >> nth=-1 >> .done")
    rec = json.loads(open(f"{HOME}/dataset/designer.jsonl", encoding="utf-8").read().splitlines()[-1])
    ok("пример сохранён со скриншотом", rec["edited"] and rec["messages"][1].get("images") and
       os.path.exists(f"{HOME}/dataset/" + rec["messages"][1]["images"][0]), rec["messages"][1].get("images"))

    # --- Картинки: русское описание, перевод, шаги, готовая картинка
    pg.click("#model")
    pg.click("[data-model='__image__']")
    pg.click("[data-ratio='3:2']")
    pg.fill("#input", "Керамическая чашка кофе в мягком утреннем свете")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('#msgs').innerText.includes('Рисую · шаг')", timeout=30000)
    pg.screenshot(path=f"{OUT}/09-image-progress.png")
    pg.wait_for_selector("img.result", timeout=30000)
    pg.wait_for_function("!document.querySelector('#msgs .gen')", timeout=10000)
    pg.screenshot(path=f"{OUT}/10-image-done.png")
    log = jget("http://127.0.0.1:18434/log")
    tr = [e for e in log if e.get("stream") is False]
    ok("перевод: без потока, без размышлений, модель выгружается сразу", tr and tr[-1]["think"] is False and tr[-1]["keep_alive"] == 0, str(tr[-1:]))
    ok("перед рисованием Ollama выгружена", any("unload" in e for e in log))
    ok("описание для модели показано", "ceramic coffee cup" in pg.inner_text("#msgs"))
    from PIL import Image
    name = pg.get_attribute("img.result", "src").split("/")[-1]
    with Image.open(f"{HOME}/files/{name}") as im:
        ok("формат 3:2 → 1216×832", im.size == (1216, 832), str(im.size))

    pg.click("[data-act=again]")
    pg.wait_for_function("document.querySelectorAll('img.result').length === 2", timeout=30000)
    ok("«Ещё вариант» без повторного перевода", len([e for e in jget("http://127.0.0.1:18434/log") if e.get("stream") is False]) == len(tr))

    # --- широкий экран
    pg.set_viewport_size({"width": 1920, "height": 1080})
    pg.goto(URL)  # как после перезапуска программы: чат открывается вместе с предпросмотром
    pg.wait_for_selector(".chat-row")
    pg.click(".chat-row >> nth=0")
    pg.frame_locator("#frame").locator("h1").wait_for(timeout=10000)
    ok("предпросмотр на 1920 показывает страницу", pg.frame_locator("#frame").locator("h1").inner_text() == "Kohv, mis ei kiirusta")
    pg.screenshot(path=f"{OUT}/11-wide-1920.png")
    pg.click("[data-vp=mobile]")
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/12-phone-preview.png")
    b.close()

ok("ошибок в консоли нет", not errors, str(errors))
print("ИТОГ:", "OK" if all(c[1] for c in checks) else "FAIL")
