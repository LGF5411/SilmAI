"""Полный проход по интерфейсу против имитаций (tests/dev_server.py должен быть запущен)."""
import json
import os
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:18765"
URL = BASE + "/?t=test-token"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/shots"
HOME = os.environ.get("SILM_HOME", "/tmp/silm-dev")
os.makedirs(OUT, exist_ok=True)
errors, checks = [], []
BRIEF = "Тёмная тема #0F1115, акцент #7CFFB2, аватарки только круглые"
SKILL = "Кнопки без таблеток: радиус 6px, текст глаголом"


def ok(name, cond, info=""):
    checks.append((name, bool(cond), info))
    print(("OK  " if cond else "FAIL"), name, info, flush=True)


def jget(url, token=False):
    req = urllib.request.Request(url, headers={"X-Silm-Token": "test-token"} if token else {})
    return json.load(urllib.request.urlopen(req))


def ollama_chats():
    return [e for e in jget("http://127.0.0.1:18434/log") if "msgs" in e and e.get("stream") is not False]


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 1400, "height": 900})
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(URL)
    pg.wait_for_selector("body.home .hero")
    pg.wait_for_function("document.fonts.status === 'loaded'")
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/01-home.png")
    ok("шрифт Onest загружен", pg.evaluate("document.fonts.check('15px Onest', 'Привет')"))

    # --- модели: движок, модель картинок с остановкой и докачкой, скачивание модели Ollama
    pg.click(".nav [data-go=models]")
    pg.wait_for_selector("#pageCol .row")
    pg.screenshot(path=f"{OUT}/02-models.png", full_page=True)
    pg.click("[data-task='{\"kind\":\"engine\"}']")
    pg.wait_for_function("document.querySelector('#pageCol').innerText.includes('RTX 4070 (fake)')", timeout=30000)
    ok("движок установлен, видеокарта найдена", True)
    pg.click("[data-task*=image_model]")
    pg.wait_for_selector("#pageCol [data-cancel]", timeout=10000)
    time.sleep(1.3)
    pg.screenshot(path=f"{OUT}/03-models-downloading.png")
    ok("прогресс виден и в боковой панели", pg.locator(".nav .pct").count() == 1)
    pg.click("#pageCol [data-cancel]")
    pg.wait_for_function("document.querySelector('#pageCol').innerText.includes('Остановлено')", timeout=10000)
    part = f"{HOME}/models/image/sdxl/sd_xl_base_1.0.safetensors.part"
    ok("после остановки остался .part", os.path.exists(part), f"{os.path.getsize(part) if os.path.exists(part) else 0} байт")
    pg.click("[data-task*=image_model]")
    pg.wait_for_function("S.st.images.models.some(m => m.id === 'sdxl' && m.installed)", timeout=40000)
    ranges = jget("http://127.0.0.1:18080/ranges")["ranges"]
    ok("докачка с места остановки (Range)", any(r.startswith("sdxl.bin:bytes=") and not r.endswith("=0-") for r in ranges), str(ranges))
    ok("файл модели целый", os.path.getsize(f"{HOME}/models/image/sdxl/sd_xl_base_1.0.safetensors") == 60_000_000)
    pg.click("[data-pull='gemma4:12b']")
    time.sleep(1.6)
    pg.screenshot(path=f"{OUT}/04-models-pull.png")
    pg.wait_for_function("S.st.ollama.models.some(m => m.name === 'gemma4:12b')", timeout=20000)
    ok("gemma4:12b скачана через Ollama", True)
    pg.screenshot(path=f"{OUT}/05-models-ready.png", full_page=True)

    # --- проекты: правила проекта
    pg.click(".nav [data-go=projects]")
    pg.wait_for_selector("[data-new-project]")
    pg.screenshot(path=f"{OUT}/06-projects-empty.png")
    pg.click("[data-new-project]")
    pg.fill("#projName", "Lobby")
    pg.fill("#projBrief", BRIEF)
    pg.click("[data-save-project]")
    pg.wait_for_selector(".toast")
    proj = jget(BASE + "/api/projects", token=True)
    ok("проект сохранён с правилами", len(proj) == 1 and proj[0]["name"] == "Lobby" and proj[0]["brief"] == BRIEF, str(proj))
    pid = proj[0]["id"]
    pg.screenshot(path=f"{OUT}/07-project.png")

    # --- навыки: свой навык «в новых чатах» и встроенные правила
    pg.click(".nav [data-go=skills]")
    pg.click("[data-new-skill]")
    pg.fill("#skName", "Кнопки")
    pg.fill("#skText", SKILL)
    pg.click("[data-save-skill]")
    pg.wait_for_selector(".toast")
    pg.click("[data-skill-default]")
    pg.wait_for_selector("[data-skill-default] .box2.on")
    sk = jget(BASE + "/api/skills", token=True)
    ok("навык сохранён и включён для новых чатов", len(sk) == 1 and sk[0]["text"] == SKILL and sk[0]["default"], str(sk))
    pg.click("[data-edit=critique]")
    pg.fill("#skText", "Проверь снимок {width} px и найди три главные проблемы.")
    pg.click("[data-save-skill=critique]")
    pg.wait_for_selector("text=свои правила")
    ok("встроенные правила меняются", jget(BASE + "/api/prompts", token=True)["critique"]["custom"])
    pg.screenshot(path=f"{OUT}/08-skills.png")
    pg.click("[data-edit=critique]")
    pg.click("[data-reset-skill=critique]")
    pg.wait_for_function("!document.querySelector('#pageCol').innerText.includes('свои правила')")
    ok("встроенные правила возвращаются", not jget(BASE + "/api/prompts", token=True)["critique"]["custom"])

    # --- новый чат в проекте: меню проекта под полем, ответ, предпросмотр
    pg.click(".nav [data-go=new]")
    pg.wait_for_selector("body.home .hero")
    ok("новый чат сразу с навыком «в новых чатах»", "Навыки · 1" in pg.inner_text("#under"))
    pg.click("[data-menu=project]")
    pg.wait_for_selector(".menu [data-set-project]")
    pg.screenshot(path=f"{OUT}/09-home-menu.png")
    pg.click(f"[data-set-project='{pid}']")
    ok("проект выбран под полем", "Lobby" in pg.inner_text("#under"))
    pg.fill("#input", "Сверстай первый экран сайта кофейни в Таллинне")
    pg.keyboard.press("Enter")
    pg.wait_for_selector("body.talk")
    pg.wait_for_selector("body.has-preview", timeout=20000)
    pg.wait_for_function("!document.querySelector('#msgs .status')", timeout=20000)
    pg.click("[data-act=think]")
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/10-chat-answer.png")
    sysp = ollama_chats()[-1]["system"]
    ok("правила проекта ушли модели", BRIEF in sysp and "ПРОЕКТ «Lobby»" in sysp)
    ok("навык ушёл модели", SKILL in sysp and "НАВЫК «Кнопки»" in sysp)
    pg.click("#critique")
    pg.wait_for_selector(".msg.auto", timeout=40000)
    pg.wait_for_function("document.querySelectorAll('.msg.ai').length === 2 && !document.querySelector('#msgs .status')", timeout=40000)
    pg.screenshot(path=f"{OUT}/11-critique.png")
    last = ollama_chats()[-1]
    ok("критика отправила снимок модели", last["msgs"][-1]["imgs"] == 1, str(last["msgs"][-1]))
    ok("размышления включены", last["think"] is True)
    ok("чат проекта отмечен в списке", pg.locator(".chat-row .fold").count() == 1)

    # --- в обучение
    pg.click(".msg.ai >> nth=-1 >> [data-act=train]")
    pg.wait_for_selector(".overlay textarea")
    pg.fill(".overlay textarea", "Проблема: слабая ссылка «Посмотреть меню»\nГде: первый экран\nПочему: теряется\nКак исправить: кнопка с отступом 24px")
    pg.screenshot(path=f"{OUT}/12-train.png")
    pg.click("[data-dlg=save]")
    pg.wait_for_selector(".msg.ai >> nth=-1 >> .done")
    rec = json.loads(open(f"{HOME}/dataset/designer.jsonl", encoding="utf-8").read().splitlines()[-1])
    ok("пример сохранён со скриншотом", rec["edited"] and rec["messages"][1].get("images") and
       os.path.exists(f"{HOME}/dataset/" + rec["messages"][1]["images"][0]), rec["messages"][1].get("images"))
    ok("пример помнит проект и его правила", rec.get("project") == pid and BRIEF in rec["messages"][0]["content"])

    # --- Картинки: русское описание, перевод, шаги, готовая картинка
    pg.click("[data-menu=model]")
    pg.wait_for_selector(".menu [data-model]")
    pg.screenshot(path=f"{OUT}/13-model-menu.png")
    pg.click("[data-image-model='sdxl']")
    pg.click("[data-menu=size]")
    pg.wait_for_selector(".menu [data-ratio='3:2']")
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/13b-size-menu.png")
    pg.click("[data-ratio='3:2']")
    pg.fill("#input", "Керамическая чашка кофе в мягком утреннем свете")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('#msgs').innerText.includes('Рисую · шаг')", timeout=30000)
    pg.screenshot(path=f"{OUT}/14-image-progress.png")
    pg.wait_for_selector("img.result", timeout=30000)
    pg.wait_for_function("!document.querySelector('#msgs .gen')", timeout=10000)
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/15-image-done.png")
    log = jget("http://127.0.0.1:18434/log")
    tr = [e for e in log if e.get("stream") is False and not any(m["imgs"] for m in e["msgs"])]
    ok("перевод: без потока, без размышлений, модель выгружается сразу", tr and tr[-1]["think"] is False and tr[-1]["keep_alive"] == 0, str(tr[-1:]))
    ok("перед рисованием Ollama выгружена", any("unload" in e for e in log))
    ok("описание для модели показано", "ceramic coffee cup" in pg.inner_text("#msgs"))
    from PIL import Image
    name = pg.get_attribute("img.result", "src").split("/")[-1]
    with Image.open(f"{HOME}/files/{name}") as im:
        ok("формат 3:2 → 1216×832", im.size == (1216, 832), str(im.size))

    pg.click("[data-act=again]")
    pg.wait_for_function("document.querySelectorAll('img.result').length === 2", timeout=30000)
    ok("«Ещё вариант» без повторного перевода", len([e for e in jget("http://127.0.0.1:18434/log") if e.get("stream") is False and not any(m["imgs"] for m in e["msgs"])]) == len(tr))

    # --- удаление фона: кнопка под картинкой → скачать модель → вырезать (настоящая IS-Net на процессоре)
    pg.click(".msg.ai >> nth=-1 >> [data-act=cut]")
    pg.wait_for_selector("[data-cut-install]")
    pg.screenshot(path=f"{OUT}/16-cut-need.png")
    pg.click("[data-cut-install]")
    pg.wait_for_selector("img.result.cut", timeout=120000)
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/17-cut-done.png")
    from PIL import Image as _I
    cutname = pg.get_attribute("img.result.cut", "src").split("/")[-1]
    with _I.open(f"{HOME}/files/{cutname}") as im:
        ok("вырезанная картинка — PNG с прозрачностью того же размера", im.mode == "RGBA" and im.size == (1216, 832), f"{im.mode} {im.size}")
    pg.click(".msg.ai >> nth=-1 >> [data-act=cutview]")
    ok("«С фоном» показывает исходную картинку", pg.locator(".msg.ai >> nth=-1 >> img.result.cut").count() == 0)

    # --- «без фона» в описании: рисуем на светлом ровном фоне и вырезаем сразу
    pg.fill("#input", "Ёлка без фона, реалистичная")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelectorAll('img.result.cut').length >= 1 && !document.querySelector('#msgs .gen')", timeout=60000)
    p_used = pg.inner_text(".msg.ai >> nth=-1 >> .prompt-en")
    ok("«без фона» → описание с ровным светлым фоном", "plain light grey" in p_used, p_used[:120])
    cutname = pg.get_attribute(".msg.ai >> nth=-1 >> img.result", "src").split("/")[-1]
    with _I.open(f"{HOME}/files/{cutname}") as im:
        a = im.getchannel("A")
        w, h = im.size
        corner, center = a.getpixel((8, 8)), a.getpixel((w // 2, int(h * 0.55)))
        ok("фон прозрачный, ёлка плотная", cutname.endswith("-cut.png") and corner < 20 and center > 235, f"угол {corner}, центр {center}")
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/18-auto-cut.png")

    # --- проверка картинки Дизайнером и перерисовка с исправлениями
    n_before = pg.locator("img.result").count()
    pg.click(".msg.ai >> nth=-1 >> [data-act=check]")
    pg.wait_for_selector(".checkres [data-act=fix]", timeout=30000)
    ok("Дизайнер нашёл несоответствия", "Нет блюдца" in pg.inner_text(".checkres"))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/18b-check.png")
    pg.click(".checkres [data-act=fix]")
    pg.wait_for_function(f"!document.querySelector('#msgs .gen') && document.querySelectorAll('img.result').length === {n_before + 1}", timeout=60000)
    ok("перерисовано по исправленному описанию", "on a saucer" in pg.inner_text(".msg.ai >> nth=-1 >> .prompt-en"))

    # --- точный размер 1920×1080, два варианта, образец; увеличение ×2
    pg.click("[data-menu=size]")
    pg.click("[data-size='1920x1080']")
    pg.click("[data-count]")
    pg.set_input_files("#file", f"{HOME}/files/" + pg.get_attribute("img.result >> nth=0", "src").split("/")[-1])
    pg.wait_for_selector("[data-strength]")
    ok("с образцом по умолчанию — «предмет не менять»", "Предмет не менять" in pg.inner_text("[data-strength]"))
    for _ in range(3):
        pg.click("[data-strength]")
    ok("режим «свободно по мотивам»", "Свободно" in pg.inner_text("[data-strength]"))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/18c-under-row.png")
    n_before = pg.locator("img.result").count()
    pg.fill("#input", "Чашка кофе на столе, вид сверху")
    pg.keyboard.press("Enter")
    pg.wait_for_function(f"!document.querySelector('#msgs .gen') && document.querySelectorAll('img.result').length === {n_before + 2}", timeout=90000)
    args = json.loads([l for l in open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines() if l.startswith("[")][-1])
    ok("образец, сила и два варианта ушли движку", "-i" in args and args[args.index("--strength") + 1] == "0.8" and args[args.index("-b") + 1] == "2"
       and args[args.index("-W") + 1] == "1360" and args[args.index("-H") + 1] == "768", str(args[-14:]))
    names = [pg.get_attribute(f"img.result >> nth={n_before + k}", "src").split("/")[-1] for k in (0, 1)]
    with _I.open(f"{HOME}/files/{names[0]}") as a, _I.open(f"{HOME}/files/{names[1]}") as b2:
        ok("оба варианта — ровно 1920×1080", a.size == (1920, 1080) and b2.size == (1920, 1080), f"{a.size} {b2.size}")
    ok("без модели увеличения — честная пометка «растянуто»", "без модели увеличения" in pg.inner_text(".msg.ai >> nth=-1"))
    pg.click(".msg.ai >> nth=-1 >> [data-act=upscale]")
    pg.wait_for_selector("[data-up-install]")
    pg.click("[data-up-install]")
    pg.wait_for_function("S.chat.messages[S.chat.messages.length - 1].big === true", timeout=60000)
    big = pg.get_attribute(".msg.ai >> nth=-1 >> img.result", "src").split("/")[-1]
    with _I.open(f"{HOME}/files/{big}") as im:
        ok("увеличение ×2 → 3840×2160", im.size == (3840, 2160), str(im.size))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/18d-variants-upscaled.png")
    pg.click("[data-count]")
    pg.click("[data-count]")

    # --- предмет в сцене: ёлка с образца остаётся пиксель в пиксель, рисуется только фон; затем уточнение словами
    tree = pg.evaluate("S.chat.messages.find(m => m.cut && (m.src || '').includes('Ёлка')).images[0]")
    pg.click("[data-menu=size]")
    pg.click("[data-size='1600x600']")
    pg.set_input_files("#file", f"{HOME}/files/{tree}")
    pg.wait_for_selector("[data-strength]")
    pg.click("[data-strength]")  # свободно → предмет не менять
    ok("режим «предмет не менять»", "Предмет не менять" in pg.inner_text("[data-strength]"))
    n_ai = pg.locator(".msg.ai").count()
    pg.fill("#input", "Ёлка парит по центру, сзади природа")
    pg.keyboard.press("Enter")
    pg.wait_for_function(f"document.querySelectorAll('.msg.ai').length > {n_ai} && !S.busy", timeout=90000)
    calls = [json.loads(l) for l in open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines() if l.startswith("[")]
    args, blend = calls[-2], calls[-1]  # фон без образца, потом «вписывание» по готовой вставке
    ok("вписывание: второй проход по вставке с маской и силой 0.9",
       "-i" in blend and "--mask" in blend and blend[blend.index("--strength") + 1] == "0.9"
       and pg.evaluate("(ms => ms[ms.length - 1].blended === true)(S.chat.messages)"))
    name = pg.get_attribute(".msg.ai >> nth=-1 >> img.result", "src").split("/")[-1]
    with _I.open(f"{HOME}/files/{name}") as im:
        px = im.convert("RGB").getpixel((800, 330))
        ok("предмет в сцене: ёлка в центре баннера 1600×600, образец движку не уходит",
           im.size == (1600, 600) and "-i" not in args and px[1] > px[0] + 30 and px[1] > px[2] + 20, f"{im.size} {px}")
    sysmsg = [e for e in jget("http://127.0.0.1:18434/log") if e.get("stream") is False][-1]["system"]
    ok("Дизайнеру сказано описывать только фон", "ONLY the place" in sysmsg)
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/18e-scene.png")
    # --- «Нравится»: память вкуса и папка для обучения
    pg.click(".msg.ai >> nth=-1 >> [data-act=like]")
    time.sleep(0.6)
    taste = json.load(open(f"{HOME}/taste.json", encoding="utf-8"))
    ok("«Нравится»: запись в taste.json и копия в liked", taste[-1]["like"] is True and taste[-1]["name"] == name
       and os.path.exists(f"{HOME}/liked/{name}") and pg.locator(".msg.ai >> nth=-1 >> [data-act=like].rated").count() == 1)
    n_ai = pg.locator(".msg.ai").count()
    pg.fill("#input", "сделай фон зимним")
    pg.keyboard.press("Enter")
    pg.wait_for_function(f"document.querySelectorAll('.msg.ai').length > {n_ai} && !S.busy", timeout=90000)
    last = [e for e in jget("http://127.0.0.1:18434/log") if e.get("stream") is False][-1]
    ok("уточнение: прошлый запрос и описание ушли Дизайнеру, предмет тот же",
       "continuing work on an earlier picture" in last["system"] and "marked pictures made from these descriptions as good" in last["system"] and pg.evaluate("(ms => ms[ms.length - 1].scene && ms[ms.length - 1].init === ms[ms.length - 3].init)(S.chat.messages)"))
    ok("без модели правки — честная подсказка", pg.locator("[data-editneed]").count() >= 1)
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/18f-edit-need.png")

    # --- «Ответить»: модель правки меняет саму картинку
    pg.click("[data-editneed] >> nth=-1 >> [data-task]")
    pg.wait_for_function("S.st.images.models.some(m => m.id === 'klein' && m.installed)", timeout=60000)
    src_name = pg.get_attribute(".msg.ai >> nth=-2 >> img.result", "src").split("/")[-1]
    pg.click(".msg.ai >> nth=-2 >> [data-act=reply]")
    ok("метка «Правка этой картинки» над полем", "Правка этой картинки" in pg.inner_text("#pending"))
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/18g-reply-chip.png")
    n_ai = pg.locator(".msg.ai").count()
    pg.fill("#input", "добавь глянца телефону")
    pg.keyboard.press("Enter")
    pg.wait_for_function(f"document.querySelectorAll('.msg.ai').length > {n_ai} && !S.busy", timeout=90000)
    args = json.loads([l for l in open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines() if l.startswith("[")][-1])
    last = [e for e in jget("http://127.0.0.1:18434/log") if e.get("stream") is False][-1]
    out_name = pg.get_attribute(".msg.ai >> nth=-1 >> img.result", "src").split("/")[-1]
    with _I.open(f"{HOME}/files/{out_name}") as im:
        ok("правка: модель klein получила именно выбранную картинку, 4 шага, размер сохранён",
           "-r" in args and args[args.index("-r") + 1].endswith(src_name) and "klein" in args[args.index("--diffusion-model") + 1]
           and args[args.index("--steps") + 1] == "4" and im.size == (1600, 600), f"{im.size} {args[:12]}")
    ok("Дизайнер пишет инструкцию правки", "image editing model" in last["system"])

    # --- «Оживить»: ролик из картинки (SilmAI Video)
    pg.click(".msg.ai >> nth=-1 >> [data-act=animate]")
    pg.wait_for_selector("[data-videoneed] [data-task]")
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/18h-video-need.png")
    pg.click("[data-videoneed] [data-task]")
    pg.wait_for_function("S.st.images.models.some(m => m.id === 'video' && m.installed)", timeout=60000)
    pg.click(".msg.ai >> nth=-1 >> [data-act=animate]")
    ok("метка «Видео из этой картинки»", "Видео из этой картинки" in pg.inner_text("#pending"))
    pg.click("[data-vq]")
    ok("качество 720p · 5 с", "720p" in pg.inner_text("[data-vq]"))
    time.sleep(0.2)
    pg.screenshot(path=f"{OUT}/18i-video-chip.png")
    pg.click("#send")
    pg.wait_for_selector("video.result", timeout=90000)
    pg.wait_for_function("!S.busy")
    args = json.loads([l for l in open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines() if l.startswith("[")][-1])
    ok("видео: vid_gen, первый кадр без --strength, 1280×704, 121 кадр, 30 шагов, проявка по частям",
       args[:2] == ["-M", "vid_gen"] and "-i" in args and "--strength" not in args and args[args.index("-W") + 1] == "1280"
       and args[args.index("-H") + 1] == "704" and args[args.index("--video-frames") + 1] == "121"
       and args[args.index("--steps") + 1] == "30" and "--vae-tiling" in args and "--t5xxl" in args, str(args[-16:]))
    vname = pg.get_attribute("video.result", "src").split("/")[-1]
    ok("ролик .webm сохранён и играет", vname.endswith(".webm") and os.path.getsize(f"{HOME}/files/{vname}") > 1000
       and pg.evaluate("new Promise(r => { const v = document.querySelector('video.result'); if (v.readyState >= 2) r(true); else { v.onloadeddata = () => r(true); v.onerror = () => r(false); setTimeout(() => r(false), 8000); } })"))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/18j-video-done.png")
    # приложенная картинка при установленной модели правки — тоже правка по словам
    pg.set_input_files("#file", f"{HOME}/files/{src_name}")
    pg.wait_for_selector("[data-strength]")
    ok("в новом окне режим по умолчанию — правка", pg.evaluate("editorReady() && (() => { const k = S.strength; S.strength = 'edit'; const r = refMode(); S.strength = k; return r; })()") == "edit")
    for _ in range(5):
        if "Авто: предмет в сцену" in pg.inner_text("[data-strength]"):
            break
        pg.click("[data-strength]")
    ok("режим «Авто» есть в переключателе", "Авто: предмет в сцену" in pg.inner_text("[data-strength]"))
    n_ai = pg.locator(".msg.ai").count()
    pg.fill("#input", "можешь на телефон добавить глянца?")
    pg.keyboard.press("Enter")
    pg.wait_for_function(f"document.querySelectorAll('.msg.ai').length > {n_ai} && !S.busy", timeout=90000)
    args = json.loads([l for l in open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines() if l.startswith("[")][-1])
    ok("приложенная картинка ушла модели правки", "-r" in args and "klein" in args[args.index("--diffusion-model") + 1])
    pg.click("[data-noreply]")
    ok("крестик у метки — следующая картинка новая", pg.locator(".replychip").count() == 0)
    pg.click("[data-menu=size]")
    pg.click("[data-ratio='3:2']")

    # --- Z-Image Turbo: выбор в меню, скачивание трёх файлов, свои ключи движка
    pg.click("[data-menu=model]")
    pg.wait_for_selector(".menu [data-image-model='zimage']")
    pg.screenshot(path=f"{OUT}/19-image-models-menu.png")
    pg.click("[data-image-model='zimage']")
    pg.wait_for_selector("[data-install-images]")
    pg.click("[data-install-images]")
    pg.wait_for_function("S.st.images.models.some(m => m.id === 'zimage' && m.installed)", timeout=60000)
    ok("Z-Image Turbo скачана (три файла)", all(os.path.exists(f"{HOME}/models/image/zimage/{f}") for f in
                                                 ("z_image_turbo-Q8_0.gguf", "Qwen3-4B-Instruct-2507-Q6_K.gguf", "ae.safetensors")))
    pg.evaluate("document.querySelector('[data-noreply]')?.click()")
    n_ai = pg.locator(".msg.ai").count()
    pg.fill("#input", "Керамическая чашка кофе в мягком утреннем свете")
    pg.keyboard.press("Enter")
    pg.wait_for_function(f"!document.querySelector('#msgs .gen') && document.querySelectorAll('.msg.ai').length > {n_ai} && !S.busy", timeout=60000)
    args = json.loads([l for l in open("/tmp/fake-sd-args.log", encoding="utf-8").read().splitlines() if l.startswith("[")][-1])
    ok("Z-Image: diffusion-model + llm + vae + offload, 8 шагов, cfg 1, без negative и sampler",
       "--diffusion-model" in args and "--llm" in args and "--offload-to-cpu" in args and args[args.index("--steps") + 1] == "8"
       and args[args.index("--cfg-scale") + 1] == "1.0" and "--negative-prompt-file" not in args and "--sampling-method" not in args, str(args))
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/20-zimage-done.png")
    pg.click(".nav [data-go=models]")
    pg.wait_for_selector("#pageCol .row")
    pg.evaluate("""() => { const el = [...document.querySelectorAll('#pageCol .sub')].find(e => e.textContent.includes('Модели'));
                          const pane = document.querySelector('#page'); pane.scrollTop = el.offsetTop - 120; }""")
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/21-models-images.png")

    # --- перенос моделей на другой диск (здесь — в /tmp/silm-d): копия, переключение, удаление старых
    import shutil as _sh
    _sh.rmtree("/tmp/silm-d", ignore_errors=True)
    pg.evaluate("document.querySelector('#page').scrollTop = 0")
    pg.wait_for_selector("[data-move-pick]", timeout=15000)
    pg.click("[data-move-pick]")
    pg.fill("#movePath", "/tmp/silm-d")
    pg.press("#movePath", "Tab")
    pg.wait_for_function("document.querySelector('#pageCol').innerText.includes('/tmp/silm-d/SilmAI')")
    pg.click("[data-move-ollama]")  # Ollama здесь — имитация, её не трогаем
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/22-move-confirm.png")
    pg.click("[data-move-go]")
    pg.wait_for_function("S.storage && S.storage.custom && S.storage.root === '/tmp/silm-d/SilmAI'", timeout=60000)
    new = "/tmp/silm-d/SilmAI"
    ok("модели перенесены в новую папку", os.path.exists(f"{new}/image/sdxl/sd_xl_base_1.0.safetensors")
       and os.path.exists(f"{new}/image/zimage/z_image_turbo-Q8_0.gguf") and os.path.exists(f"{new}/cutout/isnet-general-use.onnx")
       and os.path.exists(f"{new}/engine/sd/sd-cli"))
    ok("старые копии удалены", not os.path.exists(f"{HOME}/models/image/sdxl") and not os.path.exists(f"{HOME}/engine/sd/sd-cli"))
    ok("папка запомнена", json.load(open(f"{HOME}/storage.json"))["models_dir"] == new)
    ok("после переноса всё на месте", pg.evaluate("S.st.images.engine.installed && S.st.images.models.every(m => m.installed) && S.st.cutout.installed"))
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/23-moved.png")
    pg.click(".chat-row >> nth=0")
    pg.click("[data-menu=model]")
    pg.click("[data-image-model='sdxl']")
    pg.evaluate("document.querySelector('[data-noreply]')?.click()")
    pg.fill("#input", "Чашка без фона")
    pg.keyboard.press("Enter")
    pg.wait_for_function("!document.querySelector('#msgs .gen') && document.querySelectorAll('img.result.cut').length >= 2", timeout=60000)
    ok("рисование и вырезание работают из новой папки", True)

    # --- широкий экран
    pg.set_viewport_size({"width": 1920, "height": 1080})
    pg.goto(URL)  # как после перезапуска программы
    pg.wait_for_selector("body.home .hero")
    pg.wait_for_function("document.fonts.status === 'loaded'")
    time.sleep(0.3)
    pg.screenshot(path=f"{OUT}/16-home-1920.png")
    pg.click(".chat-row >> nth=-1")
    pg.frame_locator("#frame").locator("h1").wait_for(timeout=10000)
    ok("после перезапуска вырезанная картинка на месте", pg.locator("img.result.cut").count() >= 1)
    ok("предпросмотр на 1920 показывает страницу", pg.frame_locator("#frame").locator("h1").inner_text() == "Kohv, mis ei kiirusta")
    ok("старый чат помнит проект", pg.evaluate(f"S.chat.project === '{pid}'"))
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/17-wide-1920.png")
    pg.click("[data-vp=mobile]")
    time.sleep(0.4)
    pg.screenshot(path=f"{OUT}/18-phone-preview.png")

    # --- удаление проекта: чаты остаются, но без проекта
    pg.click(".nav [data-go=projects]")
    pg.click(f"[data-open-project='{pid}']")
    pg.click(f"[data-del-project='{pid}']")
    pg.click(f"[data-del-project='{pid}']")
    pg.wait_for_selector("[data-new-project]")
    chats = jget(BASE + "/api/chats", token=True)
    ok("проект удалён, чаты остались без проекта", not jget(BASE + "/api/projects", token=True) and chats and all(not c.get("project") for c in chats))
    b.close()

ok("ошибок в консоли нет", not errors, str(errors))
print("ИТОГ:", "OK" if all(c[1] for c in checks) else "FAIL")
