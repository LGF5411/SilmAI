"""Локальный сервер, с которым говорит окно программы (только 127.0.0.1, с токеном)."""
import base64
import json
import logging
import os
import queue
import re
import secrets
import shutil
import subprocess
import threading
import time
import uuid
import webbrowser

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.serving import make_server

from . import APP_NAME, REPO, __version__, cutout, images, ollama, paths, render, settings, storage, tasks, trainer

log = logging.getLogger("silm.server")
TOKEN = secrets.token_urlsafe(18)
WINDOW = None            # окно pywebview, когда программа открыта в окне
LAST_PING = [time.time()]
gpu_lock = threading.Lock()  # видеокарта одна: модели работают по очереди
IMAGE_CANCEL = threading.Event()
CYRILLIC = re.compile(r"[А-Яа-яЁёІіЇїЄєҐґ]")
CODE_BLOCK = re.compile(r"```[\w-]*\n.*?(```|$)", re.S)
VIEWPORT = '<meta name="viewport" content="width=device-width, initial-scale=1">'

app = Flask(__name__, static_folder=None)


@app.before_request
def guard():
    if request.path.startswith("/api/") and request.headers.get("X-Silm-Token") != TOKEN:
        return jsonify(error="forbidden"), 403
    return None


@app.after_request
def no_cache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


def safe(name):
    if not re.fullmatch(r"[\w.-]+", name or "") or name.startswith("."):
        raise ValueError("bad name")
    return name


def new_name(ext="png"):
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.{ext}"


def line(**kw):
    return json.dumps(kw, ensure_ascii=False) + "\n"


def stream(gen):
    return Response(gen, mimetype="application/x-ndjson", headers={"X-Accel-Buffering": "no"})


def training():
    """Идущее обучение стиля (держит видеокарту до часа и дольше) или None."""
    return next((t for t in tasks.listing() if t["kind"] == "train" and t["state"] == "running"), None)


def training_text():
    t = training()
    left = f" ({t['message']})" if t and t.get("message", "").startswith("Шаг") else ""
    return (f"Идёт обучение стиля{left} — видеокарта занята. Дождитесь конца или остановите обучение "
            "на странице «Модели».")


def acquire_gpu(what):
    """Генератор статусов: ждёт видеокарту, если она занята."""
    if gpu_lock.acquire(blocking=False):
        return
    yield line(t="status", d=f"Жду, пока освободится видеокарта ({what})…")
    gpu_lock.acquire()


# ---------- страница и файлы ----------

@app.get("/")
def index():
    return send_from_directory(paths.resource("static"), "index.html")


@app.get("/files/<name>")
def files(name):
    return send_from_directory(paths.FILES, safe(name))


@app.get("/static/<path:p>")
def static_files(p):
    return send_from_directory(paths.resource("static"), p, max_age=86400)


@app.post("/api/ping")
def ping():
    LAST_PING[0] = time.time()
    return jsonify(ok=True)


# ---------- состояние и настройки ----------

def dataset_count():
    try:
        with open(paths.DATASET / "designer.jsonl", encoding="utf-8") as f:
            return sum(1 for ln in f if ln.strip())
    except OSError:
        return 0


@app.get("/api/state")
def state():
    ver = ollama.version()
    return jsonify(
        name=APP_NAME, version=__version__, repo=REPO, desktop=WINDOW is not None,
        ollama={"installed": bool(ver or ollama.exe()), "running": bool(ver), "version": ver,
                "models": ollama.models() if ver else [], "recommended": ollama.RECOMMENDED},
        images={"engine": images.engine_status(), "models": images.models(), "ratios": list(images.RATIOS)},
        cutout=cutout.status(), upscaler=images.upscaler_status(), trainer=trainer.status(),
        settings=settings.load(), tasks=tasks.listing(), dataset=dataset_count(),
        home=str(paths.HOME), browser=(render.find_browser() or "").__str__(),
    )


@app.delete("/api/styles/<name>")
def api_style_delete(name):
    """Удалить свой стиль: LoRA, набор фото, задание и точки сохранения обучения."""
    if training() and (training().get("spec") or {}).get("name") == name:
        return jsonify(error="Этот стиль сейчас обучается — сначала остановите обучение"), 409
    try:
        trainer.delete_style(name)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    cfg = settings.load()
    if cfg.get("image_style") == name:
        settings.update({"image_style": ""})
    return jsonify(ok=True, styles=trainer.styles())


@app.post("/api/settings")
def save_settings():
    return jsonify(settings.update(request.json or {}))


@app.get("/api/prompts")
def get_prompts():
    return jsonify(settings.prompts())


@app.post("/api/prompts")
def save_prompts():
    for name, text in (request.json or {}).items():
        settings.set_prompt(name, text)
    return jsonify(settings.prompts())


@app.post("/api/ollama/start")
def ollama_start():
    threading.Thread(target=ollama.ensure_running, daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/ollama/delete")
def ollama_delete():
    try:
        ollama.delete(request.json["name"])
    except Exception as e:  # noqa: BLE001
        return jsonify(error=str(e)), 400
    return jsonify(ok=True)


# ---------- фоновые задачи ----------

def moving():
    return any(t["kind"] == "move" and t["state"] == "running" for t in tasks.listing())


DL_KINDS = {"pull", "engine", "upscaler", "cutout", "image_model", "trainer"}


def _left(f, size):
    """Сколько ещё скачать в файл f при полном размере size (учитывая готовый файл и .part)."""
    if f.exists():
        return 0
    part = f.with_name(f.name + ".part")
    return max(0, size - (part.stat().st_size if part.exists() else 0))


def need_bytes(body):
    """Сколько места нужно скачиванию (0 — неизвестно или уже скачано)."""
    kind = body.get("kind")
    if kind == "image_model" and body.get("id") in images.CATALOG:
        m = images.CATALOG[body["id"]]
        d = images._model_dir(body["id"])
        have = 0
        for name, _url in m["files"]:
            f = d / name
            part = f.with_name(name + ".part")
            have += f.stat().st_size if f.exists() else part.stat().st_size if part.exists() else 0
        return max(0, m["size"] - have)
    if kind == "engine":
        return images.ENGINE_SIZE + 1_400_000_000  # архив + распакованный движок
    if kind == "cutout":
        return _left(cutout.model_path(), cutout.MODEL["size"])
    if kind == "upscaler":
        return _left(paths.UPSCALE / images.UPSCALER["file"], images.UPSCALER["size"])
    if kind in ("trainer", "train"):
        return trainer.need_bytes(kind)
    return 0


def _pull(name):
    def run(task):
        task.progress(0, 0, "Запускаю Ollama")
        if not ollama.ensure_running():
            raise RuntimeError("Ollama не запущена — установите её с ollama.com")
        try:
            ollama.pull(name, task)
        except RuntimeError as e:
            if tasks.no_space(e):
                drive = tasks.drive_label(storage.drive_of(storage.ollama_models_dir()))
                raise tasks.NoSpace(f"На диске {drive} закончилось место для моделей Дизайнера.") from e
            raise
    return run


def start_task(body, from_move=False):
    """Запустить фоновую задачу по описанию body → (ответ, http-код)."""
    kind = body.get("kind")
    if moving() and not from_move:
        return {"error": "Идёт перенос моделей — дождитесь его"}, 409
    if kind == "move_models":
        return start_move(body)
    if kind == "train":
        return start_train(body)
    if kind not in DL_KINDS:
        return {"error": "Неизвестная задача"}, 400
    if kind == "pull" and not re.fullmatch(r"[\w.:/-]{1,120}", body.get("name", "")):
        return {"error": "Неверное имя модели"}, 400
    if kind == "image_model" and body.get("id", "") not in images.CATALOG:
        return {"error": "Неизвестная модель"}, 400
    short = storage.short_of_space(need_bytes(body))
    if short:
        return short, 409
    spec = {k: body[k] for k in ("kind", "id", "name") if k in body}
    if kind == "pull":
        t = tasks.start("pull", f"pull:{body['name']}", body["name"], _pull(body["name"]), spec)
    elif kind == "engine":
        t = tasks.start("engine", "engine", "Движок картинок", images.install_engine, spec)
    elif kind == "upscaler":
        t = tasks.start("upscaler", "upscaler", "Увеличение картинок", images.install_upscaler, spec)
    elif kind == "cutout":
        t = tasks.start("cutout", "cutout", "Удаление фона", cutout.install, spec)
    elif kind == "trainer":
        t = tasks.start("trainer", "trainer", "Обучение стиля (AI Toolkit)", trainer.install, spec)
    else:
        mid = body["id"]
        t = tasks.start("image_model", f"image:{mid}", images.CATALOG[mid]["title"],
                        lambda task: images.download_model(mid, task), spec)
    return t.public(), 200


def start_train(body):
    """Обучить свой стиль на папке фото (одно обучение за раз)."""
    if training():
        return {"error": "Обучение уже идёт — дождитесь его или остановите"}, 409
    if not trainer.status()["installed"]:
        return {"error": "Сначала установите обучение на странице «Модели»", "code": "trainer"}, 409
    title = (body.get("title") or "").strip()[:60]
    if not title:
        return {"error": "Назовите стиль"}, 400
    name = trainer.slug(title)
    if trainer.style(name) and not body.get("again"):
        return {"error": f"Стиль «{title}» уже есть — выберите другое название или удалите старый"}, 409
    try:
        photos = trainer.photos_in(body.get("folder") or "")
    except RuntimeError as e:
        return {"error": str(e)}, 400
    short = storage.short_of_space(need_bytes({"kind": "train"}))
    if short:
        return short, 409
    spec = {"kind": "train", "title": title, "name": name, "folder": str(body["folder"]),
            "length": body.get("length") if body.get("length") in trainer.LENGTHS else "normal"}
    t = tasks.start("train", "train", f"Обучение стиля «{title}» · {len(photos)} фото",
                    lambda task: trainer.train(task, spec, gpu_lock, settings.load()["designer_model"]), spec)
    return t.public(), 200


def start_move(body):
    """Перенос моделей на другой диск. Идущие скачивания останавливаются и после переноса продолжаются там;
    then — скачивания, ради которых выбирали диск."""
    target = (body.get("path") or "").strip()
    if training():
        return {"error": "Идёт обучение стиля — дождитесь его или остановите, потом переносите"}, 409
    why = storage.busy_reason(gpu_lock.locked())
    if why:
        return {"error": why}, 409
    if not target:
        return {"error": "Не выбрана папка"}, 400
    then = body.get("then") or []
    then = [s for s in (then if isinstance(then, list) else [then]) if isinstance(s, dict) and s.get("kind") in DL_KINDS]
    paused = tasks.pause(DL_KINDS)
    resume, seen = [], set()
    for spec in [s for _, s in paused] + then:
        key = json.dumps(spec, sort_keys=True) if spec else None
        if key and key not in seen:
            seen.add(key)
            resume.append(spec)

    def run(task):
        if paused:
            task.progress(0, 0, "Останавливаю скачивания")
            tasks.wait_stopped([i for i, _ in paused])
        storage.move(task, target, bool(body.get("ollama", True)))
        for spec in resume:
            res, _code = start_task(spec, from_move=True)
            if res.get("error"):
                log.warning("После переноса не запустилось %s: %s", spec, res["error"])

    drive = tasks.drive_label(storage.drive_of(storage.target_for(target)))
    t = tasks.start("move", "move", f"Перенос моделей на {drive}", run)
    return t.public(), 200


@app.post("/api/tasks/start")
def task_start():
    res, code = start_task(request.json or {})
    return jsonify(res), code


@app.post("/api/tasks/<tid>/cancel")
def task_cancel(tid):
    return jsonify(ok=tasks.cancel(tid))


# ---------- открыть папку или ссылку ----------

FOLDERS = {"home": lambda: paths.HOME, "models": lambda: paths.IMAGE_MODELS, "dataset": lambda: paths.DATASET,
           "engine": lambda: paths.ENGINE, "log": lambda: paths.HOME}


def open_path(p):
    p.mkdir(parents=True, exist_ok=True)
    if paths.WINDOWS:
        os.startfile(str(p))  # noqa: S606
    else:
        try:
            subprocess.Popen(["xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


@app.post("/api/open")
def open_thing():
    body = request.json or {}
    if body.get("url"):
        url = str(body["url"])
        if not url.startswith("https://"):
            return jsonify(error="Только https"), 400
        webbrowser.open(url)
    elif body.get("folder") in FOLDERS:
        open_path(FOLDERS[body["folder"]]())
    else:
        return jsonify(error="Нечего открыть"), 400
    return jsonify(ok=True)


@app.post("/api/save-as")
def save_as():
    """Сохранить файл через окно «Сохранить как» (в программе)."""
    body = request.json or {}
    if WINDOW is None:
        return jsonify(error="Только в окне программы"), 400
    import webview
    is_html = "html" in body
    filename = "design.html" if is_html else safe(body.get("name", ""))
    kind = getattr(getattr(webview, "FileDialog", None), "SAVE", None) or webview.SAVE_DIALOG
    types = ("HTML (*.html)",) if is_html else ("WebM (*.webm)",) if filename.endswith(".webm") else ("PNG (*.png)",)
    target = WINDOW.create_file_dialog(kind, save_filename=filename, file_types=types)
    if isinstance(target, (list, tuple)):
        target = target[0] if target else None
    if not target:
        return jsonify(saved=None)
    if is_html:
        with open(target, "w", encoding="utf-8") as f:
            f.write(body["html"])
    else:
        shutil.copyfile(paths.FILES / filename, target)
    return jsonify(saved=str(target))


# ---------- вложения и снимки ----------

@app.get("/api/storage")
def api_storage():
    return jsonify(storage.status(fresh=request.args.get("fresh") == "1"))


@app.post("/api/storage/keep")
def api_storage_keep():
    """«Оставить модели здесь» — больше не спрашивать, куда скачивать."""
    storage.keep()
    return jsonify(storage.status(fresh=True))


@app.post("/api/pick-folder")
def pick_folder():
    """Окно выбора папки (в программе); в браузере путь вписывают руками."""
    if WINDOW is None:
        return jsonify(error="Только в окне программы"), 400
    import webview
    kind = getattr(getattr(webview, "FileDialog", None), "FOLDER", None) or webview.FOLDER_DIALOG
    try:
        picked = WINDOW.create_file_dialog(kind)
    except Exception as e:  # noqa: BLE001 — окно выбора не открылось: путь можно вписать руками
        log.exception("Окно выбора папки не открылось")
        return jsonify(error=f"Окно выбора папки не открылось: {e}", manual=True)
    if isinstance(picked, (list, tuple)):
        picked = picked[0] if picked else None
    if not picked:
        return jsonify(path=None, picked=None)
    return jsonify(path=str(picked), picked=str(picked), target=str(storage.target_for(picked)))


@app.post("/api/storage/target")
def storage_target():
    """Во что превратится выбранный путь (D:\\ → D:\\SilmAI) и сколько там свободно."""
    raw = ((request.json or {}).get("path") or "").strip()
    if not raw:
        return jsonify(error="Пустой путь"), 400
    t = storage.target_for(raw)
    if not t.is_absolute():
        return jsonify(error="Нужен полный путь, например D:\\SilmAI"), 400
    return jsonify(target=str(t), free=storage._free(t), drive=storage.drive_of(t))


@app.post("/api/upload")
def upload():
    data = (request.json or {}).get("data", "")
    head, _, body = data.partition(",")
    ext = "jpg" if "jpeg" in head else "webp" if "webp" in head else "png"
    name = new_name(ext)
    (paths.FILES / name).write_bytes(base64.b64decode(body))
    return jsonify(name=name)


@app.post("/api/render")
def api_render():
    body = request.json or {}
    mobile = bool(body.get("mobile"))
    width = 390 if mobile else int(body.get("width") or 1440)
    html = body.get("html", "")
    if mobile and "name=\"viewport\"" not in html and "name='viewport'" not in html:
        html = re.sub(r"(<head[^>]*>)", r"\1" + VIEWPORT, html, count=1, flags=re.I) if re.search(r"<head", html, re.I) \
            else VIEWPORT + html
    name = new_name("png")
    try:
        info = render.screenshot(html, paths.FILES / name, width, mobile)
    except Exception as e:  # noqa: BLE001
        log.exception("Снимок не получился")
        return jsonify(error=str(e)), 500
    return jsonify(name=name, **info)


# ---------- Дизайнер ----------

# ---------- проекты и навыки ----------

def _read_dir(d):
    items = []
    for f in d.glob("*.json"):
        try:
            items.append(json.loads(f.read_text("utf-8")))
        except (OSError, ValueError):
            continue
    return items


def _write(d, obj):
    path = d / f"{safe(obj['id'])}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)
    return obj


def _load(d, oid):
    if not oid:
        return None
    try:
        return json.loads((d / f"{safe(oid)}.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None


def system_prompt(project_id=None, skill_ids=None):
    """Правила Дизайнера + правила проекта + навыки, включённые в этом чате."""
    text = settings.prompt("designer")
    p = _load(paths.PROJECTS, project_id)
    if p and (p.get("brief") or "").strip():
        text += f"\n\nПРОЕКТ «{p['name']}»\nПравила проекта — они важнее общих, если противоречат:\n{p['brief'].strip()}"
    for sid in skill_ids or []:
        s = _load(paths.SKILLS, sid)
        if s and (s.get("text") or "").strip():
            text += f"\n\nНАВЫК «{s['name']}»\n{s['text'].strip()}"
    return text


def _new(kind, body):
    now = time.time()
    if kind == "project":
        return {"id": uuid.uuid4().hex[:10], "name": (body.get("name") or "Новый проект").strip()[:80],
                "brief": body.get("brief") or "", "created": now, "updated": now}
    return {"id": uuid.uuid4().hex[:10], "name": (body.get("name") or "Новый навык").strip()[:80],
            "text": body.get("text") or "", "default": bool(body.get("default")), "created": now, "updated": now}


@app.get("/api/projects")
def projects_list():
    return jsonify(sorted(_read_dir(paths.PROJECTS), key=lambda p: -p.get("updated", 0)))


@app.post("/api/projects")
def project_create():
    return jsonify(_write(paths.PROJECTS, _new("project", request.json or {})))


@app.route("/api/projects/<pid>", methods=["PUT", "DELETE"])
def project_item(pid):
    p = _load(paths.PROJECTS, pid)
    if not p:
        return jsonify(error="Проект не найден"), 404
    if request.method == "DELETE":
        (paths.PROJECTS / f"{safe(pid)}.json").unlink(missing_ok=True)
        for f in paths.CHATS.glob("*.json"):  # чаты остаются, только без проекта
            try:
                c = json.loads(f.read_text("utf-8"))
                if c.get("project") == pid:
                    c["project"] = None
                    f.write_text(json.dumps(c, ensure_ascii=False), "utf-8")
            except (OSError, ValueError):
                continue
        return jsonify(ok=True)
    body = request.json or {}
    if "name" in body:
        p["name"] = (body["name"] or "Без названия").strip()[:80] or "Без названия"
    if "brief" in body:
        p["brief"] = body["brief"] or ""
    p["updated"] = time.time()
    return jsonify(_write(paths.PROJECTS, p))


@app.get("/api/skills")
def skills_list():
    return jsonify(sorted(_read_dir(paths.SKILLS), key=lambda s: s.get("created", 0)))


@app.post("/api/skills")
def skill_create():
    return jsonify(_write(paths.SKILLS, _new("skill", request.json or {})))


@app.route("/api/skills/<sid>", methods=["PUT", "DELETE"])
def skill_item(sid):
    s = _load(paths.SKILLS, sid)
    if not s:
        return jsonify(error="Навык не найден"), 404
    if request.method == "DELETE":
        (paths.SKILLS / f"{safe(sid)}.json").unlink(missing_ok=True)
        return jsonify(ok=True)
    body = request.json or {}
    for k in ("name", "text"):
        if k in body:
            s[k] = (body[k] or "").strip()[:80] if k == "name" else (body[k] or "")
    if "default" in body:
        s["default"] = bool(body["default"])
    s["name"] = s["name"] or "Без названия"
    s["updated"] = time.time()
    return jsonify(_write(paths.SKILLS, s))


def build_messages(history, project_id=None, skill_ids=None):
    """История для модели: старый HTML и старые скриншоты убираем, чтобы не переполнять память."""
    msgs = [m for m in history if m.get("kind") != "image" and (m.get("content") or m.get("images"))]
    last_ai = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
    with_images = [i for i, m in enumerate(msgs) if m.get("images")][-2:]
    out = [{"role": "system", "content": system_prompt(project_id, skill_ids)}]
    for i, m in enumerate(msgs):
        text = m.get("content", "")
        if m["role"] == "assistant" and i != last_ai:
            text = CODE_BLOCK.sub(lambda x: x.group(0) if len(x.group(0)) < 1500 else "[старая версия кода опущена]", text)
        item = {"role": m["role"], "content": text}
        if i in with_images:
            item["images"] = [base64.b64encode((paths.FILES / safe(n)).read_bytes()).decode() for n in m["images"]]
        out.append(item)
    return out


def model_info(name):
    return next((m for m in ollama.models() if m["name"] == name), None)


@app.post("/api/chat")
def chat():
    body = request.json or {}
    model = body.get("model", "")
    try:
        messages = build_messages(body.get("messages", []), body.get("project"), body.get("skills"))
    except (OSError, ValueError) as e:
        return jsonify(error=f"Не удалось прочитать вложение: {e}"), 400
    cfg = settings.load()

    def gen():
        if moving():
            yield line(t="error", d="Идёт перенос моделей на другой диск — дождитесь его")
            return
        if training():
            yield line(t="error", d=training_text())
            return
        if not ollama.version():
            yield line(t="status", d="Запускаю Ollama…")
            if not ollama.ensure_running():
                yield line(t="error", d="Ollama не найдена. Установите её с ollama.com — дальше Silm запустит её сама.")
                return
        info = model_info(model)
        if not info:
            yield line(t="error", d=f"Модели {model} нет в Ollama — скачайте её в настройках.")
            return
        if any(m.get("images") for m in messages) and not info["vision"]:
            yield line(t="status", d="Эта модель не видит картинки — она ответит только на текст.")
            for m in messages:
                m.pop("images", None)
        yield from acquire_gpu("рисуется картинка")
        try:
            yield line(t="status", d="Загружаю модель…")
            think = cfg["think"] if info["thinking"] else None
            r = ollama.chat(model, messages, think=think, num_ctx=cfg["context_tokens"])
            if not r.ok:
                yield line(t="error", d=f"Ollama: {ollama._error_text(r)}")
                return
            with r:
                for raw in r.iter_lines():
                    if not raw:
                        continue
                    part = json.loads(raw)
                    if part.get("error"):
                        yield line(t="error", d=f"Ollama: {part['error']}")
                        return
                    msg = part.get("message") or {}
                    if msg.get("thinking"):
                        yield line(t="think", d=msg["thinking"])
                    if msg.get("content"):
                        yield line(t="text", d=msg["content"])
                    if part.get("done"):
                        break
            yield line(t="done")
        except Exception as e:  # noqa: BLE001
            log.exception("Чат оборвался")
            yield line(t="error", d=f"Связь с Ollama прервалась: {e}")
        finally:
            gpu_lock.release()

    return stream(gen())


# ---------- Картинки ----------

FOLLOW_UP = """

The user is continuing work on an earlier picture. You get the previous request, the previous prompt and a new message.
If the new message corrects or refines the earlier picture (moves, removes, replaces or adds something, changes colour, light, background or style), write the FULL updated prompt for the whole picture with that correction applied, keeping everything else.
If the new message clearly asks for a different, unrelated picture, ignore the previous one."""
EDIT = """You turn a request to change an existing picture into one instruction for an image editing model.
Write in English only: short imperative sentences that say exactly what to change — remove, add, replace, move, recolour, change the light or the background. At most 50 words.
Be literal and keep every concrete detail of the request. Then add what must stay the same, for example: "Keep the phone, its shape, colour and position unchanged."
The result must still look like a real photograph that matches the light of the original: never ask for 8k, HDR, cinematic, hyper-realistic, render or 3D.
You may get the previous request and the description of the picture as context: use them only to understand what is in the picture.
Answer with the instruction only: no quotes, no explanations, no line breaks."""
SCENE = """

IMPORTANT — the main object comes from the user's own photo and is added to the picture afterwards, together with the thing it stands on.
Describe ONLY the place as one normal, continuous, full-frame photograph: landscape, ground, sky, light, colours, mood. Never mention the object itself or any similar object (no phone, product, device, bottle, jar or box), no people holding things, no frames or screens.
Do NOT describe the thing the object stands on (stump, table, rock, shelf…). Do NOT write about empty space, copy space, thirds of the frame, blurred or uncluttered areas, or where anything will be placed — the image model would draw a blank panel.
After the description add one more line that starts with "SURFACE:" and names, in English and in at most 14 words, what the object stands on, taken from the request ("на пеньке" → "SURFACE: a weathered mossy tree stump with a flat top"). If the request names nothing, choose what is natural for the place (forest floor with moss, a wooden table, wet sand…)."""


# «Вписывание» предмета в сцену: второй проход движка по готовой вставке — только зона под предметом и вокруг него
# (маска); движок дорисовывает опору (пень, стол), на которой предмет стоит, тень и свет. Сам предмет не трогается.
BLEND = ("A photograph of {surface}, seen from the side at eye level, something stands firmly on top of it "
         "and casts a soft natural contact shadow, matching light. Around it: {scene}")
BLEND_STRENGTH = 0.9
# Если стоит SilmAI Editor — опору под предметом рисует он: понимает «поставь под предмет пень», а не гадает по маске.
BLEND_EDIT = ("Add {surface} directly under the product in the picture so that the product stands on top of it. "
              "Add a soft natural contact shadow under the product and match the light. The new surface belongs to the scene: "
              "same focus, colours and ground as around it. Do not move, resize, rotate, cover or change the product. "
              "Keep the rest of the picture unchanged. It must look like one real photograph.")
# Фразы про «пустое место», из-за которых модель рисует отдельную размытую полосу вместо сцены
EMPTY_SPACE = re.compile(r"(?i)[^.;,]*\b(empty space|copy space|negative space|kept open|uncluttered|third of the (?:frame|picture|image)|"
                         r"for (?:a|the) (?:subject|object|product)|room for)\b[^.;,]*")
SURFACE = re.compile(r"(?im)^\s*\**SURFACE\**\s*:\s*(.+?)\s*$")


def keep_debug(src, name):
    """Промежуточные файлы последнего «вписывания» — в папке данных debug\\, чтобы видеть, что сделал движок."""
    try:
        d = paths.HOME / "debug"
        d.mkdir(exist_ok=True)
        shutil.copyfile(src, d / name)
    except OSError:
        pass


def split_surface(text):
    """Ответ Дизайнера для сцены → (описание фона, на чём стоит предмет)."""
    m = SURFACE.search(text or "")
    surface = m.group(1).strip(' ."*')[:140] if m else ""
    scene = " ".join(EMPTY_SPACE.sub(" ", SURFACE.sub("", text or "")).split())
    scene = re.sub(r"\s*([,.;])(?:\s*[,.;])+", r"\1", scene).strip(" ,;")
    return scene, surface or "the natural ground of this place"


# Слова, от которых фото превращается в рендер: Дизайнер иногда пишет их вопреки правилам — убираем сами,
# если человек не просил 3D, иллюстрацию или другой не фото-стиль.
STYLE_ASKED = re.compile(r"3\s*[dд]\b|рендер|визуализац|иллюстрац|рисун[ок]|мульт|аниме|акварел|маслом|эскиз|скетч|вектор|изометр|пиксель-арт|"
                         r"cartoon|illustrat|\brender|anime|drawing|painting|sketch|vector|low[- ]?poly|isometric|pixel art", re.I)
RENDER_WORDS = [
    (r"\b(?:realistic\s+)?3d\s+(?:architectural\s+)?(?:visuali[sz]ation|render(?:ing)?|model(?:ing)?|image|scene)\b", "photograph"),
    (r"\barchitectural\s+(?:visuali[sz]ation|render(?:ing)?|projection)\b", "architectural photograph"),
    (r"\b(?:octane|unreal engine|v-?ray|corona|blender)(?:\s+render(?:ing)?)?\b", ""),
    (r"\b(?:cgi|cg)\b", ""),
    (r"\b(?:ultra|hyper)[- ]?(?:realistic|realism|detailed|real)\b", ""),
    (r"\bphoto[- ]?realis(?:tic|m)(?:\s+style)?\b", ""),
    (r"\b(?:4|8|16)\s?k(?:\s+(?:resolution|uhd|quality))?\b", ""),
    (r"\b(?:uhd|hdr)\b", ""),
    (r"\b(?:masterpiece|best quality|high[- ]quality|highly detailed|ultra detailed|intricate details|award[- ]winning|stunning|breathtaking|epic)\b", ""),
    (r"\bcinematic\s+light(?:ing)?\b", "natural light"),
    (r"\bcinematic(?:\s+(?:atmosphere|look|shot|composition|mood|style))?\b", ""),
]


def photo_prompt(text, request="", edit=False):
    """Убрать «рендерные» слова; обычное описание (не правку) начать как фотографию."""
    if not text or STYLE_ASKED.search(request or ""):
        return text
    s = text
    for pat, rep in RENDER_WORDS:
        s = re.sub(pat, rep, s, flags=re.I)
    s = re.sub(r"\b(photograph(?:y)?)(?:\s+\1)+\b", r"\1", s, flags=re.I)
    s = re.sub(r"\s+([,.;])", r"\1", s)
    for _ in range(3):
        s = re.sub(r"([,;])\s*[,;]", r"\1", s)
        s = re.sub(r",\s*\.", ".", s)
    s = re.sub(r"\b(?:a|an|the|and|with)\s*(?=[,.;]|$)", "", s, flags=re.I)
    s = re.sub(r"\s{2,}", " ", s).strip(" ,;")
    if not edit and not re.search(r"\bphoto", s, re.I):
        s = "A real photograph. " + s
    return s or text


SIDE = [("right", re.compile(r"справа|правой|праворуч|\bright\b", re.I)), ("left", re.compile(r"слева|левой|ліворуч|\bleft\b", re.I))]


def side_of(text):
    """«…справа на пеньке…» → right: предмет ставится в ту треть кадра."""
    return next((name for name, rx in SIDE if rx.search(text or "")), None)


def placed(text, side):
    return text.replace("in the centre of the picture", f"in the {side} third of the picture").replace(
        "in the centre of the frame", f"in the {side} third of the frame") if side else text


TASTE = paths.HOME / "taste.json"
LIKED = paths.HOME / "liked"


def taste_load():
    try:
        data = json.loads(TASTE.read_text("utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def taste_hint(scene=False):
    """Память вкуса: описания картинок, которым Андрий поставил «Нравится», — образцы для Дизайнера."""
    liked = [t for t in taste_load() if t.get("like") and t.get("prompt") and bool(t.get("scene")) == bool(scene)][-4:]
    if not liked:
        return ""
    lines = "\n".join("- " + SURFACE.sub("", t["prompt"]).strip()[:320] for t in liked)
    return ("\n\nThe user marked pictures made from these descriptions as good. Learn their taste from them — kind of light, "
            "composition, amount of detail, colours — and write in the same spirit when it fits the new request. "
            "Do not copy their subjects:\n" + lines)


@app.post("/api/image/rate")
def api_image_rate():
    """«Нравится» / «Не то» под картинкой: запись в taste.json; понравившиеся копируются в liked\\ — материал для обучения."""
    body = request.json or {}
    try:
        name = safe(body.get("name") or "")
    except ValueError:
        return jsonify(error="нет файла"), 400
    like = body.get("like")  # True / False / None — снять оценку
    data = [t for t in taste_load() if t.get("name") != name]
    LIKED.mkdir(exist_ok=True)
    if like is None:
        (LIKED / name).unlink(missing_ok=True)
    else:
        data.append({"name": name, "like": bool(like), "prompt": str(body.get("prompt") or "")[:1200],
                     "request": str(body.get("request") or "")[:600], "scene": bool(body.get("scene")), "at": int(time.time())})
        src = paths.FILES / name
        if like and src.exists():
            shutil.copyfile(src, LIKED / name)
            (LIKED / name).with_suffix(".txt").write_text(str(body.get("prompt") or ""), "utf-8")
        else:
            (LIKED / name).unlink(missing_ok=True)
            (LIKED / name).with_suffix(".txt").unlink(missing_ok=True)
    tmp = TASTE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data[-400:], ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(TASTE)
    return jsonify(ok=True, liked=sum(1 for t in data if t.get("like")))


def translate(text, cfg, prev=None, scene=False, edit=False):
    """Описание для модели картинок через Дизайнера (перевод, правка прошлой картинки, фон для предмета в сцене)."""
    names = [m["name"] for m in ollama.models()]
    model = cfg["designer_model"] if cfg["designer_model"] in names else (names[0] if names else None)
    if not model:
        raise RuntimeError("нет языковой модели")
    info = model_info(model)
    system = EDIT if edit else settings.prompt("image") + (FOLLOW_UP if prev else "") + (placed(SCENE, side_of(text)) if scene else "") + taste_hint(scene)
    if prev and edit:
        text = f"The picture shows: {prev.get('prompt') or prev.get('request') or '—'}\nRequest: {text}"
    elif prev:
        text = (f"Previous request: {prev.get('request') or '—'}\nPrevious prompt: {prev.get('prompt') or '—'}\n"
                f"New message: {text}")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    r = ollama.chat(model, msgs, think=False if info and info["thinking"] else None, keep_alive=0,
                    stream=False, timeout=180, num_ctx=4096)
    if not r.ok:
        raise RuntimeError(ollama._error_text(r))
    out = ((r.json().get("message") or {}).get("content") or "").strip().strip('"').strip()
    out = re.sub(r"(?is)^.*?</think>", "", out).strip()
    if not out:
        raise RuntimeError("пустой ответ")
    if scene:
        return out[:1100]
    return out.splitlines()[0][:900] if len(out) > 900 else out


@app.post("/api/image")
def api_image():
    body = request.json or {}
    prompt = (body.get("prompt") or "").strip()
    ratio = body.get("ratio", "1:1")
    cfg = settings.load()
    mid = body.get("model") or cfg["image_model"]
    seed = body.get("seed")
    want_cut = bool(body.get("cut")) or bool(cutout.WANTS_CUT.search(prompt))
    count = max(1, min(4, int(body.get("count") or 1)))
    target = None  # точный размер (баннер): рисуем около 1 Мп в тех же пропорциях, потом приводим
    try:
        if body.get("size"):
            tw, th = int(body["size"][0]), int(body["size"][1])
            if 64 <= tw <= 8192 and 64 <= th <= 8192:
                target = (tw, th)
    except (TypeError, ValueError, IndexError):
        target = None
    init = None
    if body.get("init"):
        try:
            init = paths.FILES / safe(body["init"])
            init = init if init.exists() else None
        except ValueError:
            init = None
    strength = body.get("strength") or "mid"
    scene = bool(body.get("scene")) and init is not None  # предмет с образца остаётся как есть, рисуется только фон
    prev = body.get("prev") if isinstance(body.get("prev"), dict) and (body["prev"].get("prompt") or body["prev"].get("request")) else None
    edit = None  # правка готовой картинки по словам (нужна модель правки)
    edit_need = False
    if body.get("edit"):
        try:
            edit = paths.FILES / safe(body["edit"])
            edit = edit if edit.exists() else None
        except ValueError:
            edit = None
        if edit is not None and not images.model_ready(images.EDITOR):
            edit, edit_need = None, True  # модели правки нет — перерисовываем по исправленному описанию
    if edit is not None:
        from PIL import Image as _Image
        with _Image.open(edit) as _im:
            target = _im.size
        mid, scene, init, want_cut, count = images.EDITOR, False, None, False, 1
    if scene:
        want_cut = False
    style = None  # свой стиль (LoRA) — только для SilmAI Turbo
    if mid == "zimage":
        style = trainer.style(body["style"] if isinstance(body.get("style"), str) else cfg.get("image_style", ""))
    lora = {"name": style["name"], "trigger": style["trigger"], "strength": min(1.0, max(0.2, float(cfg.get("style_strength") or trainer.STRENGTH)))} if style else None
    if scene:  # товар в сцене — всегда чистая модель: стиль делал сцену рисованной (Андрий 02.12)
        lora = None
    IMAGE_CANCEL.clear()

    def gen():
        if moving():
            yield line(t="error", d="Идёт перенос моделей на другой диск — дождитесь его")
            return
        if training():
            yield line(t="error", d=training_text())
            return
        if not images.engine_status()["installed"]:
            yield line(t="error", d="Движок картинок не установлен — откройте настройки и нажмите «Установить».")
            return
        if not images.model_ready(mid):
            yield line(t="error", d="Модель картинок не скачана — откройте настройки.")
            return
        final = prompt
        if body.get("prompt_en"):
            final = body["prompt_en"]
        elif edit is not None:
            yield line(t="status", d="Дизайнер формулирует правку…")
            try:
                if not ollama.ensure_running():
                    raise RuntimeError("Ollama не запущена")
                final = translate(prompt, cfg, prev, edit=True)
            except Exception as e:  # noqa: BLE001
                log.warning("Правка не переведена: %s", e)
        elif scene or prev or (cfg["translate"] and CYRILLIC.search(prompt)):
            yield line(t="status", d="Дизайнер уточняет, что менять…" if prev else "Дизайнер пишет описание фона…" if scene
                       else "Перевожу описание через Дизайнера…")
            try:
                if not ollama.ensure_running():
                    raise RuntimeError("Ollama не запущена")
                final = translate(prompt, cfg, prev, scene)
            except Exception as e:  # noqa: BLE001
                log.warning("Перевод не вышел: %s", e)
                yield line(t="status", d="Дизайнер не ответил — рисую по исходному описанию")
        obj = None
        if scene:
            if not cutout.status()["installed"]:
                yield line(t="error", d="Чтобы оставить ваш предмет как есть, нужна модель удаления фона — скачайте её на странице «Модели» (179 МБ).")
                return
            try:
                yield line(t="status", d="Вырезаю предмет с вашего снимка…")
                obj = paths.FILES / f"{init.stem}-cut.png"
                if not obj.exists():
                    cutout.cut(init, obj)
            except Exception as e:  # noqa: BLE001
                log.exception("Не вырезался предмет")
                yield line(t="error", d=f"Не получилось вырезать предмет: {e}")
                return
        surface = ""
        if scene:  # «SURFACE: …» — на чём стоит предмет; в описание фона не идёт, нужно второму проходу
            final, surface = split_surface(final)
        final = photo_prompt(final, prompt, edit=edit is not None)
        if want_cut and not ("plain" in final.lower() and "background" in final.lower()):
            final = final.rstrip(" .,") + ", isolated on a plain light grey seamless studio background"
        yield line(t="prompt", d=final)
        yield from acquire_gpu("отвечает Дизайнер")
        events = queue.Queue()
        result = {}
        worker = None
        name = new_name("png")
        try:
            yield line(t="status", d="Освобождаю видеопамять…")
            ollama.unload_all()
            yield line(t="status", d="Загружаю модель картинок…")

            def work():
                try:
                    info = images.generate(mid, final, ratio, paths.FILES / name, events.put, IMAGE_CANCEL, seed,
                                           negative=images.NEGATIVE if STYLE_ASKED.search(prompt) else images.PHOTO_NEGATIVE,
                                           size=images.gen_size(*target) if target else None, count=count,
                                           init=None if scene else init, strength=strength,
                                           refs=[edit] if edit is not None else (), lora=lora)
                    gen_wh = (info["width"], info["height"])
                    if target:
                        big = target[0] > info["width"] or target[1] > info["height"]
                        for i, fn in enumerate(info["files"]):
                            f = paths.FILES / fn
                            if big and images.upscaler_status()["installed"]:
                                events.put({"t": "status", "d": f"Увеличиваю до {target[0]}×{target[1]}…"})
                                up = paths.TMP / f"up-{fn}"
                                images.upscale(f, up)
                                images.fit_exact(up, f, *target)
                                up.unlink(missing_ok=True)
                            else:
                                images.fit_exact(f, f, *target)
                                info["soft"] = big  # растянуто без модели увеличения — чуть мягче
                        info["width"], info["height"] = target
                    if obj is not None:
                        events.put({"t": "status", "d": "Ставлю ваш предмет в сцену…"})
                        for i, fn in enumerate(info["files"]):
                            f, layer = paths.FILES / fn, paths.TMP / f"layer-{fn}"
                            cutout.place(obj, f, f, layer_path=layer, side=side_of(prompt))
                            if cfg.get("scene_blend", True):
                                try:
                                    events.put({"t": "status", "d": "Вписываю предмет: рисую под ним опору и тень…"})
                                    mask, harm = paths.TMP / f"mask-{fn}", paths.TMP / f"harm-{fn}"
                                    cutout.blend_mask(layer, mask, gen_wh)
                                    keep_debug(f, "1-vstavka.png")
                                    keep_debug(mask, "2-maska.png")
                                    if images.model_ready(images.EDITOR):
                                        from PIL import Image
                                        with Image.open(f) as im:
                                            fwh = im.size
                                        images.generate(images.EDITOR, BLEND_EDIT.format(surface=surface), ratio, harm, events.put,
                                                        IMAGE_CANCEL, info["seed"] + i, size=images.gen_size(*fwh), refs=[f])
                                        info["blend_by"] = "editor"
                                    else:
                                        images.generate(mid, BLEND.format(surface=surface, scene=final.rstrip(" .,")), ratio, harm,
                                                        events.put, IMAGE_CANCEL, info["seed"] + i, negative=images.PHOTO_NEGATIVE,
                                                        size=gen_wh, init=f, strength=BLEND_STRENGTH, mask=mask, lora=lora)
                                        info["blend_by"] = "turbo"
                                    keep_debug(harm, "3-prohod.png")
                                    cutout.blend(f, harm, layer, f, whole=info["blend_by"] == "editor")
                                    info["blended"] = True
                                    for t in (mask, harm):
                                        t.unlink(missing_ok=True)
                                except tasks.Cancelled:
                                    raise
                                except Exception as e:  # noqa: BLE001 — без вписывания остаётся обычная вставка
                                    log.exception("Вписывание не вышло")
                                    events.put({"t": "status", "d": f"Вписать не получилось ({str(e)[:80]}) — оставляю простую вставку"})
                            layer.unlink(missing_ok=True)
                        info["scene"] = True
                    if edit is not None:
                        info["edited"] = True
                    elif edit_need:
                        info["edit_need"] = True
                    result["info"] = info
                except tasks.Cancelled:
                    result["cancelled"] = True
                except Exception as e:  # noqa: BLE001
                    result["error"] = str(e)
                finally:
                    events.put(None)

            worker = threading.Thread(target=work, daemon=True, name="sd-generate")
            worker.start()
            while True:
                ev = events.get()
                if ev is None:
                    break
                yield line(**ev)
        except GeneratorExit:
            IMAGE_CANCEL.set()
            raise
        finally:
            if worker is not None:
                worker.join(15)  # не отдаём видеокарту, пока sd-cli не вышел
            gpu_lock.release()
        if result.get("cancelled"):
            yield line(t="error", d="Остановлено")
        elif result.get("error"):
            yield line(t="error", d=result["error"])
        else:
            extra = {}
            info = result["info"]
            files = info.pop("files")
            if want_cut and cutout.status()["installed"]:
                yield line(t="status", d="Убираю фон…")
                try:
                    extra["cuts"] = [cut_file(f)[0] for f in files]
                    extra["cut"] = extra["cuts"][0]
                except Exception as e:  # noqa: BLE001
                    log.exception("Удаление фона упало")
                    extra["cut_error"] = str(e)
            elif want_cut:
                extra["cut_need"] = True
            yield line(t="done", name=files[0], names=files, prompt=final + (f"\nSURFACE: {surface}" if scene and surface else ""),
                       **info, **extra)

    return stream(gen())


def cut_file(name):
    """Убрать фон у картинки из files/: рядом появляется <имя>-cut.png с прозрачным фоном."""
    src = paths.FILES / safe(name)
    if not src.exists():
        raise FileNotFoundError(name)
    dst = paths.FILES / f"{src.stem}-cut.png"
    info = cutout.cut(src, dst)
    return dst.name, info


@app.post("/api/cutout")
def api_cutout():
    name = (request.json or {}).get("name", "")
    if not cutout.status()["installed"]:
        return jsonify(error="Модель удаления фона не скачана", need="cutout"), 409
    try:
        cut, info = cut_file(name)
    except (ValueError, FileNotFoundError):
        return jsonify(error="Картинка не найдена"), 404
    except Exception as e:  # noqa: BLE001
        log.exception("Удаление фона упало")
        return jsonify(error=f"Не получилось убрать фон: {e}"), 500
    return jsonify(name=cut, **info)


MOTION = """You write one prompt for an image-to-video model. The first frame of the video is an existing picture.
You get what the picture shows and what the user wants to move. Write in English only, at most 60 words:
first what the picture shows in one short sentence, then the motion — what moves and how, and how the camera moves (slow push-in, gentle orbit, static camera).
Keep the motion simple, smooth and physically plausible. If the user gives no motion, use subtle natural motion and a slow camera push-in.
Answer with the prompt only: no quotes, no explanations, no line breaks."""


@app.post("/api/video")
def api_video():
    """«Оживить»: ролик из готовой картинки (первый кадр) и описания движения."""
    body = request.json or {}
    prompt = (body.get("prompt") or "").strip()
    quality = body.get("quality") if body.get("quality") in images.VIDEO_QUALITY else "draft"
    cfg = settings.load()
    seed = body.get("seed")
    try:
        src = paths.FILES / safe(body.get("name", ""))
    except ValueError:
        src = None
    IMAGE_CANCEL.clear()

    def gen():
        if moving():
            yield line(t="error", d="Идёт перенос моделей на другой диск — дождитесь его")
            return
        if training():
            yield line(t="error", d=training_text())
            return
        if src is None or not src.exists():
            yield line(t="error", d="Картинка не найдена")
            return
        if not images.engine_status()["installed"] or not images.model_ready(images.VIDEO):
            yield line(t="error", d="Модель видео не скачана — откройте «Модели».")
            return
        final = body.get("prompt_en") or ""
        if not final:
            yield line(t="status", d="Дизайнер описывает движение…")
            try:
                if not ollama.ensure_running():
                    raise RuntimeError("Ollama не запущена")
                names = [m["name"] for m in ollama.models()]
                model = cfg["designer_model"] if cfg["designer_model"] in names else names[0]
                info = model_info(model)
                user = f"The picture shows: {body.get('about') or 'the attached picture'}\nWhat should move: {prompt or '—'}"
                r = ollama.chat(model, [{"role": "system", "content": MOTION}, {"role": "user", "content": user}],
                                think=False if info and info["thinking"] else None, keep_alive=0, stream=False, timeout=180, num_ctx=4096)
                final = re.sub(r"(?is)^.*?</think>", "", ((r.json().get("message") or {}).get("content") or "")).strip().strip('"')
            except Exception as e:  # noqa: BLE001
                log.warning("Описание движения не вышло: %s", e)
            if not final:
                final = (body.get("about") or prompt or "the scene") + ", subtle natural motion, slow camera push-in"
        yield line(t="prompt", d=final)
        from PIL import Image
        with Image.open(src) as im:
            w, h = images.video_size(im.width, im.height, quality)
        frames, steps = images.VIDEO_QUALITY[quality][2:]
        extra = ["--video-frames", str(frames), "--fps", str(images.VIDEO_FPS)]
        if quality == "high":
            extra += ["--vae-tiling"]  # 720p: кадры проявляются по частям, иначе не хватит видеопамяти
        yield from acquire_gpu("отвечает Дизайнер")
        events = queue.Queue()
        result = {}
        worker = None
        name = new_name("webm")
        try:
            yield line(t="status", d="Освобождаю видеопамять…")
            ollama.unload_all()
            yield line(t="status", d="Загружаю модель видео…")

            def work():
                try:
                    result["info"] = images.generate(images.VIDEO, final, "1:1", paths.FILES / name, events.put, IMAGE_CANCEL, seed,
                                                     negative=images.VIDEO_NEGATIVE, size=(w, h), init=src, steps=steps, extra=extra)
                except tasks.Cancelled:
                    result["cancelled"] = True
                except Exception as e:  # noqa: BLE001
                    result["error"] = str(e)
                finally:
                    events.put(None)

            worker = threading.Thread(target=work, daemon=True, name="sd-video")
            worker.start()
            while True:
                ev = events.get()
                if ev is None:
                    break
                yield line(**ev)
        except GeneratorExit:
            IMAGE_CANCEL.set()
            raise
        finally:
            if worker is not None:
                worker.join(15)
            gpu_lock.release()
        if result.get("cancelled"):
            yield line(t="error", d="Остановлено")
        elif result.get("error"):
            yield line(t="error", d=result["error"])
        else:
            yield line(t="done", name=name, prompt=final, seed=result["info"]["seed"], width=w, height=h,
                       seconds=round(frames / images.VIDEO_FPS, 1), quality=quality)

    return stream(gen())


@app.post("/api/upscale")
def api_upscale():
    """Увеличить картинку ×2 или ×4 (Real-ESRGAN на видеокарте)."""
    body = request.json or {}
    factor = 4 if int(body.get("factor") or 2) == 4 else 2
    if not images.upscaler_status()["installed"]:
        return jsonify(error="Модель увеличения не скачана", need="upscaler"), 409
    try:
        src = paths.FILES / safe(body.get("name", ""))
    except ValueError:
        return jsonify(error="Картинка не найдена"), 404
    if not src.exists():
        return jsonify(error="Картинка не найдена"), 404
    if training():
        return jsonify(error=training_text()), 409
    if moving() or not gpu_lock.acquire(blocking=False):
        return jsonify(error="Видеокарта занята — дождитесь ответа или картинки"), 409
    try:
        from PIL import Image
        ollama.unload_all()
        with Image.open(src) as im:
            w, h = im.size
        if max(w, h) * factor > 8192:
            return jsonify(error="Картинка уже очень большая"), 400
        dst = paths.FILES / f"{src.stem}-x{factor}.png"
        up = paths.TMP / f"up-{src.name}"
        images.upscale(src, up)
        images.fit_exact(up, dst, w * factor, h * factor)
        up.unlink(missing_ok=True)
        return jsonify(name=dst.name, width=w * factor, height=h * factor)
    except Exception as e:  # noqa: BLE001
        log.exception("Увеличение упало")
        return jsonify(error=str(e)), 500
    finally:
        gpu_lock.release()


def _json_object(text):
    text = re.sub(r"(?is)^.*?</think>", "", text or "")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("нет JSON")
    return json.loads(m.group(0))


@app.post("/api/image/check")
def api_image_check():
    """Дизайнер смотрит на готовую картинку, сравнивает с запросом и предлагает исправленное описание."""
    body = request.json or {}
    try:
        src = paths.FILES / safe(body.get("name", ""))
    except ValueError:
        return jsonify(error="Картинка не найдена"), 404
    if not src.exists():
        return jsonify(error="Картинка не найдена"), 404
    cfg = settings.load()
    if not ollama.ensure_running():
        return jsonify(error="Ollama не запущена — она нужна, чтобы Дизайнер посмотрел на картинку"), 409
    vision = [m for m in ollama.models() if m["vision"]]
    model = next((m["name"] for m in vision if m["name"] == cfg["designer_model"]), vision[0]["name"] if vision else None)
    if not model:
        return jsonify(error="Нет модели Дизайнера со зрением — скачайте её на странице «Модели»"), 409
    if training():
        return jsonify(error=training_text()), 409
    if moving() or not gpu_lock.acquire(blocking=False):
        return jsonify(error="Видеокарта занята — дождитесь ответа или картинки"), 409
    try:
        from PIL import Image
        import io
        with Image.open(src) as im:  # Дизайнеру хватает 1024 px по длинной стороне
            im = im.convert("RGB")
            im.thumbnail((1024, 1024))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
        user = f"Запрос человека: {body.get('request') or '—'}\nОписание, по которому рисовала модель: {body.get('prompt') or '—'}"
        msgs = [{"role": "system", "content": settings.prompt("check")},
                {"role": "user", "content": user, "images": [base64.b64encode(buf.getvalue()).decode()]}]
        info = model_info(model)
        r = ollama.chat(model, msgs, think=False if info and info["thinking"] else None, keep_alive=0, stream=False,
                        timeout=240, num_ctx=8192)
        if not r.ok:
            return jsonify(error=ollama._error_text(r)), 502
        raw = ((r.json().get("message") or {}).get("content") or "").strip()
        try:
            data = _json_object(raw)
        except ValueError:
            return jsonify(error="Дизайнер ответил не по форме — попробуйте ещё раз", raw=raw[:400]), 502
        problems = [str(x).strip() for x in (data.get("problems") or []) if str(x).strip()][:6]
        fixed = photo_prompt(str(data.get("prompt") or "").strip(), body.get("request") or "")
        return jsonify(ok=bool(data.get("ok")) and not problems, problems=problems, prompt=fixed)
    except Exception as e:  # noqa: BLE001
        log.exception("Проверка картинки упала")
        return jsonify(error=str(e)), 500
    finally:
        gpu_lock.release()


@app.post("/api/image/cancel")
def image_cancel():
    IMAGE_CANCEL.set()
    return jsonify(ok=True)


# ---------- примеры для обучения ----------

@app.post("/api/dataset")
def dataset_add():
    body = request.json or {}
    answer = (body.get("answer") or "").strip()
    req = body.get("request") or {}
    if not answer:
        return jsonify(error="Пустой ответ"), 400
    paths.DATASET_IMAGES.mkdir(parents=True, exist_ok=True)
    imgs = []
    for n in req.get("images") or []:
        src = paths.FILES / safe(n)
        if src.exists():
            shutil.copyfile(src, paths.DATASET_IMAGES / src.name)
            imgs.append(f"images/{src.name}")
    user = {"role": "user", "content": req.get("text") or ""}
    if imgs:
        user["images"] = imgs
    rec = {"id": uuid.uuid4().hex[:10], "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": body.get("model"),
           "edited": bool(body.get("edited")),
           "project": body.get("project"), "skills": body.get("skills") or [],
           "messages": [{"role": "system", "content": system_prompt(body.get("project"), body.get("skills"))}, user,
                        {"role": "assistant", "content": answer}]}
    with open(paths.DATASET / "designer.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return jsonify(count=dataset_count())


# ---------- чаты ----------

@app.get("/api/chats")
def chats_list():
    items = []
    for f in paths.CHATS.glob("*.json"):
        try:
            c = json.loads(f.read_text("utf-8"))
            items.append({"id": c["id"], "title": c.get("title") or "Новый чат", "updated": c.get("updated", 0),
                          "project": c.get("project")})
        except (ValueError, KeyError, OSError):
            continue
    return jsonify(sorted(items, key=lambda c: -c["updated"]))


@app.route("/api/chats/<cid>", methods=["GET", "PUT", "DELETE"])
def chat_item(cid):
    path = paths.CHATS / f"{safe(cid)}.json"
    if request.method == "PUT":
        c = request.json or {}
        c["id"], c["updated"] = cid, time.time()
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(c, ensure_ascii=False), "utf-8")
        tmp.replace(path)
        return jsonify(ok=True)
    if request.method == "DELETE":
        path.unlink(missing_ok=True)
        return jsonify(ok=True)
    if not path.exists():
        return jsonify(error="not found"), 404
    return Response(path.read_text("utf-8"), mimetype="application/json")


# ---------- запуск ----------

class Server:
    def __init__(self, port=0):
        self.httpd = make_server("127.0.0.1", port, app, threaded=True)
        self.port = self.httpd.server_port
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="http")
        self.thread.start()

    def stop(self):
        self.httpd.shutdown()


def start(port=0):
    paths.ensure()
    srv = Server(port)
    log.info("Сервер %s, данные в %s", srv.url, paths.HOME)
    return srv
