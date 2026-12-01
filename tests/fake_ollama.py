"""Имитация Ollama для проверок без видеокарты: модели, зрение, размышления, скачивание."""
import json
import sys
import time

from flask import Flask, Response, jsonify, request

app = Flask(__name__)
LOG = []
MODELS = {"qwen3.5:9b": {"size": 6_600_000_000, "caps": ["completion", "vision", "thinking"]},
          "llama3.2:3b": {"size": 2_000_000_000, "caps": ["completion", "tools"]}}
CAN_PULL = {"gemma4:12b": {"size": 7_600_000_000, "caps": ["completion", "vision", "thinking"]}}
HTML = """<!doctype html><html><head><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1"><style>
body{margin:0;font:16px/1.6 Georgia,serif;background:#f3efe6;color:#2a2620}
.hero{min-height:100vh;display:grid;align-content:center;padding:0 8vw}
h1{font-size:44px;font-weight:400;margin:0 0 16px}p{max-width:520px;color:#6d665b}
a{display:inline-block;margin-top:28px;color:#2a2620;border-bottom:1px solid}
section{padding:80px 8vw;border-top:1px solid #ddd5c6}</style></head><body>
<div class="hero"><h1>Kohv, mis ei kiirusta</h1><p>Небольшая обжарочная в Каламая. Варим медленно, открыты с восьми.</p><a href=#>Посмотреть меню</a></div>
<section><h2>Меню</h2><p>Фильтр, эспрессо, какао на овсяном.</p></section></body></html>"""


@app.get("/api/version")
def version():
    return jsonify(version="0.13.0-fake")


@app.get("/api/tags")
def tags():
    return jsonify(models=[{"name": n, "size": m["size"], "digest": "sha256:" + n} for n, m in MODELS.items()])


@app.post("/api/show")
def show():
    m = MODELS.get(request.json["model"])
    return (jsonify(capabilities=m["caps"]) if m else (jsonify(error="not found"), 404))


@app.get("/api/ps")
def ps():
    return jsonify(models=[{"name": n} for n in list(MODELS)[:1]])


@app.post("/api/generate")
def generate():
    LOG.append({"unload": request.json.get("model"), "keep_alive": request.json.get("keep_alive")})
    return jsonify(done=True)


@app.delete("/api/delete")
def delete():
    MODELS.pop(request.json["model"], None)
    return jsonify(ok=True)


@app.get("/log")
def log():
    return jsonify(LOG)


@app.post("/api/pull")
def pull():
    name = request.json["model"]
    if name not in CAN_PULL:
        return jsonify(error=f"pull model manifest: file does not exist ({name})"), 404

    def gen():
        yield json.dumps({"status": "pulling manifest"}) + "\n"
        total = 400_000_000
        for i in range(0, 41):
            yield json.dumps({"status": "pulling sha256:aa", "digest": "sha256:aa", "total": total, "completed": i * total // 40}) + "\n"
            time.sleep(0.12)
        yield json.dumps({"status": "pulling sha256:bb", "digest": "sha256:bb", "total": 900_000, "completed": 900_000}) + "\n"
        yield json.dumps({"status": "verifying sha256 digest"}) + "\n"
        yield json.dumps({"status": "writing manifest"}) + "\n"
        MODELS[name] = CAN_PULL[name]
        yield json.dumps({"status": "success"}) + "\n"
    return Response(gen(), mimetype="application/x-ndjson")


@app.post("/api/chat")
def chat():
    b = request.json
    msgs = b["messages"]
    LOG.append({"model": b["model"], "think": b.get("think"), "keep_alive": b.get("keep_alive"), "stream": b.get("stream"),
                "ctx": (b.get("options") or {}).get("num_ctx"),
                "system": next((m["content"] for m in msgs if m["role"] == "system"), ""),
                "msgs": [{"role": m["role"], "len": len(m["content"]), "imgs": len(m.get("images", []))} for m in msgs]})
    if not b.get("stream", True) and any(m.get("images") and "train an image model" in m["content"] for m in msgs):  # подпись к фото
        return jsonify(message={"role": "assistant", "content": "A photograph of a wooden house on a grey afternoon, eye-level view"}, done=True)
    if not b.get("stream", True) and any(m.get("images") for m in msgs):  # проверка картинки Дизайнером
        return jsonify(message={"role": "assistant", "content": '{"ok": false, "problems": ["Нет блюдца под чашкой", "Фон темнее, чем просили"], "prompt": "ceramic coffee cup on a saucer, bright soft morning light, linen tablecloth, product photo"}'}, done=True)
    if not b.get("stream", True):  # перевод описания картинки
        return jsonify(message={"role": "assistant", "content": "ceramic coffee cup in soft morning light, linen tablecloth, product photo, muted warm tones"}, done=True)
    n = sum(1 for e in LOG if "msgs" in e)
    text = (f"Идея №{n}: спокойный первый экран, один крупный заголовок, воздух вокруг текста.\n\n"
            "**Проблема:** мало воздуха под заголовком\n- Где: первый экран\n- Как исправить: отступ 24px\n\n"
            f"```html\n{HTML}\n```\n\nГотово.")
    thinking = "Сначала посмотрю на иерархию. Заголовок один — хорошо. Отступы под ним маленькие, кнопка-ссылка теряется." if b.get("think") else ""

    def gen():
        for i in range(0, len(thinking), 30):
            yield json.dumps({"message": {"role": "assistant", "content": "", "thinking": thinking[i:i + 30]}, "done": False}, ensure_ascii=False) + "\n"
            time.sleep(0.03)
        for i in range(0, len(text), 60):
            yield json.dumps({"message": {"role": "assistant", "content": text[i:i + 60]}, "done": False}, ensure_ascii=False) + "\n"
            time.sleep(0.01)
        yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}) + "\n"
    return Response(gen(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    app.run("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 11434, threaded=True)
