"""Локальное «зеркало» GitHub и Hugging Face для проверки скачивания: Range, редирект, ограничение скорости."""
import os
import sys
import time

from flask import Flask, Response, redirect, request

ROOT = sys.argv[1]
RATE = int(os.environ.get("MIRROR_RATE", str(25 << 20)))  # байт/с
app = Flask(__name__)
RANGES = []


@app.route("/redirect/<path:name>", methods=["GET", "HEAD"])
def hop(name):
    return redirect(f"/f/{name}", 302)


@app.route("/f/<path:name>", methods=["GET", "HEAD"])
def serve(name):
    path = os.path.join(ROOT, name)
    if not os.path.isfile(path):
        return "nope", 404
    size = os.path.getsize(path)
    start = 0
    status = 200
    rng = request.headers.get("Range")
    if rng:
        RANGES.append(f"{name}:{rng}")
        start = int(rng.split("=")[1].split("-")[0])
        if start >= size:
            return Response(status=416)
        status = 206
    headers = {"Content-Length": str(size - start), "Accept-Ranges": "bytes"}
    if status == 206:
        headers["Content-Range"] = f"bytes {start}-{size - 1}/{size}"
    if request.method == "HEAD":
        return Response(status=status, headers=headers)

    def gen():
        with open(path, "rb") as f:
            f.seek(start)
            while True:
                chunk = f.read(256 << 10)
                if not chunk:
                    break
                yield chunk
                time.sleep(len(chunk) / RATE)
    return Response(gen(), status=status, headers=headers)


@app.get("/ranges")
def ranges():
    return {"ranges": RANGES}


if __name__ == "__main__":
    app.run("127.0.0.1", int(sys.argv[2]), threaded=True)
