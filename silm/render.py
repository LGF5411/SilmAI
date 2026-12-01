"""Снимок вёрстки для критики: Edge или Chrome без окна, через протокол отладки.

Окно браузера остаётся высотой с обычный экран (900 px на ПК, 844 на телефоне),
поэтому блоки на 100vh выглядят как у живого человека, а страница снимается
целиком. Перед снимком страница прокручивается до конца, чтобы сработали
появления при прокрутке.
"""
import base64
import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import requests
import websocket

from . import paths

log = logging.getLogger("silm.render")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_HEIGHT = 3200
SCROLL_JS = """(async () => {
  const H = () => Math.max(document.documentElement.scrollHeight, document.body ? document.body.scrollHeight : 0);
  const step = Math.max(240, innerHeight * 0.8);
  for (let y = 0; y < Math.min(H(), 14000); y += step) { scrollTo(0, y); await new Promise(r => setTimeout(r, 90)); }
  scrollTo(0, H()); await new Promise(r => setTimeout(r, 150));
  scrollTo(0, 0); await new Promise(r => setTimeout(r, 400));
  if (document.fonts && document.fonts.ready) await document.fonts.ready;
  return H();
})()"""


def browsers():
    cands = []
    if paths.WINDOWS:
        for env in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                cands.append(Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        for env in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env)
            if base:
                cands.append(Path(base) / "Google" / "Chrome" / "Application" / "chrome.exe")
        try:
            import winreg
            for name in ("msedge.exe", "chrome.exe"):
                for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                    try:
                        with winreg.OpenKey(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}") as k:
                            cands.append(Path(winreg.QueryValue(k, None)))
                    except OSError:
                        pass
        except ImportError:
            pass
    for name in ("msedge", "microsoft-edge", "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            cands.append(Path(found))
    out = []
    for c in cands:
        if c.exists() and c not in out:
            out.append(c)
    return out


def find_browser():
    found = browsers()
    return found[0] if found else None


class _Cdp:
    def __init__(self, ws):
        self.ws, self.n, self.seen = ws, 0, set()

    def call(self, method, timeout=30, **params):
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        deadline = time.time() + timeout
        while True:
            self.ws.settimeout(max(0.1, deadline - time.time()))
            msg = json.loads(self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error'].get('message')}")
                return msg.get("result", {})
            if "method" in msg:
                self.seen.add(msg["method"])

    def wait(self, event, timeout):
        deadline = time.time() + timeout
        while event not in self.seen and time.time() < deadline:
            self.ws.settimeout(max(0.1, deadline - time.time()))
            try:
                msg = json.loads(self.ws.recv())
            except websocket.WebSocketTimeoutException:
                break
            if "method" in msg:
                self.seen.add(msg["method"])
        return event in self.seen


def _launch(browser, profile, width, height, extra):
    args = [str(browser), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--mute-audio", "--no-first-run",
            "--no-default-browser-check", "--disable-extensions", "--disable-sync", "--disable-background-networking",
            "--disable-component-update", "--edge-skip-compat-layer-relaunch", f"--user-data-dir={profile}",
            f"--window-size={width},{height}", *extra]
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=NO_WINDOW)


def _stop(proc):
    try:
        proc.terminate()
        proc.wait(5)
    except Exception:  # noqa: BLE001
        proc.kill()


def screenshot(html, out, width=1440, mobile=False):
    browser = find_browser()
    if not browser:
        raise RuntimeError("Для снимка нужен Microsoft Edge или Google Chrome")
    paths.TMP.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="shot-", dir=paths.TMP))
    page = work / "page.html"
    page.write_text(html, "utf-8")
    vh = 844 if mobile else 900
    try:
        try:
            return _cdp_shot(browser, work, page, out, width, vh, mobile)
        except Exception as e:  # noqa: BLE001
            log.warning("Снимок через протокол не вышел (%s) — снимаю первый экран", e)
            return _cli_shot(browser, work, page, out, width, vh * 2)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _cdp_shot(browser, work, page, out, width, vh, mobile):
    profile = work / "profile"
    proc = _launch(browser, profile, width, vh, ["--remote-debugging-port=0", "about:blank"])
    try:
        port_file = profile / "DevToolsActivePort"
        deadline = time.time() + 20
        port = None
        while time.time() < deadline and proc.poll() is None:
            try:
                port = int(port_file.read_text().splitlines()[0])
                break
            except (OSError, ValueError, IndexError):
                time.sleep(0.15)
        if not port:
            raise RuntimeError("браузер не открыл порт отладки")
        targets = requests.get(f"http://127.0.0.1:{port}/json/list", timeout=10).json()
        target = next((t for t in targets if t.get("type") == "page"), None)
        if not target:
            target = requests.put(f"http://127.0.0.1:{port}/json/new?about:blank", timeout=10).json()
        ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=30, suppress_origin=True)
        try:
            cdp = _Cdp(ws)
            cdp.call("Page.enable")
            cdp.call("Emulation.setDeviceMetricsOverride", width=width, height=vh, deviceScaleFactor=1, mobile=mobile)
            cdp.call("Page.navigate", url=page.as_uri())
            cdp.wait("Page.loadEventFired", 12)
            res = cdp.call("Runtime.evaluate", timeout=40, expression=SCROLL_JS, awaitPromise=True, returnByValue=True)
            full = int((res.get("result") or {}).get("value") or vh)
            h = max(vh, min(full, MAX_HEIGHT))
            shot = cdp.call("Page.captureScreenshot", timeout=40, format="png", captureBeyondViewport=True,
                            clip={"x": 0, "y": 0, "width": width, "height": h, "scale": 1})
            out.write_bytes(base64.b64decode(shot["data"]))
            return {"width": width, "height": h, "full": full, "browser": browser.stem}
        finally:
            ws.close()
    finally:
        _stop(proc)


def _cli_shot(browser, work, page, out, width, height):
    proc = _launch(browser, work / "profile-cli", width, height, [f"--screenshot={out}", page.as_uri()])
    try:
        proc.wait(45)
    except subprocess.TimeoutExpired:
        proc.kill()
    if not out.exists():
        raise RuntimeError("браузер не сделал снимок")
    return {"width": width, "height": height, "full": height, "browser": browser.stem, "fallback": True}
