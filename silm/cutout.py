"""Удаление фона: IS-Net general-use (DIS, Apache-2.0; ONNX из релизов rembg) через ONNX Runtime на процессоре.

Видеокарту не трогает, ~1 ГБ памяти и около секунды на картинку. Модель скачивается из программы один раз.
BiRefNet пробовали: на 1024² ему не хватило 7,5 ГБ памяти — для домашнего ПК слишком тяжело.
Края чистятся оценкой цвета переднего плана (blur fusion, Germer et al. — как refine_foreground в BiRefNet),
иначе хвоя или волосы, снятые на тёмном фоне, остались бы с тёмной каймой.
Чище всего вырезается предмет на ровном светлом фоне — так и рисуем, когда просят «без фона».
"""
import logging
import re
import threading

from . import paths
from .tasks import download

log = logging.getLogger(__name__)

MODEL = {
    "title": "IS-Net",
    "file": "isnet-general-use.onnx",
    "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
    "size": 178_648_008,
}
SIDE = 1024
MEAN = (0.485, 0.456, 0.406)  # std = 1 — так обучали IS-Net
ALPHA_LO, ALPHA_HI = 0.05, 0.9  # почти прозрачное — в ноль, почти плотное — в плотное: меньше «дымки» внутри предмета
# Просьба «без фона» в описании картинки: после рисования фон убирается сам
WANTS_CUT = re.compile(r"без\s+фона|прозрачн\w*\s+фон|фон\w*\s+прозрачн|вырез|без\s+заднего\s+плана|"
                       r"transparent|no\s+background|without\s+(a\s+)?background|cut[\s-]?out|remove\s+(the\s+)?background",
                       re.I)

_lock = threading.Lock()
_session = None


def model_path():
    return paths.CUTOUT / MODEL["file"]


def status():
    return {"installed": model_path().exists(), "title": MODEL["title"], "size": MODEL["size"]}


def install(task):
    paths.CUTOUT.mkdir(parents=True, exist_ok=True)
    task.progress(0, MODEL["size"], "Скачиваю модель удаления фона")
    download(MODEL["url"], model_path(), task, 0, MODEL["size"])


def _get_session():
    global _session
    if _session is None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_cpu_mem_arena = False  # без запаса памяти «на потом»: пик ниже, после работы память возвращается
        opts.enable_mem_pattern = False
        _session = ort.InferenceSession(str(model_path()), opts, providers=["CPUExecutionProvider"])
        log.info("Модель удаления фона загружена")
    return _session


def _box_blur(a, r):
    """Среднее по квадрату r×r (как cv2.blur), края — отражением. a: H×W×C float32."""
    import numpy as np
    h, w = a.shape[:2]
    lo, hi = r // 2, r - 1 - r // 2
    p = np.pad(a, ((lo, hi), (lo, hi), (0, 0)), mode="reflect")
    s = np.zeros((p.shape[0] + 1, p.shape[1] + 1, p.shape[2]), np.float64)
    s[1:, 1:] = p.cumsum(0).cumsum(1)  # s[i, j] — сумма p[:i, :j]
    out = s[r:r + h, r:r + w] - s[0:h, r:r + w] - s[r:r + h, 0:w] + s[0:h, 0:w]
    return (out / float(r * r)).astype(np.float32)


def _fg_pass(image, fg, bg, alpha, r):
    blurred_alpha = _box_blur(alpha, r)
    blurred_fg = _box_blur(fg * alpha, r) / (blurred_alpha + 1e-5)
    blurred_bg = _box_blur(bg * (1 - alpha), r) / ((1 - blurred_alpha) + 1e-5)
    out = blurred_fg + alpha * (image - alpha * blurred_fg - (1 - alpha) * blurred_bg)
    import numpy as np
    return np.clip(out, 0, 1), blurred_bg


def refine_foreground(image, alpha):
    fg, blurred_bg = _fg_pass(image, image, image, alpha, 90)
    return _fg_pass(image, fg, blurred_bg, alpha, 6)[0]


def cut(src, dst):
    """Вырезать главный предмет: dst — PNG с прозрачным фоном того же размера, что src."""
    import numpy as np
    from PIL import Image

    if not model_path().exists():
        raise RuntimeError("Модель удаления фона не скачана")
    with _lock:
        img = Image.open(src).convert("RGB")
        w, h = img.size
        x = np.asarray(img.resize((SIDE, SIDE), Image.BILINEAR), dtype=np.float32)
        x = (x / max(float(x.max()), 1e-6) - np.array(MEAN, np.float32)).transpose(2, 0, 1)[None]
        sess = _get_session()
        pred = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x, np.float32)})[0]
        mask = np.asarray(pred, np.float32).reshape(pred.shape[-2], pred.shape[-1])
        lo, hi = float(mask.min()), float(mask.max())
        mask = (mask - lo) / (hi - lo) if hi - lo > 1e-3 else np.zeros_like(mask)
        mask = np.clip((mask - ALPHA_LO) / (ALPHA_HI - ALPHA_LO), 0, 1)
        mask_img = Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
        alpha = np.asarray(mask_img, np.float32)[:, :, None] / 255.0
        image = np.asarray(img, np.float32) / 255.0
        fg = refine_foreground(image, alpha)
        rgba = np.concatenate([fg, alpha], axis=2)
        Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(dst, "PNG")
    covered = float(alpha.mean())
    log.info("Фон убран: %s → %s, предмет занимает %.0f%%", src.name, dst.name, covered * 100)
    return {"width": w, "height": h, "covered": round(covered, 3)}


def place(obj_rgba, bg_path, out_path, height=0.64, width=0.62, layer_path=None, side=None):
    """«Предмет в сцене»: вырезанный предмет ставится по центру нарисованного фона пиксель в пиксель
    (только масштаб), под ним — мягкая тень, чтобы он «парил», а не выглядел наклейкой."""
    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(obj_rgba) as o, Image.open(bg_path) as b:
        obj, bg = o.convert("RGBA"), b.convert("RGBA")
    alpha = np.asarray(obj.getchannel("A"))
    ys, xs = np.where(alpha > 24)
    if not len(xs) or (xs.max() - xs.min()) < 8 or (ys.max() - ys.min()) < 8:
        raise RuntimeError("Не нашёл предмет на образце — нужен снимок, где предмет хорошо отделяется от фона")
    obj = obj.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    k = min(bg.height * height / obj.height, bg.width * width / obj.width)
    obj = obj.resize((max(1, round(obj.width * k)), max(1, round(obj.height * k))), Image.LANCZOS)
    if side:  # «справа» / «слева»: предмет в своей трети кадра и не крупнее её
        k2 = min(1.0, bg.width * 0.36 / obj.width)
        if k2 < 1:
            obj = obj.resize((max(1, round(obj.width * k2)), max(1, round(obj.height * k2))), Image.LANCZOS)
    cx = {"right": 0.72, "left": 0.28}.get(side, 0.5)
    x = min(max(0, round(bg.width * cx - obj.width / 2)), bg.width - obj.width)
    y = round((bg.height - obj.height) * 0.4)  # чуть выше середины: под предметом нужно место для опоры
    blur = max(6, bg.height // 28)
    shadow = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    mask = obj.getchannel("A").point(lambda v: int(v * 0.38))
    shadow.paste((10, 14, 20, 255), (x + blur // 3, y + blur), mask)
    bg = Image.alpha_composite(bg, shadow.filter(ImageFilter.GaussianBlur(blur)))
    bg.alpha_composite(obj, (x, y))
    bg.convert("RGB").save(out_path, "PNG")
    if layer_path:  # предмет отдельным слоем того же размера — для «вписывания»
        layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        layer.paste(obj, (x, y))
        layer.save(layer_path, "PNG")


def support_zone(alpha):
    """Зона, которую движок перерисовывает вокруг вставленного предмета: узкая кайма по контуру (свет, край)
    и большое поле под ним и по бокам снизу — там появляется опора (пень, стол) и тень."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    a = np.asarray(alpha)
    ys, xs = np.where(a > 24)
    if not len(xs):
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    ow, oh = x1 - x0 + 1, y1 - y0 + 1
    rim = max(6, min(oh // 16, 24))
    zone = alpha.point(lambda v: 255 if v > 24 else 0).filter(ImageFilter.MaxFilter(2 * rim + 1))
    side, down = round(ow * 0.45), round(oh * 0.75)
    ImageDraw.Draw(zone).rectangle((x0 - side, y1 - round(oh * 0.14), x1 + side, min(alpha.height, y1 + down)), fill=255)
    return zone


def blend_mask(layer_path, out_path, size):
    """Маска для движка: белое — дорисовывать (зона под предметом и кайма вокруг), чёрное — не трогать
    (сам предмет, чуть внутрь от края, и весь дальний фон)."""
    from PIL import Image, ImageChops, ImageFilter
    with Image.open(layer_path) as l:
        a = l.getchannel("A").resize(size, Image.LANCZOS)
    zone = support_zone(a)
    if zone is None:
        raise RuntimeError("на слое нет предмета")
    inner = a.point(lambda v: 255 if v > 128 else 0).filter(ImageFilter.MinFilter(5))
    ImageChops.subtract(zone, inner).save(out_path, "PNG")


def blend(composite_path, harmonized_path, layer_path, out_path, relight=0.3, whole=False):
    """«Вписывание»: предмет остаётся своими пикселями (текст и этикетка не меняются), а из перерисованной
    движком версии берётся (1) зона под предметом и вокруг — опора, тень, контакт с поверхностью; (2) общий свет
    и оттенок на самом предмете — крупными пятнами, без мелких деталей. Дальний фон остаётся исходным."""
    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(composite_path) as c, Image.open(harmonized_path) as h, Image.open(layer_path) as l:
        comp, layer = c.convert("RGB"), l.convert("RGBA")
        harm = h.convert("RGB").resize(comp.size, Image.LANCZOS)
    alpha = layer.getchannel("A")
    zone = support_zone(alpha)
    if zone is None:
        comp.save(out_path, "PNG")
        return
    a = np.asarray(alpha, np.float32) / 255
    ys = np.where(a > 0.1)[0]
    oh = int(ys.max() - ys.min()) + 1
    C, H = np.asarray(comp, np.float32), np.asarray(harm, np.float32)
    # 1) зона: чуть шире маски движка и с мягким краем — шов уходит в то, что движок оставил как было
    f = max(4, oh // 40)
    z = np.asarray(zone.filter(ImageFilter.MaxFilter(2 * f + 1)).filter(ImageFilter.GaussianBlur(f)), np.float32)[..., None] / 255
    out = H.copy() if whole else C * (1 - z) + H * z  # whole — проход модели правки: вся сцена из него, опора не обрезается зоной
    # 2) сам предмет: его пиксели + сдвиг света крупными пятнами
    rad = max(8, oh // 10)
    low = lambda im: np.asarray(im.filter(ImageFilter.GaussianBlur(rad)), np.float32)  # noqa: E731
    obj = np.asarray(layer.convert("RGB"), np.float32)
    shift = np.clip((low(harm) - low(comp)) * relight, -40, 40)
    lit = np.clip(obj + shift, 0, 255)
    core = np.asarray(alpha.filter(ImageFilter.MinFilter(3)), np.float32)[..., None] / 255  # край — из дорисованного
    out = out * (1 - core) + lit * core
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(out_path, "PNG")


def unload():
    global _session
    with _lock:
        _session = None
