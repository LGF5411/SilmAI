"""Поддельный AI Toolkit run.py: читает задание, печатает прогресс как tqdm (через \\r), пишет точки сохранения
каждые 250 шагов и итоговый LoRA. Продолжает с последней точки, как настоящий. Копия задания — /tmp/fake-train-job.json."""
import glob
import json
import os
import re
import sys
import time

cfg = json.load(open(sys.argv[1], encoding="utf-8"))
proc = cfg["config"]["process"][0]
name, steps = cfg["config"]["name"], proc["train"]["steps"]
out = os.path.join(proc["training_folder"], name)
os.makedirs(out, exist_ok=True)
with open("/tmp/fake-train-job.json", "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False)
if os.environ.get("FAKE_TRAIN_OOM") and proc["model"].get("layer_offloading_transformer_percent", 1.0) < 0.5:
    with open("/tmp/fake-train-oom.log", "a", encoding="utf-8") as f:
        f.write(json.dumps(proc["model"]) + "\n")
    print("Caching text_embeddings for dataset", flush=True)
    print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 48.00 MiB.", flush=True)
    sys.exit(1)
done = [int(m.group(1)) for p in glob.glob(os.path.join(out, f"{name}_*.safetensors"))
        if (m := re.search(r"_(\d{9})\.safetensors$", p))]
start = max(done, default=0)
with open("/tmp/fake-train-starts.log", "a", encoding="utf-8") as f:
    f.write(f"{name} {start}\n")
if not os.environ.get("FAKE_BASE_READY"):
    for pct in (5, 40, 100):
        sys.stdout.write(f"\rmodel-00001-of-00003.safetensors:  {pct}%|####      | 1.20G/4.95G [00:01<00:02, 400MB/s]")
        sys.stdout.flush()
        time.sleep(0.2)
    print(flush=True)
print("Loading transformer", flush=True)
print("Quantizing model", flush=True)
print("Caching latents to disk", flush=True)
delay = float(os.environ.get("FAKE_TRAIN_DELAY", "0.12"))
step = max(1, steps // 40)
for s in range(start + step, steps + 1, step):
    sys.stdout.write(f"\r{name}:  {s * 100 // steps}%|####      | {s}/{steps} [00:10<12:30,  1.20s/it, lr: 1.0e-04 loss: 4.012e-01]")
    sys.stdout.flush()
    if s // 250 > (s - step) // 250:
        with open(os.path.join(out, f"{name}_{(s // 250) * 250:09d}.safetensors"), "wb") as f:
            f.write(b"ckpt")
    time.sleep(delay)
print(flush=True)
with open(os.path.join(out, f"{name}.safetensors"), "wb") as f:
    f.write(b"\0" * 4096)
print("Saved", flush=True)
