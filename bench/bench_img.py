"""Time `q img` (SD-Turbo, 1 step, 512x512) on this machine.

Cold start = a fresh process: import torch + diffusers, load the pipeline to the GPU, make the first image.
Warm = every later image in the same process (what you get in a session that keeps the model loaded).
Writes results/img_bench.json and results/img_timings.csv (one row per image).

    .venv-gpu/Scripts/python bench/bench_img.py --runs 30
"""

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

T_START = time.perf_counter()  # before torch is imported: the cold start includes the imports

PROMPTS = [
    "a red fox in fresh snow, watercolour",
    "a lighthouse on a cliff at sunset, oil painting",
    "a bowl of ramen, studio photo",
    "a robot reading a book in a library, digital art",
    "a mountain lake at dawn, photo",
    "an astronaut riding a bicycle, comic style",
]


def pct(values, q):
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30, help="warm images to time")
    ap.add_argument("--warmup", type=int, default=3, help="untimed images after the first")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    t_import0 = time.perf_counter()
    from q.img import Generator

    gen = Generator()  # imports torch/diffusers and loads the model
    t_loaded = time.perf_counter()
    first = gen.make(PROMPTS[0], size=args.size, seed=0)
    t_first = time.perf_counter()
    first.save(args.out / "img_sample_first.png")
    rows = [{"i": 0, "phase": "first", "prompt": PROMPTS[0], "seconds": gen.timing.last_s}]

    for i in range(args.warmup):
        gen.make(PROMPTS[(i + 1) % len(PROMPTS)], size=args.size, seed=i + 1)
        rows.append(
            {
                "i": i + 1,
                "phase": "warmup",
                "prompt": PROMPTS[(i + 1) % len(PROMPTS)],
                "seconds": gen.timing.last_s,
            }
        )
    warm = []
    for j in range(args.runs):
        p = PROMPTS[j % len(PROMPTS)]
        image = gen.make(p, size=args.size, seed=100 + j)
        warm.append(gen.timing.last_s)
        rows.append({"i": len(rows), "phase": "warm", "prompt": p, "seconds": gen.timing.last_s})
        if j < len(PROMPTS):
            image.save(args.out / f"img_sample_{j}.png")

    import torch

    result = {
        "what": "SD-Turbo via Diffusers, 1 step, guidance 0, fp16",
        "model": "stabilityai/sd-turbo",
        "size": f"{args.size}x{args.size}",
        "device": torch.cuda.get_device_name(0) if gen.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "cpu": platform.processor(),
        "cold_start_s": round(t_first - T_START, 3),
        "cold_breakdown_s": {
            "python_start_to_import": round(t_import0 - T_START, 3),
            "import_and_load_model": round(t_loaded - t_import0, 3),
            "first_image": round(t_first - t_loaded, 3),
        },
        "warm_runs": len(warm),
        "warm_median_s": round(statistics.median(warm), 4),
        "warm_p90_s": round(pct(warm, 0.9), 4),
        "warm_mean_s": round(statistics.mean(warm), 4),
        "warm_min_s": round(min(warm), 4),
        "warm_max_s": round(max(warm), 4),
        "timing_note": "per image: pipeline call (text encoder, 1 UNet step, VAE decode) with GPU sync; "
        "PNG saving excluded",
        "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (args.out / "img_bench.json").write_text(json.dumps(result, indent=2))
    with open(args.out / "img_timings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["i", "phase", "prompt", "seconds"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(result, indent=2), flush=True)
    os._exit(0)  # ROCm on Windows can hang at interpreter exit


if __name__ == "__main__":
    main()
