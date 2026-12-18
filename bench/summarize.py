"""Summarise results/bench/*.json: one table row per model and quant, and Q4_K_M against Q8_0 per model.

uv run python bench/summarize.py      # -> results/bench_summary.json and a Markdown table on stdout
"""

import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUANTS = ["q3_K_M", "q4_K_M", "q6_K", "q8_0"]


def main() -> None:
    rows = [
        json.loads(p.read_text())["summary"]
        for p in sorted((ROOT / "results" / "bench").glob("*.json"))
        if p.name != "summary.json"
    ]
    by = {}
    for r in rows:
        m = re.match(r"(.+)-(q\d_\w+)$", r["model"])
        if m:
            by.setdefault(m.group(1), {})[m.group(2)] = r
    print("| Model | Quant | Size (GB) | MMLU | GSM8K | Quiz avg | Decode tok/s | Load (s) |")
    print("|---|---|---|---|---|---|---|---|")
    for fam, qs in by.items():
        for q in QUANTS:
            if q in qs:
                r = qs[q]
                print(
                    f"| {fam} | {q} | {r['size_gb']:.2f} | {r['mmlu_acc']:.1%} | {r['gsm8k_acc']:.1%} | "
                    f"{r['quiz_acc']:.1%} | {r['decode_tps']:.0f} | {r['load_s']:.1f} |"
                )
    pairs = {}
    for fam, qs in by.items():
        if "q4_K_M" in qs and "q8_0" in qs:
            a, b = qs["q4_K_M"], qs["q8_0"]
            pairs[fam] = {
                "acc_kept": a["quiz_acc"] / b["quiz_acc"],
                "speedup": a["decode_tps"] / b["decode_tps"],
                "size_ratio": a["size_gb"] / b["size_gb"],
            }
    summary = {
        "models": len(by),
        "runs": len(rows),
        "q4_vs_q8": pairs,
        "mean_acc_kept": statistics.mean(p["acc_kept"] for p in pairs.values()) if pairs else None,
        "mean_speedup": statistics.mean(p["speedup"] for p in pairs.values()) if pairs else None,
        "mean_size_ratio": statistics.mean(p["size_ratio"] for p in pairs.values()) if pairs else None,
    }
    (ROOT / "results" / "bench_summary.json").write_text(json.dumps(summary, indent=2))
    print()
    for fam, p in pairs.items():
        print(
            f"{fam}: Q4_K_M keeps {p['acc_kept']:.1%} of Q8_0 accuracy at {p['speedup']:.2f}x speed"
        )
    if pairs:
        print(
            f"mean over {len(pairs)} models: {summary['mean_acc_kept']:.1%} at {summary['mean_speedup']:.2f}x"
        )


if __name__ == "__main__":
    main()
