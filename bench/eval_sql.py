"""Score `q sql` end to end on Spider dev: Q's own prompt code, Ollama, the SQL-Sathi GGUF.

    uv run python bench/eval_sql.py --spider ../sql-sathi/data/raw/spider_data --out ../sql-sathi/results
    (then, in sql-sathi)  python scripts/eval_exec.py q_sql_ollama_q4_k_m

Writes preds_<name>.jsonl in SQL-Sathi's format so SQL-Sathi's execution-accuracy scorer grades it.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from q import sql as sqllib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spider", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=sqllib.MODEL)
    ap.add_argument("--name", default="q_sql_ollama_q4_k_m")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    data = json.load(open(args.spider / "dev.json", encoding="utf-8"))

    def one(ex):
        db = args.spider / "database" / ex["db_id"] / f"{ex['db_id']}.sqlite"
        return sqllib.generate(sqllib.schema(db), ex["question"], args.model)

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        preds = list(pool.map(one, data))
    secs = time.time() - t0
    with open(args.out / f"preds_{args.name}.jsonl", "w", encoding="utf-8") as f:
        for i, (ex, p) in enumerate(zip(data, preds, strict=True)):
            f.write(
                json.dumps(
                    {
                        "i": i,
                        "db_id": ex["db_id"],
                        "question": ex["question"],
                        "gold": ex["query"],
                        "reply": p,
                        "pred": p,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    meta = {
        "name": args.name,
        "runtime": "Ollama via q sql",
        "model": args.model,
        "n": len(data),
        "seconds": round(secs, 1),
        "parallel_requests": args.workers,
    }
    (args.out / f"preds_{args.name}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
