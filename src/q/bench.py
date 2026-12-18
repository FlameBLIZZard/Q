"""Speed vs accuracy across models and quantization levels, measured through Ollama on this machine.

Accuracy: two fixed quizzes shipped in bench/data (sampled once with seed 2026 from the public test splits):
  - MMLU, 500 multiple-choice questions across 57 subjects: the model answers with one letter.
  - GSM8K, 250 grade-school maths word problems: the model reasons, then writes "Answer: <number>".
Speed: one request at a time, the model writes about 300 words for each of 5 fixed prompts; Ollama reports
how many tokens it generated and how long that took, so tokens per second excludes network and Python.
Everything runs at temperature 0 with a fixed seed, so a rerun gives the same answers.
"""

import json
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import ollama

SPEED_PROMPTS = [
    "Write about 300 words on how a lighthouse keeper's day might go.",
    "Explain, in about 300 words, how vaccines train the immune system.",
    "In about 300 words, describe the water cycle to a ten-year-old.",
    "Write about 300 words on the history of the bicycle.",
    "In about 300 words, explain what a hash table is and why lookups are fast.",
]
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mmlu_prompt(q: dict) -> str:
    choices = "\n".join(f"{letter}. {c}" for letter, c in zip("ABCD", q["choices"], strict=False))
    return (
        f"The following is a multiple-choice question about {q['subject'].replace('_', ' ')}.\n\n"
        f"{q['question']}\n{choices}\n\nReply with the letter of the correct answer only."
    )


def parse_letter(reply: str) -> str | None:
    m = re.search(r"\b([ABCD])\b", reply.strip().upper())
    return m.group(1) if m else None


def gsm_prompt(q: dict) -> str:
    return (
        f"{q['question']}\n\nSolve it step by step. On the last line, write 'Answer: ' followed by the "
        "final number only."
    )


def parse_number(reply: str) -> str | None:
    tail = reply.split("Answer:")[-1] if "Answer:" in reply else reply
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail)
    if not nums:
        return None
    n = nums[-1 if "Answer:" not in reply else 0].replace(",", "").rstrip(".")
    try:
        f = float(n)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


@dataclass
class ModelResult:
    model: str
    mmlu_acc: float
    gsm8k_acc: float
    decode_tps: float
    prompt_tps: float
    load_s: float
    size_gb: float
    seconds: float

    @property
    def quiz_acc(self) -> float:  # both quizzes weighted equally
        return (self.mmlu_acc + self.gsm8k_acc) / 2


def _chat(model: str, prompt: str, num_predict: int) -> dict:
    return ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={**OPTIONS, "num_predict": num_predict},
        keep_alive="10m",
    )


def _answer(model: str, prompt: str, num_predict: int) -> str:
    """A quiz reply. If Ollama stops the model (for example "token repeat limit reached" when it loops),
    the question counts as wrong instead of ending the whole run."""
    try:
        return _chat(model, prompt, num_predict)["message"]["content"]
    except ollama.ResponseError as err:
        if err.status_code == 404:
            raise
        return f"[error] {err.error}"


def run_model(
    model: str, data_dir: Path, out_dir: Path, workers: int = 4, limit: int | None = None
) -> ModelResult:
    t_start = time.time()
    mmlu = load_jsonl(data_dir / "mmlu_500.jsonl")[:limit]
    gsm = load_jsonl(data_dir / "gsm8k_250.jsonl")[:limit]
    size = next((m.size for m in ollama.list().models if m.model == model), 0) / 1e9

    ollama.generate(model=model, prompt="", keep_alive=0)  # make sure it is not already loaded
    first = _chat(model, "Say OK.", 4)
    load_s = first["load_duration"] / 1e9

    speed = [_chat(model, p, 400) for p in SPEED_PROMPTS]  # one at a time
    decode = [r["eval_count"] / (r["eval_duration"] / 1e9) for r in speed]
    prompt = [
        r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9) for r in speed if r["prompt_eval_duration"]
    ]

    with ThreadPoolExecutor(workers) as pool:
        m_replies = list(pool.map(lambda q: _answer(model, mmlu_prompt(q), 8), mmlu))
        g_replies = list(pool.map(lambda q: _answer(model, gsm_prompt(q), 512), gsm))
    m_ok = [parse_letter(r) == q["answer"] for r, q in zip(m_replies, mmlu, strict=True)]
    g_ok = [parse_number(r) == q["answer"] for r, q in zip(g_replies, gsm, strict=True)]
    ollama.generate(model=model, prompt="", keep_alive=0)  # free the GPU for the next model

    res = ModelResult(
        model=model,
        mmlu_acc=sum(m_ok) / len(m_ok),
        gsm8k_acc=sum(g_ok) / len(g_ok),
        decode_tps=statistics.median(decode),
        prompt_tps=statistics.median(prompt) if prompt else 0.0,
        load_s=load_s,
        size_gb=size,
        seconds=time.time() - t_start,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    (out_dir / f"{safe}.json").write_text(
        json.dumps(
            {
                "summary": {**res.__dict__, "quiz_acc": res.quiz_acc},
                "decode_tps_runs": decode,
                "aborted_replies": sum(r.startswith("[error]") for r in m_replies + g_replies),
                "mmlu": [
                    {"reply": r, "answer": q["answer"], "ok": ok}
                    for r, q, ok in zip(m_replies, mmlu, m_ok, strict=True)
                ],
                "gsm8k": [
                    {"reply": r, "answer": q["answer"], "ok": ok}
                    for r, q, ok in zip(g_replies, gsm, g_ok, strict=True)
                ],
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return res
