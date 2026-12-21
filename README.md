# Q

A terminal assistant that chats with local LLMs through [Ollama](https://ollama.com). Everything runs on your own machine: no API keys, no data leaves your PC.

> Status: v0.1.1, on PyPI. Streaming chat, one-shot questions about files, saved history, a tool-using agent, folder search, text-to-SQL, local image generation and a quantization benchmark work.
>
> New to the code? Read [HOW_Q_WORKS.md](HOW_Q_WORKS.md): 18 short lessons, one per piece.

## Install

You need Python 3.12+ and [Ollama](https://ollama.com).

```bash
pipx install q-local             # or: uv tool install q-local
ollama pull llama3.2:3b
q chat
```

## Install (for development)

You need Python 3.12+, [uv](https://docs.astral.sh/uv/) and Ollama.

```bash
ollama pull llama3.2:3b          # a small model that also runs on CPU
git clone https://github.com/FlameBLIZZard/q && cd q
uv sync --extra pdf              # installs Q plus PDF support into .venv
uv run q chat
```

## Use

```bash
q chat                           # streaming chat, history saved to ~/.q/history.db
q chat -m qwen2.5:7b -t 0.2      # pick a model and temperature
q ask "explain this" -f notes.md # one-shot question about a text, code or PDF file
q agent "which file here talks about attention? quote it"   # uses tools, asks before shell commands
q sql "top 5 customers by spend" -d shop.db  # SQL-Sathi writes the query, runs it read-only
q find "attention mask" ~/notes  # BM25 search over a folder (text, code, PDFs)
q img "a fox in the snow, watercolour"  # SD-Turbo on your GPU, saves a PNG
q version
```

Inside `q chat`:

| Command | Does |
| --- | --- |
| `/model NAME` | switch model (no name: list installed models) |
| `/clear` | start a new conversation |
| `/save FILE` | save the conversation as Markdown |
| `/history` | list recent conversations |
| `/exit` | quit |

Set `Q_MODEL` to change the default model.

## Text to SQL (`q sql`)

Uses [SQL-Sathi](https://github.com/FlameBLIZZard/sql-sathi), a Qwen2.5-1.5B LoRA fine-tune, as a GGUF from [Hugging Face](https://huggingface.co/AdityaBhoite/sql-sathi-qwen2.5-1.5b-lora):

```bash
ollama pull hf.co/AdityaBhoite/sql-sathi-qwen2.5-1.5b-lora:Q4_K_M
q sql "which singers are older than 30?" -d concert_singer.sqlite
```

The database is opened read-only. On Spider dev (1,034 questions), `q sql` with the 0.99 GB Q4_K_M build scores **67.0%** execution accuracy end to end, against 68.6% for the full-precision model ([bench/eval_sql.py](bench/eval_sql.py), [results/sql_eval.json](results/sql_eval.json)).

## Images (`q img`)

Needs the `img` extra and a PyTorch build for your GPU (install the ROCm or CUDA wheel first):

```bash
uv pip install "q-local[img]"
q img "a lighthouse at dusk, oil painting" --seed 1
```

Measured on an RX 7900 XTX (ROCm 7.2.1, PyTorch 2.9.1), SD-Turbo, 1 step, 512x512, fp16 ([bench/bench_img.py](bench/bench_img.py)):

| | Seconds |
| --- | --- |
| Warm image, median of 30 | 0.092 |
| Warm image, p90 | 0.095 |
| Cold start (new process: imports, load, first image) | 13.9 |

Raw numbers: [results/img_bench.json](results/img_bench.json), [results/img_timings.csv](results/img_timings.csv).

## Quantization benchmark (`q bench`)

How much does a smaller quantization cost? `q bench` runs each model through Ollama on 500 MMLU questions (57 subjects, multiple choice) and 250 GSM8K maths problems (step by step, last number checked), at temperature 0, and times decoding on three 300-word prompts.

```bash
q bench qwen2.5:7b-instruct-q4_K_M qwen2.5:7b-instruct-q8_0
```

6 models x 4 quantizations on an RX 7900 XTX (Ollama 0.40.23 on ROCm), 2026-12-18:

| Model | Quant | Size (GB) | MMLU | GSM8K | Quiz avg | Decode tok/s | Load (s) |
|---|---|---|---|---|---|---|---|
| gemma2:9b-instruct | q3_K_M | 4.76 | 73.4% | 88.0% | 80.7% | 110 | 3.0 |
| gemma2:9b-instruct | q4_K_M | 5.76 | 72.6% | 89.6% | 81.1% | 99 | 11.2 |
| gemma2:9b-instruct | q6_K | 7.59 | 73.0% | 89.2% | 81.1% | 85 | 5.6 |
| gemma2:9b-instruct | q8_0 | 9.83 | 73.6% | 91.2% | 82.4% | 68 | 6.9 |
| llama3.1:8b-instruct | q3_K_M | 4.02 | 63.6% | 83.6% | 73.6% | 150 | 26.4 |
| llama3.1:8b-instruct | q4_K_M | 4.92 | 64.8% | 84.8% | 74.8% | 131 | 30.0 |
| llama3.1:8b-instruct | q6_K | 6.60 | 66.2% | 88.8% | 77.5% | 110 | 39.6 |
| llama3.1:8b-instruct | q8_0 | 8.54 | 65.8% | 88.4% | 77.1% | 91 | 50.7 |
| llama3.2:3b-instruct | q3_K_M | 1.69 | 53.0% | 76.4% | 64.7% | 260 | 11.3 |
| llama3.2:3b-instruct | q4_K_M | 2.02 | 56.4% | 81.6% | 69.0% | 236 | 13.4 |
| llama3.2:3b-instruct | q6_K | 2.64 | 56.2% | 82.0% | 69.1% | 211 | 17.0 |
| llama3.2:3b-instruct | q8_0 | 3.42 | 55.4% | 81.2% | 68.3% | 168 | 20.9 |
| phi3.5:3.8b-mini-instruct | q3_K_M | 1.96 | 65.0% | 85.2% | 75.1% | 230 | 13.1 |
| phi3.5:3.8b-mini-instruct | q4_K_M | 2.39 | 69.0% | 88.4% | 78.7% | 208 | 15.3 |
| phi3.5:3.8b-mini-instruct | q6_K | 3.14 | 69.8% | 88.0% | 78.9% | 183 | 19.2 |
| phi3.5:3.8b-mini-instruct | q8_0 | 4.06 | 69.6% | 88.8% | 79.2% | 143 | 25.6 |
| qwen2.5:3b-instruct | q3_K_M | 1.59 | 51.0% | 57.2% | 54.1% | 245 | 2.2 |
| qwen2.5:3b-instruct | q4_K_M | 1.93 | 63.2% | 87.6% | 75.4% | 220 | 12.8 |
| qwen2.5:3b-instruct | q6_K | 2.54 | 68.6% | 87.6% | 78.1% | 193 | 15.9 |
| qwen2.5:3b-instruct | q8_0 | 3.29 | 67.4% | 86.4% | 76.9% | 163 | 20.0 |
| qwen2.5:7b-instruct | q3_K_M | 3.81 | 71.2% | 90.4% | 80.8% | 154 | 25.5 |
| qwen2.5:7b-instruct | q4_K_M | 4.68 | 72.6% | 91.6% | 82.1% | 137 | 28.4 |
| qwen2.5:7b-instruct | q6_K | 6.25 | 71.8% | 90.8% | 81.3% | 118 | 3.9 |
| qwen2.5:7b-instruct | q8_0 | 8.10 | 71.6% | 90.8% | 81.2% | 95 | 52.4 |

**Q4_K_M against Q8_0**, averaged over the 6 models: **99.2%** of the quiz accuracy (97.0% to 101.1%), **1.42x** the decode speed (1.35x to 1.46x), at **58%** of the file size. For these models, Q4_K_M is the sensible default.

Q3_K_M is where it breaks, and not evenly: Qwen2.5-3B fell from 87.6% to 57.2% on GSM8K (one reply looped until Ollama stopped it, which counts as wrong), while Gemma 2 9B and Qwen2.5-7B barely moved. Test a small model at Q3 before trusting it.

Caveats: one run per setting at temperature 0; 750 questions, so a standard error of about 1.5 points; load times depend on the disk cache and are not comparable between rows. Per-model replies and timings: [results/bench/](results/bench/), summary: [results/bench_summary.json](results/bench_summary.json) ([bench/summarize.py](bench/summarize.py)).

## How it works

```
terminal (Typer + Rich) -> commands/chat.py, ask.py, agent.py -> llm.py / agent.py -> Ollama server
                                      |                               |
                                history.py (SQLite ~/.q/history.db)   tools.py (files, web, shell)
```

The model has no memory. Every turn, Q sends the whole conversation so far; the history *is* the memory. That is why long chats get slower and why context length matters.

## Safety

`q agent` file tools can only read inside the folder Q was started in. Every path is resolved (following symlinks and `..`) and refused if it lands outside that folder. `run_shell` asks y/N before every command, defaults to No, and is denied outright unless the agent command has set up the prompt (fail closed). Once you approve a command it runs with your permissions, so read it first. Pages fetched with `web_fetch` can contain prompt injection; the y/N prompt is the guard.

## Development

```bash
uv run pytest      # tests mock Ollama, so no model is needed
uv run ruff check .
```

## Roadmap

- [x] Streaming chat with history and slash commands
- [x] `q ask` with `-f` for text and PDF files
- [x] Sandboxed file tools with tests
- [x] `q agent`: tool-calling loop (read, list, search files; web fetch; shell with confirmation)
- [x] `q find`: search a folder with BM25 (written from scratch, no extra dependencies)
- [x] `q sql`: SQL-Sathi as a Q4_K_M GGUF through Ollama, 67.0% execution accuracy on Spider dev
- [x] `q img`: local images with SD-Turbo (optional extra), 0.09 s warm on an RX 7900 XTX
- [x] `q bench`: Q4_K_M keeps 99% of Q8_0 accuracy at 1.4x the speed (6 models)
- [x] Publish to PyPI (`pipx install q-local`)

## License

MIT
