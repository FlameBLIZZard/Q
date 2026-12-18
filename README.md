# Q

A terminal assistant that chats with local LLMs through [Ollama](https://ollama.com). Everything runs on your own machine: no API keys, no data leaves your PC.

> Status: v0.1.0, on PyPI. Streaming chat, one-shot questions about files, saved history, a tool-using agent, folder search, text-to-SQL, local image generation and a quantization benchmark work.
>
> New to the code? Read [HOW_Q_WORKS.md](HOW_Q_WORKS.md): 17 short lessons, one per piece.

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
- [ ] `q bench`: speed vs quiz accuracy across quantizations
- [ ] Publish to PyPI

## License

MIT
