"""Text-to-SQL with SQL-Sathi, a Qwen2.5-1.5B LoRA fine-tune, served by Ollama as a GGUF file.

The prompt must match the one SQL-Sathi was trained on: a fixed system message, then the database's
own CREATE TABLE statements, then the question. Change it and accuracy drops.
"""

import os
import re
import sqlite3
from pathlib import Path

from q import llm

MODEL = os.environ.get("Q_SQL_MODEL", "hf.co/AdityaBhoite/sql-sathi-qwen2.5-1.5b-lora:Q4_K_M")

SYSTEM = (
    "You are an expert SQL assistant. Given a SQLite database schema and a question, "
    "write one SQLite query that answers the question. Reply with the SQL only."
)


class SQLError(Exception):
    pass


def connect_readonly(db: Path) -> sqlite3.Connection:
    if not db.is_file():
        raise SQLError(f"No such database: {db}")
    # mode=ro: the generated query can never change the database, whatever the model writes.
    return sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)


def schema(db: Path) -> str:
    con = connect_readonly(db)
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        ).fetchall()
    except sqlite3.DatabaseError as err:
        raise SQLError(f"{db.name} is not a SQLite database.") from err
    finally:
        con.close()
    out = []
    for (sql,) in rows:
        sql = re.sub(r"[ \t]+", " ", sql.strip())
        sql = re.sub(r"\n\s*\n+", "\n", sql)
        out.append(sql.rstrip(";") + ";")
    return "\n".join(out)


def messages(schema_text: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Database schema:\n{schema_text}\n\nQuestion: {question}"},
    ]


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    m = _FENCE.search(text)
    sql = (m.group(1) if m else text).strip()
    if ";" in sql:
        sql = sql.split(";")[0]
    return " ".join(sql.split())


def generate(schema_text: str, question: str, model: str = MODEL) -> str:
    reply = "".join(llm.stream_chat(messages(schema_text, question), model, temperature=0.0))
    return extract_sql(reply)


def run(db: Path, sql: str, limit: int = 50) -> tuple[list[str], list[tuple]]:
    con = connect_readonly(db)
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        return cols, cur.fetchmany(limit)
    except sqlite3.Error as err:
        raise SQLError(f"The query failed: {err}") from err
    finally:
        con.close()
