import sqlite3

import pytest
from typer.testing import CliRunner

from q import llm
from q import sql as sqllib
from q.cli import app

runner = CliRunner()


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "music.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE singer (singer_id int, name text, country text)")
    con.executemany("INSERT INTO singer VALUES (?, ?, ?)", [(1, "Ana", "France"), (2, "Bo", "Japan")])
    con.commit()
    con.close()
    return path


def test_schema_and_prompt_match_training_format(db):
    s = sqllib.schema(db)
    assert s == "CREATE TABLE singer (singer_id int, name text, country text);"
    msgs = sqllib.messages(s, "How many singers?")
    assert msgs[0]["content"] == sqllib.SYSTEM
    assert msgs[1]["content"] == f"Database schema:\n{s}\n\nQuestion: How many singers?"


def test_extract_sql():
    assert sqllib.extract_sql("```sql\nSELECT 1;\n```\nThis counts.") == "SELECT 1"
    assert sqllib.extract_sql("SELECT  a\nFROM t; SELECT 2") == "SELECT a FROM t"


def test_queries_run_read_only(db):
    cols, rows = sqllib.run(db, "SELECT name FROM singer WHERE country = 'France'")
    assert cols == ["name"] and rows == [("Ana",)]
    with pytest.raises(sqllib.SQLError):
        sqllib.run(db, "DELETE FROM singer")


def test_sql_command(monkeypatch, db):
    monkeypatch.setattr(llm, "stream_chat", lambda *a, **k: iter(["SELECT count(*) FROM singer"]))
    result = runner.invoke(app, ["sql", "How many singers?", "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "SELECT count(*) FROM singer" in result.output
    assert "2" in result.output


def test_sql_command_missing_db(tmp_path):
    result = runner.invoke(app, ["sql", "x", "--db", str(tmp_path / "nope.db")])
    assert result.exit_code == 1
    assert "No such database" in result.output
