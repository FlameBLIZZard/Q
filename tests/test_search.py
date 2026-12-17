from typer.testing import CliRunner

from q import search
from q.cli import app

runner = CliRunner()


def make_folder(tmp_path):
    (tmp_path / "attention.md").write_text(
        "# Attention\nThe attention mask hides padding tokens.\nSoftmax turns scores into weights.\n"
    )
    (tmp_path / "cooking.txt").write_text("Boil the pasta for ten minutes. Add salt to the water.\n")
    (tmp_path / "code.py").write_text("def read_text(path):\n    return open(path).read()\n")
    hidden = tmp_path / ".git"
    hidden.mkdir()
    (hidden / "attention.md").write_text("attention attention attention")
    return tmp_path


def test_tokenize_splits_code_names_and_drops_stopwords():
    assert search.tokenize("The readText of read_text") == ["read", "text", "read", "text"]


def test_bm25_ranks_the_relevant_file_first(tmp_path):
    index = search.BM25Index.from_folder(make_folder(tmp_path))
    best = index.search("attention mask padding")[0][1]
    assert best.path.name == "attention.md"
    assert best.where == "line 1"
    assert index.search("pasta salt")[0][1].path.name == "cooking.txt"
    assert index.search("read text")[0][1].path.name == "code.py"


def test_skips_git_folder_and_unknown_words(tmp_path):
    index = search.BM25Index.from_folder(make_folder(tmp_path))
    assert all(".git" not in p.path.parts for p in index.passages)
    assert index.search("quantum") == []


def test_rare_words_count_more_than_common_ones():
    docs = [
        search.Passage(None, "line 1", t, search.tokenize(t))
        for t in ["model model model", "model rocm", "model", "model"]
    ]
    index = search.BM25Index(docs)
    assert index.idf["rocm"] > index.idf["model"]
    assert index.search("model rocm")[0][1].text == "model rocm"


def test_long_files_become_overlapping_passages(tmp_path):
    words = " ".join(f"w{i}" for i in range(300))
    (tmp_path / "long.txt").write_text(words)
    ps = search.passages_of(tmp_path / "long.txt")
    assert len(ps) == 3
    assert ps[1].text.split()[0] == f"w{search.WORDS_PER_PASSAGE - search.OVERLAP}"


def test_find_command(tmp_path):
    result = runner.invoke(app, ["find", "attention mask", str(make_folder(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "attention.md" in result.output
    assert "indexed in" in result.output
    assert runner.invoke(app, ["find", "quantum", str(tmp_path)]).exit_code == 1
