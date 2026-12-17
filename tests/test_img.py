"""q img without a GPU: the generator is replaced by a fake, so only Q's own logic is tested."""

from typer.testing import CliRunner

from q import img as imglib
from q.cli import app

runner = CliRunner()


class FakeImage:
    def __init__(self):
        self.saved_to = None

    def save(self, path):
        self.saved_to = path
        path.write_bytes(b"png")


class FakeGenerator:
    calls = []

    def __init__(self):
        self.device = "cuda"
        self.timing = imglib.Timing(load_s=1.0, last_s=0.09)

    def make(self, prompt, size=512, steps=1, seed=None):
        if size % 8:
            raise imglib.ImageError("Size must be a multiple of 8.")
        FakeGenerator.calls.append((prompt, size, steps, seed))
        return FakeImage()


def test_default_output_is_readable_and_unique(tmp_path):
    first = imglib.default_output("A red fox, in the SNOW!", tmp_path)
    assert first.name == "a-red-fox-in-the-snow.png"
    first.write_bytes(b"x")
    assert imglib.default_output("A red fox, in the SNOW!", tmp_path).name == "a-red-fox-in-the-snow-2.png"
    assert imglib.default_output("!!!", tmp_path).name == "image.png"


def test_img_command_saves_and_reports_time(monkeypatch, tmp_path):
    monkeypatch.setattr(imglib, "Generator", FakeGenerator)
    out = tmp_path / "fox.png"
    result = runner.invoke(app, ["img", "a fox", "-o", str(out), "--seed", "3"])
    assert result.exit_code == 0, result.output
    assert out.read_bytes() == b"png"
    assert FakeGenerator.calls[-1] == ("a fox", 512, 1, 3)
    assert "0.09 s" in result.output


def test_img_command_reports_bad_size(monkeypatch, tmp_path):
    monkeypatch.setattr(imglib, "Generator", FakeGenerator)
    result = runner.invoke(app, ["img", "a fox", "-o", str(tmp_path / "x.png"), "--size", "500"])
    assert result.exit_code == 1
    assert "multiple of 8" in result.output
