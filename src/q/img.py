"""Local image generation with SD-Turbo through Diffusers.

Torch and Diffusers are heavy and optional (`pip install q-local[img]`), so they are imported only
when an image is actually made. That keeps `q chat` fast and lets the tests run without a GPU.
"""

import os
import time
from dataclasses import dataclass
from pathlib import Path

MODEL_ID = os.environ.get("Q_IMG_MODEL", "stabilityai/sd-turbo")


class ImageError(RuntimeError):
    """Something a user can fix: missing extras, no GPU, bad size."""


@dataclass
class Timing:
    load_s: float = 0.0
    last_s: float = 0.0


def _rocm_friendly_env() -> None:
    # Fast kernel search on AMD (the exhaustive one can take minutes) and no surprise downloads.
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
    os.environ.setdefault("USE_HUB_KERNELS", "NO")


def _quiet_libraries() -> None:
    """Hide library chatter (progress bars, symlink and deprecation warnings): only the result shows."""
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")
    os.environ.setdefault("MIOPEN_LOG_LEVEL", "1")  # ROCm: no workspace warnings
    for module in ("diffusers", "transformers", "huggingface_hub", "torch"):
        warnings.filterwarnings("ignore", category=FutureWarning, module=module)
        warnings.filterwarnings("ignore", category=UserWarning, module=module)


class Generator:
    """Loads SD-Turbo once, then makes images. One step, no guidance: that is how SD-Turbo is trained."""

    def __init__(self, model_id: str = MODEL_ID, device: str | None = None):
        _rocm_friendly_env()
        _quiet_libraries()
        try:
            import torch
            from diffusers import AutoPipelineForText2Image
            from diffusers.utils import logging as diffusers_logging

            diffusers_logging.disable_progress_bar()
        except ImportError as err:  # pragma: no cover - depends on the environment
            raise ImageError(
                "q img needs PyTorch and Diffusers: pip install 'q-local[img]' "
                "(on AMD, install the ROCm build of PyTorch first)."
            ) from err
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.timing = Timing()
        t0 = time.perf_counter()
        kwargs = {"torch_dtype": dtype}
        if dtype == torch.float16:
            kwargs["variant"] = "fp16"
        self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self._sync()
        self.timing.load_s = time.perf_counter() - t0

    def _sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def make(self, prompt: str, size: int = 512, steps: int = 1, seed: int | None = None):
        if size % 8:
            raise ImageError("Size must be a multiple of 8.")
        gen = None
        if seed is not None:
            gen = self.torch.Generator(device=self.device).manual_seed(seed)
        t0 = time.perf_counter()
        image = self.pipe(
            prompt, num_inference_steps=steps, guidance_scale=0.0, height=size, width=size, generator=gen
        ).images[0]
        self._sync()
        self.timing.last_s = time.perf_counter() - t0
        return image


def default_output(prompt: str, folder: Path) -> Path:
    """A readable, unique file name from the prompt: 'a red fox' -> a-red-fox.png, a-red-fox-2.png, ..."""
    stem = "-".join("".join(c if c.isalnum() else " " for c in prompt.lower()).split()[:6]) or "image"
    path = folder / f"{stem}.png"
    n = 2
    while path.exists():
        path = folder / f"{stem}-{n}.png"
        n += 1
    return path
