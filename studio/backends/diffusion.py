"""Paint over the artist's sketch with a local diffusion model (img2img).

The artist still composes every picture: its drawing plan is rendered with
Pillow first, and that sketch fixes the layout and colours. A Stable Diffusion
1.5 model then paints over it, adding form, light, and texture, guided by the
artist's own title and composition. ``strength`` sets how far the painting may
depart from the sketch.

The model is loaded for each painting and released afterwards, like the Ollama
models (keep_alive 0), so only one heavy model holds the GPU at a time. Torch
and diffusers are optional dependencies, imported only when this backend runs.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import os
import sys
import time
from io import BytesIO
from typing import TYPE_CHECKING, Any

from PIL import Image

from .imagegen import ArtworkPlan, ImageBackend, PillowImageBackend

if TYPE_CHECKING:
    from ..config import DiffusionConfig

LOGGER = logging.getLogger(__name__)
# Stable Diffusion 1.5 paints at 512 pixels; other sizes are resized around it.
NATIVE_SIZE = 512
# A painting this dark everywhere is the half-precision failure of some GPUs.
BLACK_LEVEL = 8
MAX_PROMPT_CHARS = 300
# Free GPU memory the normal painting mode needs (it peaks near 2.6 GB). Less than
# this, even after waiting for the LLM to let go of the GPU, means low-memory mode.
GPU_MEMORY_NEEDED = int(2.8 * 1024**3)
GPU_WAIT_SECONDS = 30
# Memory Windows can still hand out (RAM plus page file) for loading the model.
# Below this, loading crashes the whole process inside torch instead of raising.
RAM_NEEDED = int(3 * 1024**3)


class DiffusionUnavailableError(RuntimeError):
    """The diffusion backend cannot run on this machine as configured."""


class OutOfGpuMemoryError(DiffusionUnavailableError):
    """The GPU ran out of memory even in low-memory mode."""


SURFACE_WORDS = {"paper": "on textured paper", "canvas": "on canvas, visible weave"}


def painting_prompt(plan: ArtworkPlan, style: str) -> str:
    """What to paint, in the artist's own words, first (CLIP reads ~77 tokens).

    A plan with a subject is painted as that subject in the artist's chosen
    medium; the house style is left out then, so the medium is the artist's. Older
    plans without one are painted from title and composition plus the house style.
    """
    if plan.subject:
        # The sketch's fine texture is mostly repainted, so the surface is named:
        # it is what makes the painting show paper grain or canvas weave.
        surface = SURFACE_WORDS.get(plan.surface, "")
        words = ", ".join(part for part in (plan.subject, plan.medium, surface) if part)
        return words[:MAX_PROMPT_CHARS]
    words = f"{plan.title}. {plan.composition}"
    return f"{words[:MAX_PROMPT_CHARS]}, {style}".strip(", ")


def plan_seed(plan: ArtworkPlan) -> int:
    """The same plan always paints the same picture."""
    digest = hashlib.sha256(plan.model_dump_json().encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def looks_black(image: Image.Image) -> bool:
    return max(high for _, high in image.convert("RGB").getextrema()) <= BLACK_LEVEL


class DiffusionImageBackend:
    """Render a plan's sketch with Pillow, then paint over it with a diffusion model."""

    def __init__(self, config: DiffusionConfig, sketcher: ImageBackend | None = None):
        self.config = config
        self.sketcher = sketcher or PillowImageBackend()
        # Set once half precision has painted black on this machine.
        self._half_precision_failed = False

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        if not 64 <= size <= 1024:
            raise ValueError("Image size must be between 64 and 1024 pixels.")
        with Image.open(BytesIO(self.sketcher.render(plan, NATIVE_SIZE))) as sketch:
            sketch = sketch.convert("RGB")
        try:
            painting = self.paint(sketch, painting_prompt(plan, self.config.style), plan_seed(plan))
        except DiffusionUnavailableError as error:
            # Keep the artist's work as a sketch rather than losing it; doctor
            # (and the Health tab) report a missing painter.
            LOGGER.warning("%s Saving the sketch unpainted.", error)
            return self.sketcher.render(plan, size)
        if painting.size != (size, size):
            painting = painting.resize((size, size), Image.Resampling.LANCZOS)
        output = BytesIO()
        painting.save(output, format="PNG", optimize=True)
        return output.getvalue()

    def paint(self, sketch: Image.Image, prompt: str, seed: int) -> Image.Image:
        """Paint over ``sketch``.

        Falls back to low-memory mode when the GPU is busy or runs out of memory,
        and to full precision if half precision paints black.
        """
        torch = _import_torch()
        if not wait_for_free_ram():
            raise DiffusionUnavailableError(
                "Not enough free memory to paint (the model needs about "
                f"{RAM_NEEDED / 1024**3:.0f} GB); close programs or pause OneDrive syncing."
            )
        use_half = (
            self.config.precision == "fp16"
            or (self.config.precision == "auto" and not self._half_precision_failed)
        ) and torch.cuda.is_available()
        if self.config.gpu_memory == "auto":
            low_memory = not wait_for_gpu_memory(torch)
        else:
            low_memory = self.config.gpu_memory == "low"
        painting = self._attempt(torch, sketch, prompt, seed, use_half, low_memory)
        if painting is None and not low_memory:
            LOGGER.warning("The GPU ran out of memory; painting again in low-memory mode.")
            low_memory = True
            painting = self._attempt(torch, sketch, prompt, seed, use_half, low_memory)
        if painting is None:
            raise OutOfGpuMemoryError("The GPU ran out of memory even in low-memory mode.")
        if use_half and self.config.precision == "auto" and looks_black(painting):
            LOGGER.warning("Half precision painted a black image; retrying in full precision.")
            self._half_precision_failed = True
            painting = self._run(torch, sketch, prompt, seed, half=False, low_memory=low_memory)
        return painting

    def _attempt(
        self, torch: Any, sketch: Image.Image, prompt: str, seed: int, half: bool, low_memory: bool
    ) -> Image.Image | None:
        """One painting, or None if the GPU ran out of memory (then freed again)."""
        out_of_memory = getattr(torch, "OutOfMemoryError", MemoryError)
        failed = False
        try:
            return self._run(torch, sketch, prompt, seed, half=half, low_memory=low_memory)
        except out_of_memory:
            failed = True
        # Freed only here, outside the except block: until then the error's traceback
        # keeps the pipeline (and its GPU memory) alive, and the LLM could not load.
        if failed:
            release_gpu_memory(torch)
        return None

    def _run(
        self,
        torch: Any,
        sketch: Image.Image,
        prompt: str,
        seed: int,
        half: bool,
        low_memory: bool = False,
    ) -> Image.Image:
        pipe = self._load(torch, half, low_memory)
        try:
            generator = torch.Generator("cpu").manual_seed(seed)
            result = pipe(
                prompt=prompt,
                negative_prompt=self.config.negative or None,
                image=sketch,
                strength=self.config.strength,
                num_inference_steps=self.config.steps,
                guidance_scale=self.config.guidance,
                generator=generator,
                # In half precision, stop before decoding: see _decode_full_precision.
                output_type="latent" if half else "pil",
            )
            if not half:
                return result.images[0].convert("RGB")
            if not low_memory:
                return self._decode_full_precision(torch, pipe, result.images)
            latents = result.images.to("cpu")
            scaling = pipe.vae.config.scaling_factor
        finally:
            del pipe
            release_gpu_memory(torch)
        return self._decode_separately(torch, latents, scaling)

    def _decode_separately(self, torch: Any, latents: Any, scaling: float) -> Image.Image:
        """Low-memory mode's decode: a separate full-precision VAE.

        The offloaded pipeline's own VAE cannot be switched to full precision
        (its weights are streamed in half precision), and in half it paints black
        on a GTX 1650. It runs on the GPU, which the pipeline has just freed: on
        the CPU its working memory (over a gigabyte) can exhaust a laptop's RAM.
        """
        from diffusers import AutoencoderKL
        from diffusers.image_processor import VaeImageProcessor

        vae = _from_pretrained(
            AutoencoderKL.from_pretrained, self.config.model, subfolder="vae", dtype=torch.float32
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            vae.to(device)
            with torch.no_grad():
                decoded = vae.decode(latents.to(device, torch.float32) / scaling).sample
            image = VaeImageProcessor(vae_scale_factor=8).postprocess(
                decoded.cpu(), output_type="pil"
            )[0]
        finally:
            del vae
            release_gpu_memory(torch)
        return image.convert("RGB")

    @staticmethod
    def _decode_full_precision(torch: Any, pipe: Any, latents: Any) -> Image.Image:
        """Turn latents into a picture with the VAE in full precision.

        The VAE decoder overflows in half precision on some GPUs (a black image on
        a GTX 1650). It is small, so running just this step in fp32 costs about
        300 MB, unlike repainting everything in fp32, which needs twice the RAM.
        """
        pipe.vae.to(torch.float32)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.no_grad():
            decoded = pipe.vae.decode(
                latents.to(device, torch.float32) / pipe.vae.config.scaling_factor
            ).sample
        image = pipe.image_processor.postprocess(decoded.float(), output_type="pil")[0]
        return image.convert("RGB")

    def _load(self, torch: Any, half: bool, low_memory: bool = False) -> Any:
        try:
            from diffusers import LCMScheduler, StableDiffusionImg2ImgPipeline
        except ImportError as error:
            raise DiffusionUnavailableError(
                "The diffusers backend needs extra packages: "
                "pip install -e .[diffusion] (and a CUDA build of torch for a GPU)."
            ) from error
        dtype = torch.float16 if half else torch.float32
        if torch.cuda.is_available():
            # On GTX 16xx cards the default half-precision convolution kernels
            # return NaN (a black image); letting cuDNN benchmark and pick its
            # kernels avoids them. Harmless on other GPUs.
            torch.backends.cudnn.benchmark = True
        pipe = _from_pretrained(
            StableDiffusionImg2ImgPipeline.from_pretrained,
            self.config.model,
            dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        if self.config.lora:
            pipe.load_lora_weights(self.config.lora, weight_name=self.config.lora_weight_name)
            pipe.fuse_lora()
            # The LoRA is now merged into the weights; drop its separate copy, which
            # otherwise stays loaded and fills a 4 GB GPU.
            pipe.unload_lora_weights()
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        if torch.cuda.is_available():
            if low_memory:
                # Streams each layer to the GPU as it runs: under 1 GB, but slower.
                # (Attention slicing on top of it paints NaN on a GTX 1650.)
                pipe.enable_sequential_cpu_offload()
                return pipe
            if self.config.cpu_offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            pipe.enable_attention_slicing()
        return pipe


def _from_pretrained(loader: Any, model: str, **kwargs: Any) -> Any:
    """Load from the local cache first, downloading only if the files are missing.

    Checking the Hub on every painting is slow on a weak connection and can hang.
    The fp16 variant is preferred (half the download; upcast when running in fp32).
    """
    last_error: Exception | None = None
    for local_only in (True, False):
        for variant in ("fp16", None):
            options = {**kwargs, "local_files_only": local_only}
            if variant:
                options["variant"] = variant
            try:
                return loader(model, **options)
            except (OSError, ValueError) as error:
                last_error = error
    assert last_error is not None
    raise last_error


def wait_for_gpu_memory(torch: Any, needed: int = GPU_MEMORY_NEEDED) -> bool:
    """Wait briefly for enough free GPU memory; False means use low-memory mode.

    The LLM runs on the same GPU and unloads just after its last answer, so the
    memory is often still in use for a few seconds when the painter starts.
    """
    if not torch.cuda.is_available():
        return True
    mem_get_info = getattr(torch.cuda, "mem_get_info", None)
    if mem_get_info is None:
        return True
    deadline = time.monotonic() + GPU_WAIT_SECONDS
    while True:
        free, total = mem_get_info()
        if free >= needed:
            return True
        if total < needed or time.monotonic() >= deadline:
            LOGGER.warning(
                "Only %.1f GB of GPU memory is free; painting in low-memory mode.", free / 1024**3
            )
            return False
        time.sleep(1)


def available_memory() -> int | None:
    """Bytes the system can still commit (RAM plus page file), or None if unknown."""
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, OSError, ValueError):
            return None
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("memory_load", ctypes.c_ulong),
            ("total_physical", ctypes.c_ulonglong),
            ("available_physical", ctypes.c_ulonglong),
            ("total_page_file", ctypes.c_ulonglong),
            ("available_page_file", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("available_virtual", ctypes.c_ulonglong),
            ("available_extended_virtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.available_page_file


def wait_for_free_ram(needed: int = RAM_NEEDED) -> bool:
    """Wait briefly for enough free memory to load the model; False if there is not."""
    deadline = time.monotonic() + GPU_WAIT_SECONDS
    while True:
        available = available_memory()
        if available is None or available >= needed:
            return True
        if time.monotonic() >= deadline:
            LOGGER.warning(
                "Only %.1f GB of memory is free; not loading the painter.", available / 1024**3
            )
            return False
        time.sleep(1)


def release_gpu_memory(torch: Any) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise DiffusionUnavailableError(
            "The diffusers backend needs PyTorch: pip install -e .[diffusion]"
        ) from error
    return torch
