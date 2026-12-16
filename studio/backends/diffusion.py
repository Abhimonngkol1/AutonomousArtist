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


class DiffusionUnavailableError(RuntimeError):
    """The diffusion backend cannot run on this machine as configured."""


def painting_prompt(plan: ArtworkPlan, style: str) -> str:
    """The artist's own words first, then the house style (CLIP reads ~77 tokens)."""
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
        try:
            _import_torch()
        except DiffusionUnavailableError as error:
            # Keep the artist's work as a sketch rather than losing it; doctor
            # (and the Health tab) report the missing painter.
            LOGGER.warning("%s Saving the sketch unpainted.", error)
            return self.sketcher.render(plan, size)
        with Image.open(BytesIO(self.sketcher.render(plan, NATIVE_SIZE))) as sketch:
            sketch = sketch.convert("RGB")
        painting = self.paint(sketch, painting_prompt(plan, self.config.style), plan_seed(plan))
        if painting.size != (size, size):
            painting = painting.resize((size, size), Image.Resampling.LANCZOS)
        output = BytesIO()
        painting.save(output, format="PNG", optimize=True)
        return output.getvalue()

    def paint(self, sketch: Image.Image, prompt: str, seed: int) -> Image.Image:
        """Paint over ``sketch``, falling back to full precision if half paints black."""
        torch = _import_torch()
        use_half = (
            self.config.precision == "fp16"
            or (self.config.precision == "auto" and not self._half_precision_failed)
        ) and torch.cuda.is_available()
        painting = self._run(torch, sketch, prompt, seed, half=use_half)
        if use_half and self.config.precision == "auto" and looks_black(painting):
            LOGGER.warning("Half precision painted a black image; retrying in full precision.")
            self._half_precision_failed = True
            painting = self._run(torch, sketch, prompt, seed, half=False)
        return painting

    def _run(self, torch: Any, sketch: Image.Image, prompt: str, seed: int, half: bool) -> Image.Image:
        pipe = self._load(torch, half)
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
            if half:
                return self._decode_full_precision(torch, pipe, result.images)
            return result.images[0].convert("RGB")
        finally:
            del pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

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

    def _load(self, torch: Any, half: bool) -> Any:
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
        try:
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                self.config.model,
                dtype=dtype,
                variant="fp16",  # half the download; upcast when running in fp32
                safety_checker=None,
                requires_safety_checker=False,
            )
        except (OSError, ValueError):
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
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
            if self.config.cpu_offload:
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
            pipe.enable_attention_slicing()
        return pipe


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as error:
        raise DiffusionUnavailableError(
            "The diffusers backend needs PyTorch: pip install -e .[diffusion]"
        ) from error
    return torch
