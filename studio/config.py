"""Configuration loading and validation."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DiffusionConfig(BaseModel):
    """The local diffusion model that paints over the artist's sketch (img2img)."""

    model_config = ConfigDict(extra="forbid")

    # Hugging Face repository of a Stable Diffusion 1.5-compatible model.
    model: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    # LCM-LoRA lets the model paint in a handful of steps; empty to turn it off.
    lora: str = "latent-consistency/lcm-lora-sdv1-5"
    # The weights file inside the LoRA repository (needed to load it offline).
    lora_weight_name: str = "pytorch_lora_weights.safetensors"
    # How much the model may change the sketch: 0 keeps it, 1 ignores it. High
    # enough that it paints the artist's subject, with the sketch guiding only
    # layout and colour; at 0.55 it kept the flat shapes and drew nothing.
    strength: float = Field(default=0.8, ge=0.1, le=0.95)
    steps: int = Field(default=6, ge=1, le=50)
    guidance: float = Field(default=1.5, ge=0, le=15)
    # Added to the prompt of older plans without a subject (newer plans name
    # their own medium); the artist's title and composition come first.
    style: str = "painterly illustration, rich light and shadow, detailed brushwork"
    negative: str = "text, letters, watermark, signature, blurry, deformed"
    # auto: half precision, falling back to full precision if it paints black
    # (some GTX 16xx cards do); fp32 uses more memory but always works.
    precision: Literal["auto", "fp16", "fp32"] = "auto"
    # Move parts of the model to the CPU between steps: slower, needs less VRAM.
    cpu_offload: bool = True
    # GPU memory use. low: stream the model layer by layer (under 1 GB, leaves room
    # for the LLM; on a 4 GB card about as fast). normal: whole parts at a time
    # (about 2.6 GB). auto: normal when that much is free, else low.
    gpu_memory: Literal["auto", "low", "normal"] = "auto"


class BackendConfig(BaseModel):
    """Backend choices for the studio's model interfaces."""

    model_config = ConfigDict(extra="forbid")

    llm: Literal["ollama", "openai_compatible", "stub"] = "stub"
    vision: Literal["ollama", "openai_compatible", "stub"] = "stub"
    image: Literal["diffusers", "comfyui", "pillow", "stub"] = "stub"
    llm_model: str = "qwen3:1.7b"
    # Ollama "think" flag: false disables hidden reasoning; null leaves the model default.
    llm_think: bool | None = None
    ollama_url: str = "http://localhost:11434"
    openai_base_url_env: str = "OPENAI_BASE_URL"
    openai_api_key_env: str = "OPENAI_API_KEY"
    request_timeout_seconds: float = Field(default=60, gt=0)
    max_output_tokens: int = Field(default=512, gt=0, le=8192)
    image_size: int = Field(default=512, ge=64, le=1024)
    vision_model: str = "llava"
    vision_timeout_seconds: float = Field(default=180, gt=0)
    vision_max_output_tokens: int = Field(default=256, gt=0, le=8192)
    vision_reasoning_effort: Literal["low", "medium", "high"] | None = None
    vision_ollama_url: str = "http://localhost:11434"
    vision_base_url_env: str = "VISION_API_BASE_URL"
    vision_api_key_env: str = "VISION_API_KEY"
    diffusion: DiffusionConfig = Field(default_factory=DiffusionConfig)


class SourcesConfig(BaseModel):
    """Public-source API and local inspiration settings."""

    model_config = ConfigDict(extra="forbid")

    local_inspiration_dir: str = "data/inspiration"
    max_items_per_seek: int = Field(default=3, ge=1, le=3)
    request_timeout_seconds: float = Field(default=20, gt=0)
    max_image_mb: float = Field(default=15, gt=0, le=100)
    wikipedia_user_agent: str = (
        "StudioAutonomousArtist/0.1 "
        "(local art research; https://www.mediawiki.org/wiki/API:Etiquette)"
    )
    wikipedia_language: str = "en"
    # web: search the open web first (DuckDuckGo), Wikipedia as the fallback.
    research_backend: Literal["web", "wikipedia"] = "wikipedia"
    web_user_agent: str = "StudioAutonomousArtist/0.1 (local art research)"


class ImageEmbeddingConfig(BaseModel):
    """Image feature extraction options."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["stub", "open_clip"] = "stub"
    model: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"


class MemoryConfig(BaseModel):
    """Local semantic memory settings."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["stub", "chroma"] = "stub"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = Field(default=5, ge=1, le=50)


class SchedulerConfig(BaseModel):
    """Tick timing and scheduling settings."""

    model_config = ConfigDict(extra="forbid")

    tick_min_minutes: float = Field(default=10, gt=0)
    tick_max_minutes: float = Field(default=30, gt=0)
    consolidation_interval: int = Field(default=20, ge=1)
    low_energy_threshold: float = Field(default=20, ge=0, le=100)

    @model_validator(mode="after")
    def validate_tick_range(self) -> "SchedulerConfig":
        if self.tick_min_minutes > self.tick_max_minutes:
            raise ValueError("tick_min_minutes must be <= tick_max_minutes")
        return self


class SafetyConfig(BaseModel):
    """Safety limits enforced by the scheduler."""

    model_config = ConfigDict(extra="forbid")

    require_human_approval: bool = False
    max_disk_gb: float = Field(default=10, gt=0)
    daily_caps: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_caps(self) -> "SafetyConfig":
        if any(cap < 0 for cap in self.daily_caps.values()):
            raise ValueError("daily caps must be non-negative")
        return self


class ReviewConfig(BaseModel):
    """Limits for critique, decision, and revision loops."""

    model_config = ConfigDict(extra="forbid")

    max_revisions: int = Field(default=3, ge=0, le=10)


class BehaviourConfig(BaseModel):
    """Habits that keep a small model from fixating; 0 turns a rule off.

    These only limit what the artist chooses for itself; you can still run any
    action by hand.
    """

    model_config = ConfigDict(extra="forbid")

    max_repeats: int = Field(default=3, ge=0, le=20)
    max_unreviewed_drafts: int = Field(default=3, ge=0, le=50)
    max_unstudied_sources: int = Field(default=3, ge=0, le=50)
    # Reflection waits until this many other things have happened since the last one.
    reflect_min_new_events: int = Field(default=3, ge=0, le=50)
    # After a failed connection, leave online actions alone this long (0: off).
    offline_retry_minutes: float = Field(default=15, ge=0, le=1440)
    # Boredom (see studio/boredom.py); boredom_decay 0 turns it off.
    boredom_decay: float = Field(default=0.85, ge=0, lt=1)
    boredom_window: int = Field(default=10, ge=1, le=50)
    boredom_limit: float = Field(default=0.45, gt=0, le=1)
    boredom_energy_penalty: float = Field(default=10.0, ge=0, le=50)
    fresh_action_bonus: float = Field(default=2.0, ge=0, le=20)


class StateConfig(BaseModel):
    """Initial state values."""

    model_config = ConfigDict(extra="forbid")

    starting_energy: float = Field(default=100, ge=0, le=100)


class StudioConfig(BaseModel):
    """Validated application configuration."""

    model_config = ConfigDict(extra="forbid")

    backends: BackendConfig = Field(default_factory=BackendConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    sources: SourcesConfig = Field(default_factory=SourcesConfig)
    image_embeddings: ImageEmbeddingConfig = Field(default_factory=ImageEmbeddingConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    behaviour: BehaviourConfig = Field(default_factory=BehaviourConfig)
    state: StateConfig = Field(default_factory=StateConfig)


def default_config_path() -> Path:
    """Return config.yaml in the current directory, or the package's project root."""
    local_path = Path.cwd() / "config.yaml"
    if local_path.is_file():
        return local_path
    return Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: Path | None = None) -> tuple[StudioConfig, Path]:
    """Load YAML configuration and return it with its resolved path."""
    config_path = (path or default_config_path()).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_file:
        raw_config = yaml.safe_load(config_file) or {}
    return StudioConfig.model_validate(raw_config), config_path
