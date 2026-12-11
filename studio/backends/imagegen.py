"""Validated drawing plans and lightweight local PNG rendering."""

from __future__ import annotations

from io import BytesIO
from typing import Annotated, Literal, Protocol

from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Coordinate = Annotated[int, Field(strict=True, ge=0, le=1000)]
Point = tuple[Coordinate, Coordinate]
Color = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]


class DrawingOperation(BaseModel):
    """One bounded primitive; no executable code or arbitrary paths are accepted."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["line", "rectangle", "ellipse", "polygon"]
    points: list[Point] = Field(min_length=2, max_length=32)
    fill: Color | None = None
    outline: Color | None = None
    width: int = Field(default=2, ge=1, le=32)

    @model_validator(mode="after")
    def validate_geometry(self) -> DrawingOperation:
        if self.kind in {"rectangle", "ellipse"} and len(self.points) != 2:
            raise ValueError(f"{self.kind} requires exactly two points")
        if self.kind == "polygon" and len(self.points) < 3:
            raise ValueError("polygon requires at least three points")
        if self.kind == "line" and self.fill is None:
            raise ValueError("line requires a fill color")
        if self.kind != "line" and self.fill is None and self.outline is None:
            raise ValueError("closed shapes require a fill or outline color")
        return self


class ArtworkPlan(BaseModel):
    """LLM-composed, data-only instructions for one original drawing."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=100)
    artist_note: str = Field(min_length=1, max_length=500)
    composition: str = Field(min_length=1, max_length=500)
    background: Color
    operations: list[DrawingOperation] = Field(min_length=1, max_length=64)

    @field_validator("title", "artist_note", "composition")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Text fields must not be blank.")
        return normalized


class ImageBackend(Protocol):
    """Render a validated artwork plan to PNG bytes."""

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        """Return a PNG image without writing to disk."""


class PillowImageBackend:
    """Render simple generative artwork with Pillow and no model downloads."""

    SUPER_SAMPLE = 2

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        if not 64 <= size <= 1024:
            raise ValueError("Image size must be between 64 and 1024 pixels.")

        canvas_size = size * self.SUPER_SAMPLE
        image = Image.new("RGB", (canvas_size, canvas_size), plan.background)
        draw = ImageDraw.Draw(image)

        def scale_points(points: list[Point]) -> list[tuple[int, int]]:
            return [
                (
                    round(x * (canvas_size - 1) / 1000),
                    round(y * (canvas_size - 1) / 1000),
                )
                for x, y in points
            ]

        for operation in plan.operations:
            points = scale_points(operation.points)
            width = operation.width * self.SUPER_SAMPLE
            if operation.kind == "line":
                draw.line(points, fill=operation.fill, width=width, joint="curve")
            elif operation.kind in {"rectangle", "ellipse"}:
                first, second = points
                bounds = (
                    min(first[0], second[0]),
                    min(first[1], second[1]),
                    max(first[0], second[0]),
                    max(first[1], second[1]),
                )
                shape = draw.rectangle if operation.kind == "rectangle" else draw.ellipse
                shape(
                    bounds,
                    fill=operation.fill,
                    outline=operation.outline,
                    width=width,
                )
            else:
                draw.polygon(
                    points,
                    fill=operation.fill,
                    outline=operation.outline,
                    width=width,
                )

        image = image.resize((size, size), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format="PNG", optimize=True)
        return output.getvalue()


class StubImageBackend:
    """Create a visibly plain image for offline backend-contract tests."""

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        if not 64 <= size <= 1024:
            raise ValueError("Image size must be between 64 and 1024 pixels.")
        output = BytesIO()
        Image.new("RGB", (size, size), plan.background).save(output, format="PNG")
        return output.getvalue()


def create_image_backend(name: str) -> ImageBackend:
    """Create a configured renderer or fail explicitly for unsupported backends."""
    if name == "pillow":
        return PillowImageBackend()
    if name == "stub":
        return StubImageBackend()
    raise ValueError(
        f"Image backend {name!r} is not implemented. Choose 'pillow' or 'stub'."
    )
