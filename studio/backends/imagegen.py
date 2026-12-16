"""Validated drawing plans and lightweight local PNG rendering.

A plan is data, not code: a background colour and a list of bounded drawing
operations. Besides hard-edged primitives (line, rectangle, ellipse, polygon)
the artist has painterly ones: smooth curves and blobs, tapered brush strokes,
linear gradients and radial glows, and on any operation opacity (for layering
and glazing) and blur (for soft edges, atmosphere, and depth).
"""

from __future__ import annotations

import hashlib
import math
import random
from io import BytesIO
from typing import Annotated, Literal, Protocol

from PIL import Image, ImageChops, ImageDraw, ImageFilter
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Coordinate = Annotated[int, Field(strict=True, ge=0, le=1000)]
Point = tuple[Coordinate, Coordinate]
Color = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]

OperationKind = Literal[
    "line", "rectangle", "ellipse", "polygon", "curve", "blob", "stroke", "gradient", "glow"
]
# Kinds drawn through a list of points that the spline passes through.
SMOOTH_KINDS = {"curve", "blob", "stroke"}
# Kinds whose two points are the corners of a box.
BOX_KINDS = {"rectangle", "ellipse", "gradient", "glow"}
SPLINE_STEPS = 16
NEEDS_FILL = {"line", "curve", "stroke", "blob", "gradient", "glow"}


class DrawingOperation(BaseModel):
    """One bounded primitive; no executable code or arbitrary paths are accepted."""

    model_config = ConfigDict(extra="forbid")

    kind: OperationKind
    points: list[Point] = Field(min_length=2, max_length=32)
    fill: Color | None = None
    outline: Color | None = None
    width: int = Field(default=2, ge=1, le=32)
    fill2: Color | None = Field(
        default=None, description="second colour of a gradient or glow (where it fades to)"
    )
    direction: Literal["down", "up", "right", "left", "diagonal"] = Field(
        default="down", description="gradient only: which way fill fades into fill2"
    )
    opacity: float = Field(default=1.0, ge=0.05, le=1.0, description="1 opaque, 0.05 faint")
    blur: int = Field(default=0, ge=0, le=24, description="soften the edges (0 sharp)")

    @model_validator(mode="before")
    @classmethod
    def repair_small_slips(cls, data):
        """Fix slips a small model makes often, rather than rejecting the whole plan."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        kind, points = data.get("kind"), data.get("points")
        if not data.get("fill") and data.get("outline") and kind in NEEDS_FILL:
            data["fill"] = data["outline"]  # a line or blob given only an outline colour
        if kind in BOX_KINDS and isinstance(points, list) and len(points) > 2:
            try:  # extra corner points: use the box around all of them
                xs = [int(point[0]) for point in points]
                ys = [int(point[1]) for point in points]
                data["points"] = [[min(xs), min(ys)], [max(xs), max(ys)]]
            except (TypeError, ValueError, IndexError):
                pass
        if kind in {"blob", "polygon"} and isinstance(points, list) and len(points) == 2:
            # Two corners given for a rounded or closed shape: draw the shape in that box.
            data["kind"] = "ellipse" if kind == "blob" else "rectangle"
        return data

    @model_validator(mode="after")
    def validate_geometry(self) -> DrawingOperation:
        if self.kind in BOX_KINDS and len(self.points) != 2:
            raise ValueError(f"{self.kind} requires exactly two points")
        if self.kind in {"polygon", "blob"} and len(self.points) < 3:
            raise ValueError(f"{self.kind} requires at least three points")
        if self.kind in NEEDS_FILL and self.fill is None:
            raise ValueError(f"{self.kind} requires a fill color")
        if self.kind in {"rectangle", "ellipse", "polygon"} and self.fill is None and self.outline is None:
            raise ValueError("closed shapes require a fill or outline color")
        return self


MAX_PLAN_OPERATIONS = 64


class ArtworkPlan(BaseModel):
    """LLM-composed, data-only instructions for one original drawing."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=100)
    # What the picture shows, in plain words ("a cat asleep on a windowsill"), and
    # how it is made ("ink sketch"). The painter draws the subject; the shapes
    # below only give it a layout and colours. Empty in plans made before these
    # existed, which are painted from title and composition instead.
    subject: str = Field(default="", max_length=200)
    medium: str = Field(default="", max_length=100)
    artist_note: str = Field(min_length=1, max_length=500)
    composition: str = Field(min_length=1, max_length=500)
    background: Color
    operations: list[DrawingOperation] = Field(min_length=1, max_length=MAX_PLAN_OPERATIONS)

    @field_validator("title", "artist_note", "composition")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Text fields must not be blank.")
        return normalized

    @field_validator("subject", "medium")
    @classmethod
    def tidy_text(cls, value: str) -> str:
        return " ".join(value.split())


class ImageBackend(Protocol):
    """Render a validated artwork plan to PNG bytes."""

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        """Return a PNG image without writing to disk."""


def _rgb(colour: str) -> tuple[int, int, int]:
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]


def catmull_rom(points: list[tuple[float, float]], closed: bool = False) -> list[tuple[float, float]]:
    """A smooth curve passing through every point."""
    if len(points) < 3 and not closed:
        return list(points)
    pts = list(points)
    if closed:
        pts = [pts[-1], *pts, pts[0], pts[1]]
    else:
        pts = [pts[0], *pts, pts[-1]]
    curve: list[tuple[float, float]] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for step in range(SPLINE_STEPS):
            t = step / SPLINE_STEPS
            t2, t3 = t * t, t * t * t
            curve.append(
                tuple(
                    0.5
                    * (
                        2 * p1[k]
                        + (-p0[k] + p2[k]) * t
                        + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3
                    )
                    for k in (0, 1)
                )
            )
    if not closed:
        curve.append(points[-1])
    return curve


class PillowImageBackend:
    """Render generative artwork with Pillow and no model downloads."""

    SUPER_SAMPLE = 2

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        if not 64 <= size <= 1024:
            raise ValueError("Image size must be between 64 and 1024 pixels.")
        canvas_size = size * self.SUPER_SAMPLE
        image = Image.new("RGBA", (canvas_size, canvas_size), plan.background)
        for operation in plan.operations:
            layer = self._layer(operation, canvas_size)
            if operation.blur:
                layer = layer.filter(ImageFilter.GaussianBlur(operation.blur * self.SUPER_SAMPLE))
            if operation.opacity < 1:
                alpha = layer.getchannel("A").point(lambda v: round(v * operation.opacity))
                layer.putalpha(alpha)
            image = Image.alpha_composite(image, layer)
        image = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
        output = BytesIO()
        image.save(output, format="PNG", optimize=True)
        return output.getvalue()

    def _layer(self, operation: DrawingOperation, canvas_size: int) -> Image.Image:
        """Draw one operation on its own transparent layer."""
        layer = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        scale = (canvas_size - 1) / 1000
        points = [(x * scale, y * scale) for x, y in operation.points]
        width = operation.width * self.SUPER_SAMPLE
        kind = operation.kind
        if kind in BOX_KINDS:
            (x1, y1), (x2, y2) = points
            bounds = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        if kind == "line":
            draw.line(points, fill=operation.fill, width=width, joint="curve")
        elif kind in {"rectangle", "ellipse"}:
            shape = draw.rectangle if kind == "rectangle" else draw.ellipse
            shape(bounds, fill=operation.fill, outline=operation.outline, width=width)
        elif kind == "polygon":
            draw.polygon(points, fill=operation.fill, outline=operation.outline, width=width)
        elif kind == "curve":
            draw.line(catmull_rom(points), fill=operation.fill, width=width, joint="curve")
        elif kind == "blob":
            outline = catmull_rom(points, closed=True)
            draw.polygon(outline, fill=operation.fill, outline=operation.outline, width=width)
        elif kind == "stroke":
            self._stroke(draw, operation, catmull_rom(points), width)
        elif kind == "gradient":
            self._gradient(layer, operation, bounds)
        elif kind == "glow":
            self._glow(layer, operation, bounds)
        return layer

    @staticmethod
    def _stroke(draw: ImageDraw.ImageDraw, operation: DrawingOperation, path, width: int) -> None:
        """A tapered brush mark with a few bristle lines, the same every render."""
        seed = int(hashlib.sha256(repr(operation.points).encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        colour = _rgb(operation.fill or "#000000")
        count = len(path)
        for index, (x, y) in enumerate(path):
            taper = math.sin(math.pi * (index + 0.5) / count) if count > 1 else 1.0
            radius = max(1.0, width / 2 * (0.25 + 0.75 * taper))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=colour)
        for _ in range(3):  # bristles: thin darker and lighter lines along the stroke
            shade = rng.uniform(-28, 28)
            tone = tuple(max(0, min(255, round(c + shade))) for c in colour)
            offset = rng.uniform(-width / 3, width / 3)
            draw.line(
                [(x + offset, y + offset) for x, y in path],
                fill=tone,
                width=max(1, width // 6),
                joint="curve",
            )

    @staticmethod
    def _gradient(layer: Image.Image, operation: DrawingOperation, bounds) -> None:
        """Fill the box with fill fading into fill2 in the given direction."""
        x1, y1, x2, y2 = (round(v) for v in bounds)
        box_w, box_h = max(1, x2 - x1), max(1, y2 - y1)
        ramp = Image.linear_gradient("L")  # 256x256, 0 at the top to 255 at the bottom
        if operation.direction == "up":
            ramp = ramp.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        elif operation.direction == "right":  # rotating the top edge to the left side
            ramp = ramp.transpose(Image.Transpose.ROTATE_90)
        elif operation.direction == "left":
            ramp = ramp.transpose(Image.Transpose.ROTATE_270)
        elif operation.direction == "diagonal":  # top-left to bottom-right
            ramp = ImageChops.add(ramp, ramp.transpose(Image.Transpose.ROTATE_90), scale=2.0)
        ramp = ramp.resize((box_w, box_h), Image.Resampling.BILINEAR)
        start = Image.new("RGBA", (box_w, box_h), _rgb(operation.fill) + (255,))
        end_colour = operation.fill2 or operation.fill
        end = Image.new("RGBA", (box_w, box_h), _rgb(end_colour) + (255,))
        layer.paste(Image.composite(end, start, ramp), (x1, y1))

    @staticmethod
    def _glow(layer: Image.Image, operation: DrawingOperation, bounds) -> None:
        """A radial blend: fill at the centre fading to fill2 (or to nothing) at the edge."""
        x1, y1, x2, y2 = (round(v) for v in bounds)
        box_w, box_h = max(1, x2 - x1), max(1, y2 - y1)
        # Pillow's radial gradient is 0 at the centre but only 181 at the inscribed
        # circle; stretch it so the glow fades out completely at the ellipse edge.
        radial = Image.radial_gradient("L").point(lambda v: min(255, round(v * 255 / 181)))
        radial = radial.resize((box_w, box_h), Image.Resampling.BILINEAR)
        centre = Image.new("RGBA", (box_w, box_h), _rgb(operation.fill) + (255,))
        if operation.fill2:
            edge = Image.new("RGBA", (box_w, box_h), _rgb(operation.fill2) + (255,))
            blended = Image.composite(edge, centre, radial)
            mask = Image.new("L", (box_w, box_h), 0)
            ImageDraw.Draw(mask).ellipse((0, 0, box_w - 1, box_h - 1), fill=255)
        else:
            blended = centre
            mask = ImageChops.invert(radial)
            ellipse = Image.new("L", (box_w, box_h), 0)
            ImageDraw.Draw(ellipse).ellipse((0, 0, box_w - 1, box_h - 1), fill=255)
            mask = ImageChops.multiply(mask, ellipse)
        blended.putalpha(mask)
        # The layer is empty, so copy the pixels with their alpha as they are (pasting
        # with blended as its own mask would apply the transparency twice).
        layer.paste(blended, (x1, y1))


class StubImageBackend:
    """Create a visibly plain image for offline backend-contract tests."""

    def render(self, plan: ArtworkPlan, size: int) -> bytes:
        if not 64 <= size <= 1024:
            raise ValueError("Image size must be between 64 and 1024 pixels.")
        output = BytesIO()
        Image.new("RGB", (size, size), plan.background).save(output, format="PNG")
        return output.getvalue()


def create_image_backend(name: str, diffusion_config=None) -> ImageBackend:
    """Create a configured renderer or fail explicitly for unsupported backends."""
    if name == "pillow":
        return PillowImageBackend()
    if name == "stub":
        return StubImageBackend()
    if name == "diffusers":
        from ..config import DiffusionConfig
        from .diffusion import DiffusionImageBackend

        return DiffusionImageBackend(diffusion_config or DiffusionConfig())
    raise ValueError(
        f"Image backend {name!r} is not implemented. Choose 'pillow', 'diffusers', or 'stub'."
    )


def create_sketch_renderer(name: str) -> ImageBackend:
    """The fast renderer for checking plans before saving (novelty, visible change).

    A diffusion painting takes far too long to make for every try, so checks
    compare the artist's sketches; the stub stays a stub so tests stay fast.
    """
    return StubImageBackend() if name == "stub" else PillowImageBackend()
