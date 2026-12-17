"""The artist asked to paint with textures: marks inside shapes, and paper or canvas."""

from io import BytesIO

import pytest
from PIL import Image, ImageChops, ImageStat

from studio.actions.artwork_generation import plan_reply_schema
from studio.backends.diffusion import painting_prompt
from studio.backends.imagegen import ArtworkPlan, PillowImageBackend


def plan(texture: str = "none", surface: str = "none", **extra) -> ArtworkPlan:
    return ArtworkPlan.model_validate({
        "title": "Test", "artist_note": "n", "composition": "c", "background": "#e8e0d0",
        "surface": surface, **extra,
        "operations": [{"kind": "ellipse", "points": [[200, 200], [800, 800]],
                        "fill": "#c06040", "texture": texture}],
    })


def render(artwork: ArtworkPlan) -> Image.Image:
    return Image.open(BytesIO(PillowImageBackend().render(artwork, 128))).convert("RGB")


def variation_inside(image: Image.Image) -> float:
    """How much the colour varies in the middle of the ellipse (0 for a flat fill)."""
    return max(ImageStat.Stat(image.crop((48, 48, 80, 80))).stddev)


@pytest.mark.parametrize("texture", ["grain", "hatching", "crosshatch", "stipple"])
def test_a_texture_marks_the_inside_of_its_shape(texture: str) -> None:
    flat, textured = render(plan()), render(plan(texture))
    assert variation_inside(flat) < 1
    assert variation_inside(textured) > 3
    # Outside the shape the canvas is untouched.
    assert ImageChops.difference(flat.crop((0, 0, 16, 16)), textured.crop((0, 0, 16, 16))).getbbox() is None
    assert textured.tobytes() == render(plan(texture)).tobytes()  # the same every render


@pytest.mark.parametrize("surface", ["paper", "canvas"])
def test_a_surface_covers_the_whole_picture(surface: str) -> None:
    flat, surfaced = render(plan()), render(plan(surface=surface))
    corner = (0, 0, 24, 24)  # background only
    assert max(ImageStat.Stat(surfaced.crop(corner)).stddev) > max(ImageStat.Stat(flat.crop(corner)).stddev)
    assert surfaced.tobytes() == render(plan(surface=surface)).tobytes()


def test_the_model_is_offered_textures_and_the_painter_is_told_the_surface() -> None:
    schema = plan_reply_schema()
    texture = schema["$defs"]["DrawingOperation"]["properties"]["texture"]
    assert set(texture["enum"]) == {"none", "grain", "hatching", "crosshatch", "stipple"}
    assert "surface" in schema["required"]
    assert "texture" in schema["$defs"]["DrawingOperation"]["required"]
    artwork = plan(surface="paper", subject="a fox in deep snow", medium="watercolour")
    assert painting_prompt(artwork, "house style") == "a fox in deep snow, watercolour, on textured paper"
    assert "textured" not in painting_prompt(plan(subject="a fox", medium="ink"), "house style")
