"""The painterly drawing kinds: curves, blobs, strokes, gradients, glows, opacity, blur."""

from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from studio.backends.imagegen import ArtworkPlan, DrawingOperation, PillowImageBackend, catmull_rom


def render(*operations: dict, background: str = "#808080", size: int = 128) -> Image.Image:
    plan = ArtworkPlan.model_validate(
        {"title": "T", "artist_note": "n", "composition": "c", "background": background,
         "operations": list(operations)}
    )
    return Image.open(BytesIO(PillowImageBackend().render(plan, size))).convert("RGB")


def grey(image: Image.Image, x: int, y: int) -> int:
    return image.convert("L").getpixel((x, y))


@pytest.mark.parametrize(
    "direction, start, end",
    [("down", (64, 2), (64, 125)), ("up", (64, 125), (64, 2)),
     ("right", (2, 64), (125, 64)), ("left", (125, 64), (2, 64)),
     ("diagonal", (2, 2), (125, 125))],
)
def test_gradient_fades_from_fill_to_fill2_in_its_direction(direction, start, end) -> None:
    image = render({"kind": "gradient", "points": [[0, 0], [1000, 1000]], "fill": "#ffffff",
                    "fill2": "#000000", "direction": direction})
    assert grey(image, *start) > 230 and grey(image, *end) < 25


def test_glow_fades_out_completely_at_its_edge() -> None:
    image = render({"kind": "glow", "points": [[0, 0], [1000, 1000]], "fill": "#ffffff"},
                   background="#000000")
    assert grey(image, 64, 64) > 230          # bright centre
    assert grey(image, 64, 4) < 20            # gone by the edge: no ring
    assert 40 < grey(image, 64, 32) < 200     # a soft falloff in between


def test_opacity_blends_with_what_is_underneath() -> None:
    image = render({"kind": "rectangle", "points": [[0, 0], [1000, 1000]], "fill": "#ffffff",
                    "opacity": 0.5}, background="#000000")
    assert 120 < grey(image, 64, 64) < 135


def test_blur_softens_a_hard_edge() -> None:
    op = {"kind": "rectangle", "points": [[0, 0], [500, 1000]], "fill": "#ffffff"}
    sharp = render(op, background="#000000")
    soft = render({**op, "blur": 10}, background="#000000")
    assert grey(sharp, 66, 64) < 10 and grey(soft, 66, 64) > 40


def test_blob_and_stroke_and_curve_paint_something() -> None:
    for op in (
        {"kind": "blob", "points": [[200, 200], [800, 250], [700, 800], [250, 700]], "fill": "#ffffff"},
        {"kind": "stroke", "points": [[100, 500], [500, 400], [900, 500]], "fill": "#ffffff", "width": 24},
        {"kind": "curve", "points": [[100, 500], [500, 400], [900, 500]], "fill": "#ffffff", "width": 8},
    ):
        image = render(op, background="#000000")
        assert max(image.convert("L").getdata()) > 200, op["kind"]


def test_rendering_is_the_same_every_time() -> None:
    op = {"kind": "stroke", "points": [[100, 500], [500, 400], [900, 500]], "fill": "#3366aa", "width": 24}
    assert render(op).tobytes() == render(op).tobytes()


def test_spline_passes_through_its_points() -> None:
    points = [(0.0, 0.0), (10.0, 5.0), (20.0, 0.0)]
    curve = catmull_rom(points)
    for point in points:
        assert any(abs(x - point[0]) < 1e-6 and abs(y - point[1]) < 1e-6 for x, y in curve)


@pytest.mark.parametrize(
    "op",
    [
        {"kind": "gradient", "points": [[0, 0], [10, 10]]},  # no colour at all
        {"kind": "blob", "points": [[0, 0], [10, 10], [20, 20], [30, 30]] * 9, "fill": "#ffffff"},  # too many points
        {"kind": "stroke", "points": [[0, 0], [10, 10]]},
        {"kind": "glow", "points": [[0, 0], [10, 10]], "fill": "#fff", "opacity": 0.5},
        {"kind": "curve", "points": [[0, 0], [10, 10]], "fill": "#ffffff", "opacity": 0},
        {"kind": "curve", "points": [[0, 0], [10, 10]], "fill": "#ffffff", "blur": 99},
    ],
)
def test_invalid_painterly_operations_are_rejected(op) -> None:
    with pytest.raises(ValidationError):
        DrawingOperation.model_validate(op)


def test_old_plans_still_render_the_same_kinds() -> None:
    image = render({"kind": "rectangle", "points": [[0, 0], [500, 500]], "fill": "#ff0000"},
                   {"kind": "line", "points": [[0, 1000], [1000, 0]], "fill": "#00ff00", "width": 4})
    assert image.getpixel((20, 20))[0] > 240


def test_small_slips_are_repaired_not_rejected() -> None:
    blob = DrawingOperation.model_validate(
        {"kind": "blob", "points": [[0, 0], [10, 0], [5, 9]], "outline": "#112233"}
    )
    assert blob.fill == "#112233"
    ellipse = DrawingOperation.model_validate(
        {"kind": "ellipse", "points": [[100, 400], [300, 200], [250, 600]], "fill": "#ffffff"}
    )
    assert ellipse.points == [(100, 200), (300, 600)]


def test_the_canvas_colour_reaches_a_backdrop_gradient() -> None:
    from studio.actions.artwork_generation import apply_canvas_colour

    plan = ArtworkPlan.model_validate(
        {"title": "T", "artist_note": "n", "composition": "c", "background": "#000000",
         "operations": [
             {"kind": "gradient", "points": [[0, 0], [1000, 900]], "fill": "#e0e0e0", "fill2": "#202020"},
             {"kind": "rectangle", "points": [[100, 100], [300, 300]], "fill": "#e0e0e0"},
         ]}
    )
    painted = apply_canvas_colour(plan, "#3366aa")
    assert painted.background == "#3366aa"
    assert painted.operations[0].fill == "#3366aa" and painted.operations[0].fill2 == "#202020"
    assert painted.operations[1].fill == "#e0e0e0"  # a small shape keeps its colour


def _fit_plan(operations):
    from studio.backends.imagegen import ArtworkPlan

    return ArtworkPlan.model_validate(
        {"title": "T", "artist_note": "n", "composition": "c", "background": "#101010",
         "operations": operations}
    )


def test_pixel_coordinates_are_scaled_to_the_grid() -> None:
    from studio.actions.artwork_generation import fit_to_canvas

    plan = fit_to_canvas(_fit_plan([
        {"kind": "ellipse", "points": [[0, 0], [512, 512]], "fill": "#ff0000"},
    ]))
    assert [list(p) for p in plan.operations[0].points] == [[0, 0], [1000, 1000]]


def test_shapes_crammed_at_the_top_are_spread_down_but_backdrops_stay() -> None:
    from studio.actions.artwork_generation import fit_to_canvas

    plan = fit_to_canvas(_fit_plan([
        {"kind": "gradient", "points": [[0, 0], [1000, 1000]], "fill": "#000000", "fill2": "#ffffff"},
        {"kind": "ellipse", "points": [[100, 50], [900, 300]], "fill": "#ff0000"},
        {"kind": "rectangle", "points": [[200, 300], [800, 500]], "fill": "#00ff00"},
    ]))
    assert [list(p) for p in plan.operations[0].points] == [[0, 0], [1000, 1000]]
    ys = [p[1] for op in plan.operations[1:] for p in op.points]
    assert min(ys) == 50 and max(ys) == 940
    assert [p[0] for p in plan.operations[1].points] == [100, 900]  # x untouched


def test_a_balanced_plan_is_left_alone() -> None:
    from studio.actions.artwork_generation import fit_to_canvas

    plan = _fit_plan([
        {"kind": "ellipse", "points": [[100, 100], [400, 400]], "fill": "#ff0000"},
        {"kind": "rectangle", "points": [[600, 600], [900, 900]], "fill": "#00ff00"},
    ])
    assert fit_to_canvas(plan) is plan


def test_a_two_point_blob_or_polygon_becomes_a_box_shape() -> None:
    from studio.backends.imagegen import DrawingOperation

    blob = DrawingOperation.model_validate({"kind": "blob", "points": [[0, 0], [100, 100]], "fill": "#ff0000"})
    polygon = DrawingOperation.model_validate({"kind": "polygon", "points": [[0, 0], [100, 100]], "fill": "#ff0000"})
    assert blob.kind == "ellipse" and polygon.kind == "rectangle"
