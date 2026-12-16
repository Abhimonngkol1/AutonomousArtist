"""The diffusion painter, tested without torch or a model: the painting step is faked."""

from io import BytesIO

import pytest
from PIL import Image

from studio.backends.diffusion import (
    DiffusionImageBackend,
    looks_black,
    painting_prompt,
    plan_seed,
)
from studio.backends.imagegen import (
    ArtworkPlan,
    PillowImageBackend,
    StubImageBackend,
    create_image_backend,
    create_sketch_renderer,
)
from studio.config import DiffusionConfig

PLAN = ArtworkPlan.model_validate(
    {
        "title": "Harbour at Dusk",
        "artist_note": "n",
        "composition": "A low orange sun over dark water, boats as blue triangles.",
        "background": "#203050",
        "operations": [{"kind": "ellipse", "points": [[400, 300], [600, 500]], "fill": "#ff9900"}],
    }
)


class FakeTorch:
    class cuda:
        @staticmethod
        def is_available() -> bool:
            return True


def test_prompt_starts_with_the_artists_own_words() -> None:
    prompt = painting_prompt(PLAN, "painterly illustration")
    assert prompt.startswith("Harbour at Dusk. A low orange sun")
    assert prompt.endswith("painterly illustration")


def test_the_same_plan_paints_with_the_same_seed() -> None:
    other = PLAN.model_copy(update={"title": "Harbour at Dawn"})
    assert plan_seed(PLAN) == plan_seed(PLAN.model_copy())
    assert plan_seed(PLAN) != plan_seed(other)


def test_render_paints_over_the_pillow_sketch_and_returns_the_asked_size(monkeypatch) -> None:
    backend = DiffusionImageBackend(DiffusionConfig())
    seen = {}

    def fake_paint(sketch, prompt, seed):
        seen.update(size=sketch.size, prompt=prompt, centre=sketch.getpixel((256, 205)))
        return sketch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    monkeypatch.setattr("studio.backends.diffusion._import_torch", lambda: FakeTorch)
    monkeypatch.setattr(backend, "paint", fake_paint)
    image = Image.open(BytesIO(backend.render(PLAN, 256)))
    assert image.format == "PNG" and image.size == (256, 256)
    assert seen["size"] == (512, 512)  # painted at the model's native size
    assert seen["centre"][0] > 200  # the sketch carried the artist's orange sun
    assert "Harbour at Dusk" in seen["prompt"]


def test_half_precision_that_paints_black_falls_back_to_full_precision(monkeypatch) -> None:
    backend = DiffusionImageBackend(DiffusionConfig(precision="auto"))
    calls = []

    def fake_run(torch, sketch, prompt, seed, half):
        calls.append(half)
        return Image.new("RGB", (8, 8), "black" if half else "orange")

    monkeypatch.setattr("studio.backends.diffusion._import_torch", lambda: FakeTorch)
    monkeypatch.setattr(backend, "_run", fake_run)
    sketch = Image.new("RGB", (8, 8), "white")
    assert backend.paint(sketch, "p", 1).getpixel((0, 0)) == (255, 165, 0)
    assert calls == [True, False]
    backend.paint(sketch, "p", 1)  # remembered: goes straight to full precision
    assert calls == [True, False, False]


def test_without_torch_the_sketch_is_kept_instead_of_failing(monkeypatch) -> None:
    from studio.backends import diffusion

    def no_torch():
        raise diffusion.DiffusionUnavailableError("no torch here")

    backend = DiffusionImageBackend(DiffusionConfig())
    monkeypatch.setattr(diffusion, "_import_torch", no_torch)
    image = Image.open(BytesIO(backend.render(PLAN, 256)))
    assert image.size == (256, 256)
    assert image.getpixel((128, 102))[0] > 200  # the unpainted sketch's orange sun


def test_doctor_reports_the_painter(tmp_path, monkeypatch) -> None:
    from conftest import write_offline_config

    from studio import cli
    from studio.config import load_config
    from studio.db import Database

    config_path = write_offline_config(tmp_path / "config.yaml")
    text = config_path.read_text(encoding="utf-8").replace("image: pillow", "image: diffusers", 1)
    config_path.write_text(text, encoding="utf-8")
    config, _ = load_config(config_path)
    db = Database(tmp_path / "studio.db")
    real_find_spec = cli.importlib.util.find_spec

    def find_spec(name, *args):
        return None if name == "torch" else real_find_spec(name, *args)

    ok, hint = dict((n, (o, h)) for n, o, h in cli.collect_doctor_checks(config, db))["image backend"]
    assert ok == all(real_find_spec(name) for name in ("torch", "diffusers"))
    if ok:
        assert "stable-diffusion" in hint

    monkeypatch.setattr(cli.importlib.util, "find_spec", find_spec)
    checks = {name: (ok, hint) for name, ok, hint in cli.collect_doctor_checks(config, db)}
    ok, hint = checks["image backend"]
    assert not ok and "torch" in hint and ".venv" in hint


def test_black_detection() -> None:
    assert looks_black(Image.new("RGB", (4, 4), (3, 2, 1)))
    assert not looks_black(Image.new("RGB", (4, 4), (40, 2, 1)))


def test_backend_factory_and_sketch_renderer() -> None:
    assert isinstance(create_image_backend("diffusers"), DiffusionImageBackend)
    assert isinstance(create_sketch_renderer("diffusers"), PillowImageBackend)
    assert isinstance(create_sketch_renderer("pillow"), PillowImageBackend)
    assert isinstance(create_sketch_renderer("stub"), StubImageBackend)
    with pytest.raises(ValueError):
        create_image_backend("crayons")


def test_diffusion_settings_are_validated() -> None:
    with pytest.raises(ValueError):
        DiffusionConfig(strength=1.5)
    assert DiffusionConfig().model.startswith("stable-diffusion-v1-5/")


def test_develop_compares_sketches_not_the_saved_painting(tmp_path, monkeypatch) -> None:
    """With the painter on, a saved parent is a painting; develop must compare sketches."""
    from conftest import write_offline_config

    from studio.config import load_config
    from studio.db import Database
    from studio.scheduler import Scheduler

    config_path = write_offline_config(tmp_path / "config.yaml")
    text = config_path.read_text(encoding="utf-8").replace("image: pillow", "image: diffusers", 1)
    config_path.write_text(text, encoding="utf-8")
    config, _ = load_config(config_path)
    assert config.backends.image == "diffusers"
    scheduler = Scheduler(config, tmp_path, db=Database(tmp_path / "data" / "studio.db"))
    scheduler.initialize()

    def fake_paint(self, sketch, prompt, seed):  # a "painting" unlike its sketch
        return Image.new("RGB", sketch.size, (12, 200, 90))

    monkeypatch.setattr("studio.backends.diffusion._import_torch", lambda: FakeTorch)
    monkeypatch.setattr(DiffusionImageBackend, "paint", fake_paint)
    scheduler.run_tick(force_action="experiment")
    scheduler.run_tick(force_action="develop")
    develop = [e for e in scheduler.db.last_events(5) if e["action"] == "develop"][-1]
    assert develop["status"] == "ok", develop["error"]
    # Measured between sketches: not ~100% as painting-vs-sketch would be.
    assert develop["result"]["data"]["visible_change"] < 0.9
    # The artist's own sketch is kept beside each painting.
    for artwork in scheduler.db.list_artworks(limit=2):
        sketch = tmp_path / artwork["params"]["sketch_path"]
        assert sketch.is_file() and sketch.name.endswith("-sketch.png")
        assert Image.open(tmp_path / artwork["path"]).getpixel((5, 5)) == (12, 200, 90)
