# Studio: notes for Claude

Studio is an autonomous AI artist that runs entirely on one Windows laptop. It
reads, studies art, sketches, critiques, revises and publishes on its own. The
README has the full design; this file holds what is easy to get wrong.

## Machine
- GTX 1650 with 4 GB GPU memory, about 8 GB RAM (often only 1-2 GB free), slow internet.
- Ollama: `qwen3:1.7b` (LLM) and `moondream` (vision), both with `keep_alive: 0` so
  only one heavy model holds the GPU at a time.
- Painter: Stable Diffusion 1.5 img2img through diffusers, `backends.image: diffusers`,
  `gpu_memory: low` (sequential CPU offload, about 0.5 GB of GPU memory, 2-3 min a painting).
  Its model is in the Hugging Face cache (`~/.cache/huggingface`); it loads offline first.

## Running
- Use the project's Python: `.venv/Scripts/python.exe` (Python 3.13, torch 2.15 cu132).
  The system Python has no torch. `python -m studio ...` switches to `.venv` by itself.
  Set `STUDIO_NO_VENV_SWITCH=1` to stop that.
- `.venv/Scripts/*.exe` launchers (pip.exe and others) still point at the old OneDrive
  path. Use `python -m pip`, not `pip`.
- Set `PYTHONIOENCODING=utf-8` when output may contain Thai paths.
- Tests: `.venv/Scripts/python.exe -m pytest -q`. All must pass. `test_loop_runs_ticks_and_stops`
  can fail once under heavy load (timing); rerun it.
- Panel: `python -m studio ui`. Health check: `python -m studio doctor`.
- Try risky things on a scratch copy: copy `config.yaml` and `data/` to a temp folder,
  set `image: pillow` there, then run
  `python -m studio --config <copy>/config.yaml tick --force-action experiment`.

## Rules
- Spec: free and local tools only, minimal dependencies, no LangChain, swappable
  backends, stubs keep everything testable, secrets only from environment variables.
- Never put the project back inside OneDrive. The Desktop and Documents folders are
  OneDrive folders on this laptop. OneDrive syncing `.venv` used about 10 GB of memory
  and made torch and Ollama crash.
- Work on branch `phase-4`. Commit messages end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- No motif library: each work starts fresh. Guidance on how to compose is fine; storing
  and reusing past content is not.

## Watchdog
The user asked Claude Code to keep checking the running studio and act on what goes
wrong. Each check:
1. Run `python -m studio health --last 100`. Compare with the last check (the
   watchdog log below) so the same events are not handled twice.
2. For each problem, find the cause in the events' tracebacks and the code.
3. If the cause is in the code (a check that wastes tries, a prompt the model misreads,
   a bug), fix it on `phase-4` with a test, run the whole suite, and commit. Prefer the
   smallest change. Test risky changes on a scratch copy first.
4. If only the user can fix it (machine memory, OneDrive, Ollama down, disk, a missing
   model, a decision about the artist), file it with
   `python -m studio system-request "<what to do>" --why "<what fails without it>"`.
   It shows in the panel's Requests tab as "system fix for you"; the artist never sees it.
5. Append one line per check to `data/logs/watchdog.log`: the time, the event range,
   and what was fixed or filed (or "healthy").
Never stop, restart or edit the user's running loop or panel; never delete data or
artworks; never push. Respect the rules above: no motif library, nothing back into OneDrive.

## Known behaviour
- Out of system memory, torch crashes the whole process (0xc0000005) and Ollama returns
  HTTP 500 (`cudaMalloc failed`). The painter checks free memory first and keeps the
  sketch unpainted if there is not enough.
- GTX 16xx cards: fp16 needs `cudnn.benchmark=True` and an fp32 VAE decode, or the
  painting comes out black. In low-memory mode, attention slicing produces NaN.
