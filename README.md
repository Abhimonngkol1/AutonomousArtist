# Autonomous Artist (Studio)

An AI artist that lives on one laptop and works on its own. It reads books,
browses open-access museum collections, studies paintings, researches topics,
sketches, paints, critiques its own work, revises it, and publishes the pieces
it is proud of to a local gallery. It keeps a diary and a memory, gets bored,
runs out of energy, works in series, and asks its caretaker (you) for things
it needs.

Everything runs locally with free tools: no cloud account is needed.

## What it does

- **Decides for itself.** Every tick, a small local language model picks the
  next action (read, research, seek inspiration, study, experiment, critique,
  revise, publish, reflect, rest...) from its energy, mood, boredom and memory.
- **Makes art.** It plans a picture as shapes, textures and a surface, draws a
  sketch, then paints it with Stable Diffusion 1.5 on the local GPU.
- **Judges its work.** A vision model critiques each piece blind; it decides to
  publish, revise or archive, and every revision must visibly change.
- **Learns.** It reads public-domain art books, studies museum paintings
  (Met, Cleveland), and researches topics on Wikipedia and the web. Lessons
  become memories it draws on later; each work starts fresh (no motif library).
- **Works in series.** Up to three series run side by side; sketches take
  turns between them and free work. A catalogue page shows each series.
- **Keeps you in the loop.** Your prompts and ratings shape its work, and it
  files requests for new abilities in the control panel.

## Runs on modest hardware

Built and tested on a Windows laptop with a GTX 1650 (4 GB), about 8 GB of RAM
and a slow connection:

- LLM: `qwen3:1.7b` via [Ollama](https://ollama.com)
- Vision: `moondream` via Ollama
- Painter: Stable Diffusion 1.5 img2img via diffusers, in a low-memory mode
  (about 0.5 GB of GPU memory, 2-3 minutes a painting)

Only one heavy model holds the GPU at a time. Every backend is swappable, and
stub backends keep the whole project testable without any model.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,phase1,phase2]"
ollama pull qwen3:1.7b
ollama pull moondream
python -m studio init
python -m studio doctor     # checks models, memory, disk and config
python -m studio ui         # opens the control panel
```

Press **Start loop** in the panel to let the artist work on its own. The
sections below describe the setup, every phase and every setting in detail.

## Status

Phases 0-4 are complete: foundation, memory, inspiration and research,
sketching and painting, critique, revision, publishing, gallery, series,
textures and the request system. About 270 tests (`python -m pytest -q`).

## Control panel (easiest way to use Studio)

```powershell
python -m studio ui
```

This opens `http://127.0.0.1:8765/` in your browser. Keep the terminal window
open while you use it; press Ctrl+C there to stop. Use `--port 8766` if 8765 is
busy, or `--no-browser` to start it without opening a tab.

- **Studio**: energy, mood, boredom, what's queued, any daily caps, and which models are in
  use. Every action has a card saying whether it can run now (and why not), with
  boxes for its optional params, plus **Run** and **Dry run**. **Let the artist
  choose** runs one normal tick; **What would it choose?** asks without acting.
  **Start loop / Stop loop** runs the artist on its own, with your own wait between
  ticks (e.g. 0.1-0.2 minutes to watch it). "What's happening" shows the running
  action, then its result, reasoning, params, and any error.
- **Artworks**: every picture with its critique scores, novelty, decision and
  reasoning, and earlier versions. Click an image to enlarge it. Pending works
  have **Approve & publish** and **Reject** buttons. **Build gallery** and
  **Open gallery** are here too.
- **Activity**: every tick, newest first; click one for the reasoning, params,
  recalled memories, and full error.
- **Diary**, **Memory** (search), **Sources** (inspiration with licences and
  study notes), and **Health** (the same checks as `doctor`, plus Consolidate).
- **Requests**: improvements the artist has asked you for (see "The artist's
  requests" below), with **Approve**, **Decline**, **Mark done**, and a reply box.
  The tab shows how many are waiting.

Actions with real models take 15 s to 2 minutes; the page updates by itself.
Only one action runs at a time, and manual actions are disabled while the loop
runs. The panel only accepts connections from this computer. Resetting all data
stays a terminal command: `python -m studio reset --yes`.

## Requirements

- Python 3.11 or newer
- Windows, macOS, or Linux

## Setup

From this directory:

```powershell
python -m venv .venv
```

Activate the environment using the command appropriate for your shell, then:

```powershell
python -m pip install -e ".[dev]"
python -m studio init
python -m studio doctor
```

If you later start the studio with a different Python (say, a new terminal where
`.venv` is not activated), `python -m studio` notices the project's `.venv` and
reruns itself with that Python, where the painter's libraries are installed. Set
`STUDIO_NO_VENV_SWITCH=1` to turn this off.

The checked-in config runs on local Ollama models: `qwen3:1.7b` as the LLM
(decisions, drawing plans, critiques, titles, diary) and `moondream` for vision,
with Pillow for drawing. See "Local models with Ollama" below. To run fully
offline without Ollama, set `backends.llm: stub` and `backends.vision: stub` in
`config.yaml`. Hosted LLM environment variables are listed in `.env.example`;
no secrets are required for local or stub-backed drawing.

## Local models with Ollama

Install Ollama, then from any terminal:

```powershell
ollama pull qwen3:1.7b
ollama pull moondream
python -m studio doctor
```

Studio loads one model at a time and unloads it after every call
(`keep_alive: 0`), so both fit a laptop with about 4 GB of GPU memory. Each
request sends Ollama the exact JSON schema of the expected answer, so small
models cannot invent fields; for action choices the schema lists only the
currently allowed actions. Relevant settings in `backends`:

- `llm_think: false` turns off qwen3's hidden reasoning, which otherwise uses up
  the token budget and returns empty or truncated JSON. Use `null` for models
  without a thinking mode.
- `max_output_tokens: 1536` leaves room for drawing plans with many shapes.
- `request_timeout_seconds: 300` covers the first call, which loads the model
  from disk (about 2 minutes on a laptop).

moondream is a captioning model and cannot act as the LLM; keep a chat model
such as qwen3 in `llm_model`. Expect roughly 15-60 s per tick and about 2 minutes
for `experiment`. The tests always use stub backends, whatever this file selects.

## Phase 0 commands

```powershell
python -m studio init
python -m studio doctor
python -m studio tick --once
python -m studio tick --once --force-action reflect
python -m studio tick --once --dry-run
python -m studio run
python -m studio status
python -m studio events --last 20
```

`run` continues at a random interval between `scheduler.tick_min_minutes` and
`scheduler.tick_max_minutes`. Create a file named `STOP` in the project root
to stop before the next tick. To shut down one already-waiting loop immediately,
remove neither the database nor any existing files; add `STOP` and allow its
current wait to finish. Periodic memory consolidation runs every
`scheduler.consolidation_interval` ticks.

The SQLite database and JSON-lines logs are created under `data/`. Energy-based
action filtering is configured in `config.yaml`. Daily caps
(`safety.daily_caps`) are optional and off by default; boredom and the offline
rule already stop runaway repetition. Add caps back (e.g. `llm_calls: 300`) if
you switch to a paid or rate-limited service. The default
LLM and semantic-memory backends remain stubs. The configured vision backend
uses local Ollama; set it to `stub` if Ollama is unavailable.

## Phase 1: diary and semantic memory

```powershell
python -m studio tick --once --force-action reflect
python -m studio diary --last 5
python -m studio memory --query "muted blue palette" --k 5
python -m studio consolidate
```

The `stub` memory backend provides persistent, dependency-free lexical search
for tests and offline runs. To use local Chroma with CPU Sentence Transformers,
install the optional dependencies:

```powershell
python -m pip install -e ".[phase1]"
```

Then set `memory.backend: chroma` in `config.yaml`. Its embedding model is
loaded on first use and persisted data stays under `data/chroma/`.

### Optional free Groq LLM

The default [config.yaml](./config.yaml) stays on `stub`, so tests and runs
remain free of API dependencies. To try the Groq hosted free tier, use the
separate [config.groq.yaml](./config.groq.yaml) profile. Groq receives the
selected decision context (recent event summaries, retrieved memories, state,
and artistic statement); the SQLite database and durable memory stay local.
The profile selects `openai/gpt-oss-120b` and limits generated output to 384
tokens per request; the provider also applies model-specific rate and daily
token limits. Check Groq's current [model and rate-limit docs](https://console.groq.com/docs/rate-limits),
[JSON output docs](https://console.groq.com/docs/structured-outputs), and
[data-handling policy](https://console.groq.com/docs/your-data), since free-tier
quotas and terms can change.

1. Create an API key in your Groq account. Do not paste it into chat or commit
   it to a file.
2. In PowerShell, set the endpoint and enter the key when prompted:

   ```powershell
   $env:GROQ_BASE_URL = "https://api.groq.com/openai/v1"
   $env:GROQ_API_KEY = Read-Host "Groq API key"
   ```

3. Check configuration and make a no-action API smoke test:

   ```powershell
   python -m studio --config config.groq.yaml doctor
   python -m studio --config config.groq.yaml tick --once --dry-run
   ```

The variables apply only to the current PowerShell session. `doctor` checks
that they are configured; `tick --dry-run` makes the first LLM request but does
not execute the chosen studio action. The `.env.example` file documents names
but is not automatically loaded by the application.

For a local Ollama LLM set `backends.llm` to `ollama` in `config.yaml`. The
default local model name is the smaller `qwen3:1.7b`; it must first be pulled
with Ollama. A larger model may be slower or exceed available memory. For a
different OpenAI-compatible endpoint, use `backends.llm: openai_compatible`
and set its base-URL/key environment-variable names in the config. Never put
API keys in the config.

## Phase 1 manual checklist

1. Run `python -m studio init` and `python -m studio doctor`.
2. Run a forced reflection, then inspect `python -m studio diary --last 5`.
3. Search memory for a phrase from the new reflection with
   `python -m studio memory --query "quiet forms" --k 5`.
4. Run `python -m studio consolidate` after at least one event and inspect the
   resulting diary entries and memories.
5. Run `pytest` to verify the Phase 0 and Phase 1 acceptance tests.

## Phase 2: inspiration, study, and research

**Seeking inspiration is a gallery visit.** The artist browses up to eight works
from a museum's open-access collection, reads their labels (title, artist, date,
medium), and picks one to three it likes, saying why. Only the chosen images are
downloaded; the reason is saved with the source and in memory. With no provider
given, it picks a museum at random:

- `met`: The Metropolitan Museum of Art. Search uses API v1.1 and object
  records use v1 (the Met retired v1 search). Only `isPublicDomain: true`
  works are kept; their images are CC0.
- `cma`: Cleveland Museum of Art Open Access. Only CC0 works with an image on
  its open-access CDN are kept.
- `artic`: Art Institute of Chicago. Its API currently answers automated
  requests with a browser check (HTTP 403), which Studio does not bypass; the
  action reports this and suggests `met` or `cma`.
- `local`: your own `data/inspiration/` folder.

The artist chooses from the labels rather than by viewing every candidate,
because a local vision model takes tens of seconds per image.

**Studying is looking, then reflecting.** The vision model first describes what it
sees (composition, palette, technique, mood). Then the text model, given those
observations, the museum label, and why the work was chosen, writes what the
artist learns: technique, storytelling, emotion, style, one to three lessons, and
one idea to try. Later drawings use these lessons and ideas, not the raw
observations. The vision model's JSON is capped at 300 characters per field so it
cannot be cut off mid-reply, and a malformed reply is retried once.

Wikipedia research uses
the REST search and page-summary endpoints. Source text is treated as untrusted
quoted data, instruction-like lines are stripped before summarization, and
source URL/license attribution is saved locally.

Official API references: [Met collection API](https://metmuseum.github.io/),
[Cleveland Open Access API](https://openaccess-api.clevelandart.org/),
[Art Institute API](https://api.artic.edu/docs/),
[MediaWiki REST reference](https://www.mediawiki.org/wiki/API:REST_API/Reference),
and [MediaWiki API etiquette](https://www.mediawiki.org/wiki/API:Etiquette).

### Try the Phase 2 workflows

1. To use your own image, copy a supported `.jpg`, `.png`, or `.webp` image
   into `data/inspiration/`. `python -m studio init` creates this folder.
2. Save and study that image without contacting an art API:

   ```powershell
   python -m studio tick --once --force-action seek_inspiration --params '{"provider":"local","count":1}'
   python -m studio tick --once --force-action study_artwork
   python -m studio sources --last 10
   ```

3. Use a public-domain API or Wikipedia:

   ```powershell
   python -m studio tick --once --force-action seek_inspiration --params '{"provider":"met","query":"landscape","count":1}'
   python -m studio tick --once --force-action seek_inspiration --params '{"provider":"cma","query":"flowers","count":2}'
   python -m studio tick --once --force-action research --params '{"query":"chiaroscuro"}'
   ```

Each seek is capped at three images and image downloads have a configured size
limit (`sources.max_image_mb`). API requests use timeouts and bounded retries.
The disk guard applies before a source image is written. Local inspiration is
user-provided and its license is marked unverified; use only images you have
permission to study.

### Vision and image embeddings

The vision stub records basic pixel/dimension observations and requires no
model. The checked-in config uses the local Ollama vision model `moondream`;
ensure Ollama is running and the model has been pulled. To select a different
local model, set `backends.vision_model`. For an OpenAI-compatible vision
endpoint, set `backends.vision` to `openai_compatible`, select a vision model,
and set `VISION_API_BASE_URL` and `VISION_API_KEY` in the environment. The
image itself is sent to that provider when the remote vision backend is used;
the stub and Ollama keep it local.

For Gemini 3.8 Flash, set `backends.vision` to `openai_compatible`,
`backends.vision_model` to `gemini-3.8-flash`, and
`backends.vision_reasoning_effort` to `low`. Set
`VISION_API_BASE_URL` to
`https://generativelanguage.googleapis.com/v1beta/openai`. Vision requests
have a separate 180-second timeout and 256-token output cap; omit the reasoning
setting if the selected OpenAI-compatible provider does not support it.

By default, study records a normalized, lightweight RGB-grid vector in SQLite.
For CPU OpenCLIP embeddings, install:

```powershell
python -m pip install -e ".[phase2]"
```

Set `image_embeddings.backend: open_clip` in `config.yaml`. The first use may
download the configured model weights; OpenCLIP runs on CPU and releases the
model after each image. The stub vector is for offline testing, not semantic
image similarity.

### Phase 2 manual checklist

1. Run `python -m studio init` and `python -m studio doctor`.
2. Put one image in `data/inspiration/` and use the local seek/study commands
   above; confirm notes and an embedding were stored using `events` and `memory`.
3. Run a Met or Cleveland seek and inspect saved provenance with
   `python -m studio sources --last 10`.
4. Run a Wikipedia research action, then inspect its citation in `sources` and
   the summary in `events`/`memory`.
5. Run `pytest` to verify the Phase 0-2 tests. All network-dependent behavior
   is mocked by these tests.

## Phase 3: local sketch creation

The Pillow canvas backend converts a validated drawing plan into a 512×512 PNG.
It is a free procedural painter, not a diffusion image model; it does not
download model weights or require a GPU. A plan is data, not code: a background
colour and up to 64 operations painted back to front. Besides hard-edged
`line`, `rectangle`, `ellipse` and `polygon`, the artist has painterly kinds:

- `curve`: a smooth line through its points (contours, stems, hair, water);
- `blob`: a closed smooth shape through its points (hills, clouds, leaves, bodies);
- `stroke`: a tapered brush mark with bristle lines;
- `gradient`: a box where `fill` fades into `fill2` (`direction` down, up, right,
  left, or diagonal), for skies and light;
- `glow`: an ellipse with `fill` at the centre fading out (or into `fill2`), for
  light sources and rounded shading;
- on any operation, `opacity` (0.05-1) for glazing, shadow, and mist, and `blur`
  (0-24) for soft edges, atmosphere, and depth.

Small slips are repaired rather than rejected: a shape given only an `outline`
colour is filled with it, and a box with extra points uses the box around them. When the LLM is a real backend, it
composes drawing instructions from your direction, the latest artistic
statement, relevant memories, and recent study notes. The default stub LLM
returns a fixed example plan for offline tests.

Create a sketch and then make a child version:

```powershell
python -m studio tick --once --force-action experiment --params '{"prompt":"A quiet teal valley under a pale sun."}'
python -m studio tick --once --force-action develop --params '{"prompt":"Add a finer foreground line."}'
python -m studio status
python -m studio events --last 5
```

**Developing is revising, not copying.** When the artist revises a work, the
revision request includes the parent's drawing plan and its critique (summary,
suggestions, weakest areas, scores, and why it was sent back). A revision is
rejected, and the model is told why and asked again (three attempts), unless it:

- changes or adds at least three drawing operations, and
- visibly changes at least 5% of the picture's pixels (with the Pillow renderer),
  so three hairlines on an otherwise identical image do not count.

A small model often hands the parent back unchanged. So if the first try fails,
the remaining tries describe the parent in words and ask only for the new shapes
to paint on top; those are laid over the parent (a new full-canvas shape becomes
a backdrop under the picture rather than covering it). The result records
`changes_from_parent`, `visible_change`, and `added_to_parent`. No artwork may
use the exact title of an artwork the studio has studied.

PNG files are saved under `data/artworks/` and can be opened in Paint, Krita, or
another image editor. Studio does not automate mouse movement or require a paint
window to be open. Each development saves a new file and database row with its
parent ID; it never overwrites the source artwork. Prompt plans accept only a
small set of bounded drawing primitives, color values, and normalized points;
arbitrary scripts are rejected. Living artist names are checked against
`studio/living_artists.txt`; prompts containing a listed name are rejected, and
matching names in retrieved references are redacted before the model call.
The list is a small editable safeguard, not a complete directory of living
artists; extend it for artists you need to exclude.

Set `backends.image_size` between 64 and 1024 to change the square output size.
`backends.image: stub` writes a plain placeholder PNG for backend tests. The
Diffusers and ComfyUI options remain unimplemented; `python -m studio doctor`
reports that clearly if either is selected. This bounded Pillow renderer uses
primitive geometry instead of a diffusion model, so a diffusion safety checker
does not apply.

To have the LLM compose new instructions locally, configure
`backends.llm: ollama`, set the desired text model in `backends.llm_model`, and
run Ollama. Otherwise the stub LLM keeps the workflow offline and deterministic.

### Phase 3 manual checklist

1. Run `python -m studio doctor`; start Ollama or set `backends.vision: stub`
   if the configured vision check is unavailable.
2. Force an experiment and confirm a 512×512 PNG appears in `data/artworks/`
   and `python -m studio status` reports an artwork.
3. Force `develop`; inspect `python -m studio events --last 5` and confirm the
   new record has the sketch's ID as its parent and a different PNG path.
4. Try an experiment prompt containing a name in
   `studio/living_artists.txt`; it should fail before an LLM call or file write.
5. Run `pytest` to verify the Phase 0-3 tests. These tests use stub backends
   and do not call Ollama or hosted APIs.

## Phase 4: critique, decisions, publishing, and the gallery

Each artwork moves through a small review workflow:

```
experiment/develop -> critique -> decide -> publish -> (approve) -> gallery
                                     |-> revise -> develop (queued) -> critique ...
                                     |-> archive / discard
```

- **critique** scores an uncritiqued draft from 1 to 10 on composition, color,
  originality, coherence with the artistic statement, and technical quality,
  using the vision backend's notes plus the LLM. It also computes a novelty score:
  `1 - max cosine similarity` between this work's image embedding and every
  earlier own work embedded with the same model (1.0 when there is nothing to
  compare). The critique is saved on the artwork and summarized into memory.
- **decide** chooses publish, revise, archive, or discard for a critiqued work.
  `revise` queues a `develop` of that work; the next tick runs it (when energy and
  caps allow) instead of asking the LLM, and the revised parent is archived once
  its child exists. `review.max_revisions` (default 3) limits how deep a lineage
  can get before revise is no longer offered.
- **publish** writes a public title and artist's note (falling back to the
  drawing plan's title if the model's text is invalid or names a blocklisted
  artist), then rebuilds the gallery. With `safety.require_human_approval: true`
  the work becomes `pending` until you approve or reject it.

Archived, discarded, and rejected works keep their PNG files and records.

```powershell
python -m studio tick --once --force-action experiment
python -m studio tick --once --force-action critique
python -m studio tick --once --force-action decide
python -m studio tick --once --force-action publish
python -m studio artworks --last 10      # IDs, lineage, status, decision, score
python -m studio approve 1               # pending -> published, rebuilds gallery
python -m studio reject 2                # pending -> archived
python -m studio build-gallery           # writes data/gallery/index.html
python -m studio reset --yes             # deletes data/ and re-initializes
```

Pass `--params '{"artwork_id": 3}'` to critique, decide, or publish a specific
work; the ID must be eligible for that step. `status` shows any queued action.
Open `data/gallery/index.html` in a browser; it lists published works newest
first with their critique and earlier versions, and links to `diary.html`.
`reset` without `--yes` only prints what it would delete.

With the stub image embedder (`image_embeddings.backend: stub`) novelty compares
8×8 colour grids centred on mid-grey: identical pictures score 0 and unrelated
ones close to 1, but it sees colour layout, not subject matter. Use `open_clip`
for similarity that understands what is depicted. (Grids are compared under the
name `rgb-grid-8x8-centred`; works fingerprinted by an older or different
embedder are re-fingerprinted automatically.)

**New work has to be new.** Every experiment gets a random creative challenge
(e.g. "use only warm colours", "compose along a strong diagonal"), not repeated
for eight sketches, plus a summary of the studio's recent works it must differ
from. Before a sketch is saved it is rendered and compared with past works and
recent drafts; if its novelty is below 0.3 the model is told which work it
resembles and tries again (three attempts). The gate compares with the 20 most
recent works: comparing with every work ever made would get harder each day until
nothing could pass (critique still scores novelty against the whole archive).
Each sketch is also given a canvas colour, chosen as the colour a plain canvas of
which would be most novel against those recent works by the same measure; a
full-canvas gradient or rectangle starts from it too, because a small model
tends to paint the same backdrop every time. A reused title is numbered
("... II") rather than wasting a try. If every attempt fails, the event error
lists why each try was rejected.

### Behaviour rules

The artist chooses its own actions, but the rules in the `behaviour` section of
`config.yaml` keep it from getting stuck in a loop. A rule does not block an
action; it only stops the artist from choosing it on its own, and the control
panel shows the reason. You can still run any allowed action by hand. Set a
value to `0` to turn that rule off.

- `max_repeats` (3): after the same action three times in a row, the artist must
  do something else. `rest` is exempt.
- `max_unreviewed_drafts` (3): with three drafts not yet critiqued, it critiques
  before it experiments or develops more.
- `max_unstudied_sources` (3): with three saved inspirations not yet studied, it
  studies before it seeks more.
- `reflect_min_new_events` (3): it reflects only after three other things have
  happened since its last reflection (resting does not count).

**Boredom.** Repetition has a cost, not just a limit. Every time the artist does
something, its boredom with that action rises, and the boredom fades over the
following ticks (`boredom_decay` 0.85 per tick, over `boredom_window` 10 ticks;
0 to 1, where 1 means it did nothing else). Boredom:

- costs energy: a bored action costs up to `boredom_energy_penalty` (10) extra,
  while an action not done lately gives `fresh_action_bonus` (2) energy back;
- sets the mood, e.g. `restless (bored of research)`, or `tired` when energy is low;
- is shown to the artist when it chooses, so it can see what it is tired of;
- at `boredom_limit` (0.45) stops the artist choosing that action itself.

With the defaults, doing something twice in a row is fine (0.35) but costs energy;
three times in a row (0.48) or every other tick (0.46) reaches the limit; every
third tick (0.27) is allowed. Resting is exempt. Fruitless attempts (an action
that failed, or research and reflection skipped for having nothing new) count
double, so the artist cannot circle a dead end just under the limit. The Studio tab shows each
action's boredom. Set `boredom_decay: 0` to turn boredom off.

**Research and reflection build on what came before.** Research sees which pages
it has already read and skips them. Wikipedia's search is loose (for "Artistic
collaboration" the top hit is a fashion model), so the artist picks the result
that is actually about its topic from the one-line descriptions, or none; the
pick must also share a word with the topic. Each research saves a takeaway and
queues a next topic, which the following research follows up when no topic is
given. Reflection is given what changed since the last reflection (events,
research takeaways, study lessons, critiques) rather than its own earlier
statements, records what it learned and what it will try next, is discarded if
it repeats the previous reflection, and only replaces the artistic statement when
the new one is different. Near-identical memories are not stored twice.

Research also refuses a *topic* it has already covered or tried, not just a page
it has read: "Realism in modern art" after "Realism" is not searched again. A
small model tends to fixate on one interest, so instead of wasting the visit,
research moves on to a fresh topic (up to three per visit) when the asked-for one
is covered or Wikipedia has nothing useful on it. Fresh topics come from the
artist's own queue, then alternate between the artists behind the works it has
collected and a starter list of subjects it can use with shapes and colour
(colour theory, De Stijl, tessellation, Navajo weaving, ...). Every topic passed
over counts as tried and is not offered again. The decision prompt lists pages
read, topics already tried, and the fresh topics to explore next. Topics are
compared by word stems, ignoring generic words such as art, painting,
technique, and visual.

### The library

Wikipedia says what something is; a teaching book says how to do it. The artist
has a library of public-domain art books stored as text under `data/library`, so
reading needs no internet. The `read_book` action reads the next section (about
3,500 characters) of the first unfinished book, saves the lesson to memory, and
sets an exercise; the next `experiment` practises the newest exercise instead of
a random creative challenge. The panel's Studio tab shows the book and part.

```bash
python -m studio library                    # books and reading progress
python -m studio library add-recommended    # download the recommended books
python -m studio library add-gutenberg 45410 26054   # any Project Gutenberg numbers
python -m studio library add-file notes.txt --title "My Notes" --author "Me"
```

The recommended books, in reading order, teach what a flat-shape painter can
use: Dow's *Composition* (line, notan, colour), Ross's *A Theory of Pure Design*,
Chevreul's *The Laws of Contrast of Colour*, Munsell's *A Color Notation*,
Kandinsky's *Concerning the Spiritual in Art*, Crane's *Line and Form*, Dresser's
*Principles of Decorative Design*, and Ruskin's *The Elements of Drawing*.

**Reading for inspiration.** Not every book is about art. Poetry and nature
writing are marked as *inspiration* books, which the artist reads for images and
feelings rather than technique. It notes "what stayed with me" (light, colour,
shapes, movement, mood) and an idea for a picture, and its next sketch paints
that idea. When both kinds of book are waiting, it takes turns between them.
What it reads also feeds the themes of its series.

```bash
python -m studio library add-inspiration                 # six public-domain books
python -m studio library add-gutenberg 1322 --inspiration  # any book, as inspiration
python -m studio library add-file poems.txt --title "Poems" --inspiration
```

The inspiration shelf: Emily Dickinson's *Poems*, John Muir's *My First Summer
in the Sierra*, Tagore's *Gitanjali*, Gilbert White's *The Natural History of
Selborne*, Whitman's *Leaves of Grass*, and Thoreau's *Walden*.

### Painting with a local diffusion model

With `image: diffusers`, every work is painted, not just drawn. For each new
work the artist freely chooses a concrete `subject` (what the picture shows, such
as "two crows arguing on a snowy fence") and a `medium` (such as "ink sketch" or
"watercolour"), then composes a drawing plan, rendered as a flat sketch, as the
underdrawing. A local Stable Diffusion 1.5 model paints the subject in that
medium over the sketch (img2img); the sketch sets the layout and colours. A
subject painted in the last 20 works is sent back so each work starts fresh, and
a revision keeps its parent's subject. Plans from before subjects existed are
painted from their title and composition plus `style`. The sketch is
saved next to the painting, and the panel shows both. The novelty check
compares sketches; the critique looks at the painting.

Setup (free, local, about 5 GB of downloads in all):

```bash
# PyTorch with CUDA for an NVIDIA GPU (pick the index for your driver at pytorch.org)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install -e .[diffusion]
```

Set `backends.image: diffusers` in `config.yaml`. The model downloads on the
first painting. `backends.diffusion` controls the painting:

- `strength`: how far it may stray from the sketch (0.1 keeps it, 0.95 ignores it).
  0.8 lets it draw the subject; at 0.55 it kept the flat shapes and drew nothing
  recognisable;
- `steps` and `guidance`: 20 and 7.0 for plain Stable Diffusion, or 6 and 1.5
  with the LCM-LoRA speed-up (`lora: latent-consistency/lcm-lora-sdv1-5`);
- `style`: words added to the prompt of plans without a subject; `negative`:
  what every painting avoids;
- `precision`: `auto` tries half precision first;
- `cpu_offload`: keeps only the active part of the model on the GPU.

Tested on a GTX 1650 (4 GB) with 8 GB of RAM: 80-190 s a painting at 20
steps, using at most 2.6 GB of GPU memory. GTX 16xx cards paint black in half
precision by default. The painter handles this by letting cuDNN choose working
kernels and by decoding the final image in full precision. qwen and the painter
take turns on the GPU (Ollama unloads its model after each call). Set
`image: pillow` to go back to flat drawings.

### Layouts

A small model tends to put every shape along the top of the canvas. So each new
sketch is given one of eight named layouts: horizon, thirds, diagonal, centred,
bands, columns, pattern, or frame. A layout is a short description plus the
regions where the main shapes belong. Layouts rotate, so recent works don't
share one. Layouts on works you liked come up more often. A plan that leaves
the layout's regions empty is sent back once with the reason. A revision keeps
its parent's layout, and the critic compares the picture with the intended
layout.

Two more safeguards spread a drawing over the canvas. Coordinates that look like
0-512 pixels are scaled to the 0-1000 grid. A composition sitting entirely in
one half is stretched to fill the canvas; full-canvas backgrounds are left as
they are.

### Progress and "How it was made"

The panel's **Progress** tab answers "is the artist getting better?":

- the average critique score of the last 10 works, against the 10 before;
- how often a viewer who didn't know the title saw what was meant;
- your 👍/👎 counts;
- charts of critique score and novelty for every critiqued work, with a running
  average (hover for a work's title and value);
- the actions it chose in the last 14 days;
- tables of its series and layouts.

Every artwork card has a **How it was made** button. It follows the work from
its first sketch to its latest revision. For each version it shows why the
artist made it, its challenge, layout, series and canvas colour, the plan, the
feedback a revision acted on, the critique and the blind viewer's verdict, the
decision, and your opinion. Open one directly with
`http://127.0.0.1:8765/#process-<artwork id>`.

### The artist's requests

The artist cannot change its own tools, so it can write to you. There are two
kinds of message:

- **Asks for an ability**: something you could add. The artist does not write
  these freely (a small model then writes advice to itself, such as "improve
  your composition"). It picks what is missing from a fixed menu (gradients,
  textures, transparency, curves, a bigger canvas, a better vision or language
  model, more books or images on a subject, web search) and says what it was
  trying to do. Research and reading only ask when the artist says it cannot
  apply what it learned. Reflection may also ask for something not on the menu;
  text that reads as advice to itself ("improve...", "practise...") is dropped.
- **Asks your opinion**: a question, often about one of its artworks (the panel
  shows the picture). Only one question is open at a time; it waits for your
  answer before asking another.

Requests are not an action: the artist cannot pick "ask for something" when
bored. They come out of reflection, research, and reading. The same need again
is counted ("felt 3 times") instead of asked again, and a request you have
answered is not repeated. Answer in the panel's **Requests** tab: approve,
decline, or mark done an ability; write and send an answer to a question. The
artist reads your replies the next time it reflects.
`python -m studio requests [--status open]` lists them in the terminal.

### Honest eyes: a blind look and your ratings

The artist's critique no longer trusts its own description. The vision model is
shown the picture as "an untitled picture by an unknown artist", so it reports
what is actually there. The critic then compares those notes with what the
artist meant to draw and records `matches_intent` (yes, partly, or no) and
`intent_gap` (what a viewer did not see). A revision is told what the viewer
missed.

You can rate any artwork in the panel's **Artworks** tab with 👍 or 👎 and an
optional comment ("the soft edges work", "too crowded at the top"). Your latest
ratings go into the artist's planning and reflection prompts as
`my_caretakers_taste`. It learns what you respond to, but it is told not to
copy those works. **Clear** removes a rating.

### Series

A series is 3-6 related works around one theme. The artist starts one with the
`start_series` action when something catches its interest. The theme comes
from what it has been taking in: topics it researched or wants to explore,
lessons from the book it is reading, your ratings, and its earlier series,
which it must not repeat. You can also force one with a theme:
`python -m studio tick --force-action start_series --params '{"theme": "night tides", "size": 4}'`.

Up to three series can be open at once, so starting one never means dropping
another:

- new sketches take turns: each unfinished series in order of which was worked
  on longest ago, with a free sketch of the artist's own between them; a new
  series gets its first part straight away;
- a prompt you give from the panel always joins an open series as its next part;
- a revision of a part stays in the series but does not count as a new part;
- the panel's Studio tab shows **Series: theme (2/4) · other theme (1/5)**, and
  `data/gallery/series.html` catalogues every series with its works.

A series goes on until all its parts exist; the artist is not offered
`end_series` before that. Once a series is complete it is steered to end it.
You can still end one early yourself
(`python -m studio tick --force-action end_series --params '{"series_id": 7}'`),
and it is then marked abandoned. Ending writes a look-back to the diary and
memory: what it explored, how the first and last works differ (with their
critique scores), what it learned, and what to try next. With no series open,
it makes two free sketches after one ends before it may start another.

### Phase 4 manual checklist

1. Run the four forced ticks above, then `python -m studio artworks`; the work
   should show a score and `publish` decision.
2. Open `data/gallery/index.html` and `diary.html` in a browser.
3. Force another experiment and critique it: novelty should be near 0 and the
   nearest artwork should be the first one.
4. Force `decide` on it; with the stub LLM it chooses `revise`. Run
   `python -m studio status` to see the queued action, then
   `python -m studio tick --once` and confirm it ran `develop` with that parent.
5. Set `safety.require_human_approval: true`, publish a work, confirm it is
   `pending` and absent from the gallery, then `approve` it.
6. Run `python -m studio reset` (no `--yes`) and confirm nothing was deleted.

**GPU memory.** `gpu_memory: low` (this project's setting) streams the model to
the GPU layer by layer: under 1 GB, so the LLM and the painter never collide on
a 4 GB card, and on a GTX 1650 it is about as fast as `normal` (about 2.6 GB). With
`auto` the painter waits up to 30 seconds for that much to be free, else uses low.
If the GPU still runs out of memory, the painter frees it, tries again in low
mode, and as a last resort keeps the artist's sketch unpainted. Models load from
the local cache first; the internet is used only if files are missing.

## Development

```powershell
python -m pip install -e ".[dev]"
pytest
```
