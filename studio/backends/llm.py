"""LLM interface and a deterministic-dependency-free stub backend."""

import json
import os
import random
import urllib.error
import urllib.request
from typing import Any, Protocol

from ..config import BackendConfig


class LLMBackend(Protocol):
    """Interface used by the decision engine."""

    def generate(self, context: dict[str, Any]) -> str:
        """Return a serialized decision."""


class StubLLM:
    """Choose randomly from actions that the scheduler has allowed."""

    def __init__(self, seed: int | None = None):
        self._random = random.Random(seed)

    def generate(self, context: dict[str, Any]) -> str:
        task = context.get("task")
        if task == "reflection":
            # Reflect on the newest event so successive reflections differ.
            try:
                news = json.loads(context.get("user_prompt", "{}").split("\n")[0])
                events = news.get("new_since_last_reflection") or []
            except (json.JSONDecodeError, AttributeError):
                events = []
            latest = events[-1]["summary"] if events else "a quiet stretch in the studio"
            return json.dumps(
                {
                    "reflection": f"Lately: {latest} I am learning to balance curiosity "
                    "with patient observation.",
                    "learned": [f"From {latest[:80]!r}: one change at a time is easier to judge."],
                    "next_intention": f"Build on {latest[:60]!r} with a warmer accent.",
                    "statement": "I explore quiet forms, restrained palettes, and deliberate variation.",
                }
            )
        if task == "series_plan":
            try:
                request = json.loads(context.get("user_prompt", "{}"))
            except json.JSONDecodeError:
                request = {}
            theme = str(request.get("theme_i_have_in_mind") or "").strip("\"' ")
            theme = theme or self._random.choice(
                ["Tides of warm light", "Quiet grids", "Leaves in wind", "Night horizons"]
            )
            return json.dumps(
                {
                    "theme": theme[:120] or "Quiet grids",
                    "goal": "Find how far one idea can change while still feeling like itself.",
                    "seed": "what I have been reading and researching lately",
                    "planned_count": int(request.get("size") or 3),
                }
            )
        if task == "series_reflection":
            return json.dumps(
                {
                    "what_i_explored": "One theme through changing colour and placement.",
                    "what_changed": "The later works used fewer, larger shapes.",
                    "what_i_learned": "Restraint made the theme easier to read.",
                    "next_direction": "Try a busier, more rhythmic composition.",
                }
            )
        if task == "consolidation":
            return json.dumps(
                {
                    "memories": [
                        "I return to restrained palettes when exploring a new subject.",
                        "I learn by varying one compositional choice at a time.",
                        "I value quiet visual balance over unnecessary detail.",
                    ]
                }
            )
        if task == "research":
            return json.dumps(
                {
                    "summary": "A concise stub summary of the researched art topic.",
                    "key_points": [
                        "The topic describes a visual or historical art concept.",
                        "Artists apply the idea through composition and material choices.",
                    ],
                    "takeaway": "Apply the idea to one compositional choice at a time.",
                    "next_topic": "colour harmony",
                }
            )
        if task == "book_lesson":
            return json.dumps(
                {
                    "summary": "The section explains how dark and light masses balance a picture.",
                    "lesson": "Arrange a few large dark and light masses before any detail.",
                    "exercise": "Divide the canvas into three dark and two light masses.",
                    "can_apply_with_my_abilities": "yes",
                }
            )
        if task == "artwork_plan":
            stage = context.get("artwork_stage", "sketch")
            # Like a real model asked for something new: once the studio has work,
            # a sketch gets its own number, background, and an extra band of colour.
            try:
                request = json.loads(str(context.get("user_prompt", "")).split("\n")[0])
            except json.JSONDecodeError:
                request = {}
            earlier = request.get("recent_own_works") if isinstance(request, dict) else None
            variant = stage == "sketch" and bool(earlier)
            shown = str(earlier).count('"title"')
            number = shown + 1 if shown < 5 else self._random.randint(6, 10**6)
            operations = [
                {
                    "kind": "ellipse",
                    "points": [[650, 160], [850, 360]],
                    "fill": "#D99A57",
                },
                {
                    "kind": "polygon",
                    "points": [
                        [0, 620],
                        [260, 480],
                        [520, 670],
                        [760, 500],
                        [1000, 620],
                        [1000, 1000],
                        [0, 1000],
                    ],
                    "fill": "#52766B",
                },
                {
                    "kind": "line",
                    "points": [[80, 820], [320, 740], [540, 840], [900, 720]],
                    "fill": "#D7C18D",
                    "width": 8,
                },
            ]
            layout = request.get("layout") if isinstance(request, dict) else None
            if isinstance(layout, dict):
                # Like a model that follows instructions: a small mark in each region.
                for x1, y1, x2, y2 in (layout.get("regions_for_main_shapes") or {}).values():
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    operations.append(
                        {"kind": "ellipse", "points": [[cx - 40, cy - 40], [cx + 40, cy + 40]],
                         "fill": "#C4573A"}
                    )
            if stage != "sketch":
                # A revision adds visible detail: a foreground line, a reflection,
                # and a distant hill.
                operations.extend(
                    [
                        {
                            "kind": "line",
                            "points": [[120, 900], [400, 860], [700, 930], [940, 850]],
                            "fill": "#E8D8B9",
                            "width": 4,
                        },
                        {
                            "kind": "ellipse",
                            "points": [[690, 700], [810, 740]],
                            "fill": "#E9B27A",
                        },
                        {
                            "kind": "polygon",
                            "points": [[0, 560], [180, 470], [380, 560]],
                            "fill": "#7C9A8E",
                        },
                    ]
                )
                # Each revision repaints the sky in a new colour (a large, visible
                # change) and adds a few new marks, like a real model would.
                horizon = self._random.randint(220, 380)
                operations.insert(
                    0,
                    {
                        "kind": "rectangle",
                        "points": [[0, 0], [1000, horizon]],
                        "fill": "#%06X" % self._random.randint(0, 0xFFFFFF),
                    },
                )
                for _ in range(3):
                    x = self._random.randint(40, 900)
                    y = self._random.randint(380, 900)
                    operations.append(
                        {
                            "kind": "ellipse",
                            "points": [[x, y], [x + self._random.randint(20, 80), y + 20]],
                            "fill": "#%06X" % self._random.randint(0, 0xFFFFFF),
                        }
                    )
            return json.dumps(
                {
                    "title": (
                        # A title of its own, not a copy of an earlier one's opening.
                        (f"Study {number}: Quiet Forms" if variant else "Quiet Forms Study")
                        if stage == "sketch"
                        else "Layered Quiet Forms"
                    ),
                    "subject": (
                        f"a lighthouse on a rocky shore, study {number}"
                        if variant
                        else "a lighthouse on a rocky shore at dusk"
                    ),
                    "medium": "watercolour",
                    "artist_note": (
                        "A small study in balanced shapes, soft contrast, and open space."
                    ),
                    "composition": (
                        "Warm circular forms sit above a layered, asymmetrical landscape."
                    ),
                    "background": (
                        "#%06X" % self._random.randint(0, 0xFFFFFF) if variant else "#F2EBDD"
                    ),
                    "operations": (
                        [
                            {
                                "kind": "rectangle",
                                "points": [[0, 0], [1000, self._random.randint(300, 700)]],
                                "fill": "#%06X" % self._random.randint(0, 0xFFFFFF),
                            },
                            *(
                                {**op, "fill": "#%06X" % self._random.randint(0, 0xFFFFFF)}
                                for op in operations
                            ),
                        ]
                        if variant
                        else operations
                    ),
                }
            )
        if task == "research_pick":
            return json.dumps({"index": 0, "why": "It is directly about the topic."})
        if task == "inspiration_pick":
            return json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "why": "Its quiet composition and restrained palette match my interests.",
                        }
                    ]
                }
            )
        if task == "study":
            return json.dumps(
                {
                    "technique": "Layered tones build depth from a few broad shapes.",
                    "storytelling": "A calm scene that invites the viewer to linger.",
                    "emotion": "Stillness and gentle melancholy, carried by soft contrast.",
                    "style": "Naturalistic landscape with simplified forms.",
                    "lessons": [
                        "Use overlapping shapes to suggest distance.",
                        "Keep one warm accent against cool surroundings.",
                    ],
                    "idea_to_try": "A cool landscape with a single warm light source.",
                }
            )
        if task == "critique":
            # Deterministic: originality follows the measured novelty.
            novelty = float(context.get("novelty", 1.0))
            return json.dumps(
                {
                    "scores": {
                        "composition": 7,
                        "color": 7,
                        "originality": max(1, min(10, round(2 + 7 * novelty))),
                        "coherence": 7,
                        "technical_quality": 7,
                    },
                    "summary": "Balanced shapes with a calm palette; the forms read clearly.",
                    "suggestions": "Vary the scale of the main forms to add tension.",
                    "matches_intent": "partly",
                    "intent_gap": "The intended light source does not read as light.",
                }
            )
        if task == "artwork_decision":
            overall = float(context.get("overall") or 0)
            choices = context.get("allowed_choices") or ["archive"]
            if overall >= 7 and "publish" in choices:
                choice = "publish"
            elif overall >= 5 and "revise" in choices:
                choice = "revise"
            else:
                choice = "archive" if "archive" in choices else choices[0]
            return json.dumps(
                {
                    "choice": choice,
                    "reasoning": f"A stub decision based on an overall score of {overall}.",
                }
            )
        if task == "publication":
            title = str(context.get("working_title") or "Untitled")[:100]
            return json.dumps(
                {
                    "title": title,
                    "artist_note": "I wanted the forms to rest quietly against open space.",
                }
            )
        allowed = context.get("allowed_actions", [])
        if not allowed:
            action = "rest"
        else:
            action = self._random.choice(allowed)["name"]
        return json.dumps(
            {
                "action": action,
                "reasoning": "A stub decision selected an available studio action.",
                "params": {},
                "expected_next": None,
            }
        )


class HTTPChatLLM:
    """Shared JSON-over-HTTP chat transport for local and compatible APIs."""

    def __init__(
        self,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int,
    ):
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_output_tokens = max_output_tokens

    @staticmethod
    def _messages(context: dict[str, Any]) -> list[dict[str, str]]:
        system_prompt = str(context.get("system_prompt", "You are the Studio artist."))
        user_prompt = context.get("user_prompt")
        if user_prompt is None:
            # Transport settings are not prompt content; keep them out of the message.
            prompt_data = {
                key: value
                for key, value in context.items()
                if key not in {"system_prompt", "response_format", "response_schema"}
            }
            user_prompt = json.dumps(prompt_data, ensure_ascii=False, default=str)
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": str(user_prompt)},
        ]

    def _post(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> str:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
            raise RuntimeError(f"LLM request failed: {error}") from error
        return self._extract_content(body)

    @staticmethod
    def _extract_content(body: dict[str, Any]) -> str:
        if "message" in body:
            try:
                content = body["message"]["content"]
            except (KeyError, TypeError) as error:
                raise ValueError("Ollama response is missing message.content") from error
            if not isinstance(content, str) or not content.strip():
                raise ValueError("LLM response content must be a non-empty string")
            return content
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError("LLM response is missing choices[0].message.content") from error
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM response content must be a non-empty string")
        return content


class OllamaLLM(HTTPChatLLM):
    """Chat backend for a local Ollama server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int = 512,
        think: bool | None = None,
    ):
        super().__init__(model, timeout_seconds, max_output_tokens)
        self.base_url = base_url.rstrip("/")
        self.think = think

    def generate(self, context: dict[str, Any]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(context),
            "stream": False,
            "keep_alive": 0,
            "options": {"num_predict": self.max_output_tokens},
        }
        if self.think is not None:
            # Thinking models (e.g. qwen3) otherwise spend the token budget on hidden
            # reasoning and can return empty or truncated JSON.
            payload["think"] = self.think
        schema = context.get("response_schema")
        if isinstance(schema, dict):
            # A JSON schema makes Ollama constrain decoding to exactly these fields.
            payload["format"] = schema
        elif context.get("response_format") == "json":
            payload["format"] = "json"
        return self._post(
            f"{self.base_url}/api/chat",
            payload,
            {},
        )


class OpenAICompatibleLLM(HTTPChatLLM):
    """Chat backend for OpenAI-compatible hosted or local endpoints."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int = 512,
    ):
        super().__init__(model, timeout_seconds, max_output_tokens)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def generate(self, context: dict[str, Any]) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(context),
            "max_completion_tokens": self.max_output_tokens,
        }
        if context.get("response_format") == "json":
            payload["response_format"] = {"type": "json_object"}
        return self._post(
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.api_key}"},
        )


def create_llm_backend(config: BackendConfig) -> LLMBackend:
    """Construct an LLM backend using validated configuration and environment."""
    if config.llm == "stub":
        return StubLLM()
    if config.llm == "ollama":
        return OllamaLLM(
            config.ollama_url,
            config.llm_model,
            config.request_timeout_seconds,
            config.max_output_tokens,
            think=config.llm_think,
        )
    base_url = os.environ.get(config.openai_base_url_env)
    api_key = os.environ.get(config.openai_api_key_env)
    if not base_url:
        raise ValueError(f"Missing environment variable {config.openai_base_url_env}")
    if not api_key:
        raise ValueError(f"Missing environment variable {config.openai_api_key_env}")
    return OpenAICompatibleLLM(
        base_url,
        api_key,
        config.llm_model,
        config.request_timeout_seconds,
        config.max_output_tokens,
    )
