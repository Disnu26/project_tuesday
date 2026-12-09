"""Loopback-only Ollama adapter and model selection."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .resources import ResourceSnapshot, inference_lease, snapshot


class InferenceError(RuntimeError):
    """The provider could not safely complete an inference request."""


@dataclass(frozen=True)
class Model:
    tag: str
    vram_budget_mib: int


# Initial admission estimates. Measure peak allocation before changing these budgets.
MODELS = (Model("qwen3:8b-q4_K_M", 6400), Model("qwen3:4b-q4_K_M", 3600))
SPOKEN_INSTRUCTIONS = (
    "Answer aloud in plain English. Give the answer directly in one or two short sentences, "
    "at most 40 words. Avoid Markdown, numbered lists, links, and repeated words. "
    "For a broad question, give only the main point."
)


def select_model(installed: set[str], resources: ResourceSnapshot) -> Model:
    candidates = [model for model in MODELS if model.tag in installed]
    if not candidates:
        raise InferenceError("Neither supported local Qwen3 Q4 model is installed.")
    for model in candidates:
        if resources.admits(model.vram_budget_mib):
            return model
    raise InferenceError("Insufficient or unavailable RAM/VRAM for the installed models.")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Ollama:
    def __init__(self):
        self._client = build_opener(ProxyHandler({}), NoRedirect())

    def _request(self, path: str, payload: dict | None = None, timeout: int = 5) -> dict:
        request = Request(
            "http://127.0.0.1:11434" + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._client.open(request, timeout=timeout) as response:
                body = response.read(2 * 1024 * 1024 + 1)
            if len(body) > 2 * 1024 * 1024:
                raise InferenceError("Ollama returned an oversized response.")
            result = json.loads(body)
        except HTTPError as error:
            raise InferenceError(f"Ollama returned HTTP {error.code}.") from error
        except (URLError, OSError, HTTPException) as error:
            raise InferenceError("Ollama is unavailable or timed out on 127.0.0.1:11434.") from error
        except ValueError as error:
            raise InferenceError("Ollama returned invalid JSON.") from error
        if not isinstance(result, dict):
            raise InferenceError("Ollama returned an invalid response.")
        return result

    def _models(self, path: str) -> list[dict]:
        models = self._request(path).get("models")
        if not isinstance(models, list) or any(not isinstance(item, dict) for item in models):
            raise InferenceError("Ollama returned an invalid model list.")
        return models

    def installed_models(self) -> set[str]:
        return {
            item["name"]
            for item in self._models("/api/tags")
            if isinstance(item.get("name"), str)
            and isinstance(item.get("size"), int)
            and item["size"] > 0
            and not item.get("remote_host")
            and not item.get("remote_model")
        }

    def require_idle(self) -> None:
        if self._models("/api/ps"):
            raise InferenceError("Ollama still has a model loaded. Wait for it to unload before retrying.")

    def available(self) -> bool:
        try:
            return isinstance(self._request("/api/version", timeout=1).get("version"), str)
        except InferenceError:
            return False

    def generate(
        self, model: Model, prompt: str, *, spoken: bool = False,
        history: Sequence[tuple[str, str]] = (),
    ) -> str:
        messages = []
        if spoken:
            messages.append({"role": "system", "content": SPOKEN_INSTRUCTIONS})
        for question, reply in history:
            messages.extend(({"role": "user", "content": question}, {"role": "assistant", "content": reply}))
        messages.append({"role": "user", "content": prompt})
        result = self._request(
            "/api/chat",
            {
                "model": model.tag,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": 0,
                "options": {"num_ctx": 4096, "num_predict": 96 if spoken else 1024},
            },
            timeout=120,
        )
        message = result.get("message")
        if result.get("done") is True and isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
        raise InferenceError("Ollama returned no completed text response.")


def ask_local(prompt: str, report_model=None, *, spoken: bool = False, history=()) -> str:
    if not prompt.strip() or len(prompt.encode("utf-8")) > 8000:
        raise InferenceError("Provide a nonempty prompt of at most 8000 UTF-8 bytes.")
    with inference_lease() as acquired:
        if not acquired:
            raise InferenceError("Tuesday is already handling an inference request.")
        provider = Ollama()
        provider.require_idle()
        model = select_model(provider.installed_models(), snapshot())
        if report_model is not None:
            report_model(model.tag)
        return provider.generate(model, prompt, spoken=spoken, history=history)
