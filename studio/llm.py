"""Two model transports for the Ask tab: Google Gemini, and any endpoint that
speaks the OpenAI chat-completions shape (OpenAI itself, or a local router).

The API key lives in this process's environment and is never sent to the
browser. Model-written code runs in a separate process (see studio/ask.py).
"""

import json
import os
import re
import urllib.error
import urllib.request

PROVIDERS = ("gemini", "openai")
KEY_ENV = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
DEFAULT_BASE = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
}
DEFAULT_MODEL = {"gemini": "gemini-2.5-flash", "openai": "gpt-4o-mini"}
TIMEOUT = 60

SYSTEM = (
    "You are the analysis engine inside DataPilot Studio, a local data workspace.\n"
    "Write one Python snippet that answers the user's question about a pandas "
    "DataFrame named df.\n"
    "Rules:\n"
    "1. Use only pandas (as pd), numpy (as np) and matplotlib.pyplot (as plt). "
    "Imports are blocked.\n"
    "2. Assign the final answer to a variable named result. It may be a "
    "DataFrame, a Series, a number or a string.\n"
    "3. If a chart is the best answer, draw it with plt and assign the figure "
    "to fig. Add a title and axis labels.\n"
    "4. Do not read files, call the network, read environment variables, or "
    "use input/print.\n"
    "5. Handle missing values and dtypes defensively; columns may contain NaNs.\n"
    "6. Answer the question directly: group, aggregate, filter or correlate as "
    "needed.\n"
    "7. Return ONLY the code. No markdown fences, no explanations."
)


class LLMError(Exception):
    """The model endpoint could not answer."""


class LLMUnavailable(LLMError):
    """No provider is configured in the server environment."""


def settings():
    """Read the provider, model, base URL and key from the environment."""
    provider = (os.environ.get("DATAPILOT_LLM_PROVIDER") or "").strip().lower()
    base_override = (os.environ.get("DATAPILOT_LLM_BASE_URL") or "").strip()
    if provider not in PROVIDERS:
        # Auto-detect: a key picks the provider; a custom base URL defaults to
        # the OpenAI-compatible shape because that is what local routers speak.
        if os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.environ.get("OPENAI_API_KEY") or base_override:
            provider = "openai"
        else:
            provider = ""
    key = os.environ.get(KEY_ENV[provider], "") if provider else ""
    base = (base_override or DEFAULT_BASE.get(provider, "")).rstrip("/")
    model = (os.environ.get("DATAPILOT_LLM_MODEL") or "").strip()
    if not model and provider:
        model = DEFAULT_MODEL[provider]
    return {"provider": provider, "model": model, "base": base, "key": key}


def status():
    """What the UI needs to know, without ever exposing the key."""
    cfg = settings()
    if not cfg["provider"]:
        return {
            "configured": False,
            "provider": None,
            "model": None,
            "reason": "No model connected. Set GEMINI_API_KEY, or OPENAI_API_KEY "
                      "(plus DATAPILOT_LLM_BASE_URL for an OpenAI-compatible endpoint).",
        }
    if cfg["provider"] == "gemini" and not cfg["key"]:
        return {
            "configured": False,
            "provider": "gemini",
            "model": cfg["model"],
            "reason": "GEMINI_API_KEY is not set in the environment Studio was started from.",
        }
    if cfg["provider"] == "openai" and not cfg["key"] and cfg["base"] == DEFAULT_BASE["openai"]:
        return {
            "configured": False,
            "provider": "openai",
            "model": cfg["model"],
            "reason": "OPENAI_API_KEY is not set in the environment Studio was started from.",
        }
    return {"configured": True, "provider": cfg["provider"], "model": cfg["model"], "reason": None}


def build_prompt(question, schema_text):
    return SYSTEM + "\n\nDataset:\n" + schema_text + "\n\nQuestion: " + question


def generate_code(question, schema_text):
    """Ask the configured endpoint for one pandas snippet and return clean code."""
    cfg = settings()
    if not cfg["provider"]:
        raise LLMUnavailable(status()["reason"])
    prompt = build_prompt(question, schema_text)
    if cfg["provider"] == "gemini":
        text = _gemini(cfg, prompt)
    else:
        text = _openai(cfg, prompt)
    return extract_code(text)


def _gemini(cfg, prompt):
    url = f"{cfg['base']}/models/{cfg['model']}:generateContent"
    headers = {"Content-Type": "application/json", "X-Goog-Api-Key": cfg["key"]}
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0},
    }
    data = _post_json(url, body, headers)
    try:
        candidate = data["candidates"][0]
        text = "".join(part.get("text", "") for part in candidate["content"]["parts"])
    except (KeyError, IndexError, TypeError):
        reason = (data.get("candidates") or [{}])[0].get("finishReason") if isinstance(data, dict) else None
        raise LLMError(f"Gemini returned no text ({reason or 'empty response'}).")
    if not text.strip():
        raise LLMError("Gemini returned an empty answer.")
    return text


def _openai(cfg, prompt):
    url = cfg["base"] + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if cfg["key"]:
        headers["Authorization"] = "Bearer " + cfg["key"]
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
    }
    data = _post_json(url, body, headers)
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMError("The endpoint returned an answer in an unexpected shape.")


def _post_json(url, body, headers, timeout=TIMEOUT):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")
        except Exception:
            pass
        if exc.code in (401, 403):
            raise LLMError(f"The endpoint rejected the API key (HTTP {exc.code}).")
        if exc.code == 429:
            raise LLMError("The endpoint is rate-limiting requests right now (HTTP 429).")
        message = _detail_message(detail)
        suffix = f" {message}" if message else ""
        raise LLMError(f"The endpoint answered HTTP {exc.code}.{suffix}")
    except (urllib.error.URLError, TimeoutError, OSError):
        raise LLMError(f"No model endpoint answered at {url}. Is the server or router running?")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise LLMError("The endpoint returned a non-JSON response.")


def _detail_message(detail):
    try:
        payload = json.loads(detail)
        message = payload.get("error")
        if isinstance(message, dict):
            message = message.get("message")
        return str(message or "")[:300]
    except (json.JSONDecodeError, AttributeError):
        return ""


def extract_code(text):
    """Take the model's answer and return compilable Python."""
    if not text or not text.strip():
        raise LLMError("The model returned an empty answer.")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    candidate = max(blocks, key=len) if blocks else text
    code = candidate.strip()
    code = re.sub(r"^```[a-zA-Z]*\s*", "", code)
    code = re.sub(r"\s*```$", "", code).strip()
    try:
        compile(code, "<datapilot-ask>", "exec")
    except SyntaxError:
        # Models sometimes prepend a sentence before the code block.
        lines = code.splitlines()
        for start in range(1, min(4, len(lines))):
            trial = "\n".join(lines[start:]).strip()
            if not trial:
                continue
            try:
                compile(trial, "<datapilot-ask>", "exec")
            except SyntaxError:
                continue
            code = trial
            break
        else:
            raise LLMError("The model's answer was not valid Python.")
    return code
