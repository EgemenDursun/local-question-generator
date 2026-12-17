import os
import re
import json
import datetime
from collections import Counter
import ollama
from openai import OpenAI, RateLimitError, BadRequestError
from dotenv import load_dotenv

# Load variables from the .env file
load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "local").lower()

# Max tokens the local model may generate. JSON with a step-by-step solution did not fit
# in 256 tokens and was cut off into broken JSON; 1024 is enough.
LOCAL_NUM_PREDICT = 1024

# How many times to retry when the model returns broken/invalid JSON
MAX_JSON_ATTEMPTS = 3

# In cloud mode, set up the OpenAI-compatible Groq client
groq_client = None
if PROVIDER == "groq":
    groq_client = OpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1"
    )


# ---------------------------------------------------------------------------
# Request counter: requests per step and today's total
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USAGE_FILE = os.path.join(PROJECT_ROOT, "data", "llm_usage.json")
# Daily request limit of the Groq account (the 429 error said "Limit 100")
GROQ_DAILY_LIMIT = int(os.getenv("GROQ_DAILY_LIMIT", "100"))

session_usage = Counter()  # This run: purpose -> request count


def _record_request(purpose: str) -> None:
    session_usage[purpose] += 1
    today = datetime.date.today().isoformat()
    try:
        with open(USAGE_FILE, "r", encoding="utf-8") as f:
            usage = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        usage = {}
    # Keep only the last 7 days
    usage = {d: v for d, v in usage.items()
             if d >= (datetime.date.today() - datetime.timedelta(days=7)).isoformat()}
    day = usage.setdefault(today, {}).setdefault(PROVIDER, {})
    day[purpose] = day.get(purpose, 0) + 1
    with open(USAGE_FILE, "w", encoding="utf-8") as f:
        json.dump(usage, f, ensure_ascii=False, indent=2)


def today_request_count(provider: str = None) -> int:
    try:
        with open(USAGE_FILE, "r", encoding="utf-8") as f:
            usage = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return 0
    day = usage.get(datetime.date.today().isoformat(), {})
    return sum(day.get(provider or PROVIDER, {}).values())


def usage_summary() -> str:
    total = sum(session_usage.values())
    parts = ", ".join(f"{k}: {v}" for k, v in session_usage.most_common())
    text = f"Model requests this run: {total} ({parts or '-'})."
    if PROVIDER == "groq":
        used = today_request_count("groq")
        text += (f" Groq requests from this project today: {used}/{GROQ_DAILY_LIMIT}"
                 " (approximate; Groq counts the last 24 hours, including other usage).")
    return text


class LLMError(RuntimeError):
    """Raised when the model returns no usable JSON after several attempts."""


class RateLimitedError(LLMError):
    """The provider's request quota is used up (e.g. Groq daily limit); retrying will not help."""


def _raw_completion(system_prompt: str, user_prompt: str, role: str, temperature: float,
                    purpose: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    if PROVIDER == "groq":
        try:
            response = groq_client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=messages,
                response_format={"type": "json_object"},
                temperature=temperature
            )
        except RateLimitError as e:
            raise RateLimitedError(f"Groq request limit reached: {e}") from e
        except BadRequestError as e:
            # In json_object mode Groq returns 400 "json_validate_failed" when the output is
            # not valid JSON (usually LaTeX backslashes: \frac, \binom). The output comes in the
            # error body; we return it to repair it ourselves, else chat_json retries as usual.
            body = e.body if isinstance(e.body, dict) else {}
            err = body.get("error", body) if isinstance(body.get("error", body), dict) else body
            if err.get("code") != "json_validate_failed":
                raise
            _record_request(purpose)  # Groq still counts this request
            return err.get("failed_generation") or ""
        _record_request(purpose)
        return response.choices[0].message.content or ""

    # Default: local Ollama
    local_model = "qwen2.5-coder:3b" if role == "coder" else "qwen2.5:3b"
    response = ollama.chat(
        model=local_model,
        messages=messages,
        format="json",
        options={
            "temperature": temperature,
            "repeat_penalty": 1.2,
            "num_predict": LOCAL_NUM_PREDICT
        }
    )
    _record_request(purpose)
    return response["message"]["content"] or ""


def _parse_json_object(content: str) -> dict:
    text = content.strip()
    # Some models wrap the JSON in a ```json ... ``` block
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    # strict=False: also accept raw newlines inside strings
    data = json.loads(_escape_latex_backslashes(text), strict=False)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object, got {type(data).__name__}.")
    return _restore_latex(data)


# LaTeX commands starting with \\b \\f \\n \\r \\t, which are valid JSON escapes. Written with a
# single backslash, JSON silently turns them into control characters (\\neq -> newline + "eq").
_LATEX_ESCAPE_WORDS = {
    "binom", "beta", "bar", "big", "bigl", "bigr", "bigg", "biggl", "biggr", "begin",
    "boldsymbol", "bmatrix", "bullet", "bot", "bf",
    "frac", "forall", "flat",
    "neq", "ne", "nabla", "nu", "not", "ni", "neg", "nleq", "ngeq", "nmid", "newline",
    "right", "rho", "rangle", "rightarrow", "rfloor", "rceil", "rm",
    "theta", "tau", "times", "text", "textbf", "textit", "tfrac", "tan", "tanh",
    "to", "top", "tilde", "triangle",
}
_JSON_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/]|([bfnrt])([a-zA-Z]*)|.)', re.S)


def _escape_latex_backslashes(text: str) -> str:
    """Makes LaTeX written with single backslashes inside JSON strings valid JSON.
    Escape pairs are consumed left to right, so correctly written \\\\ pairs stay intact."""
    def repl(m):
        whole, token, letter, rest = m.group(0), m.group(1), m.group(2), m.group(3)
        if letter is None and (len(token) == 5 or token in ('"', "\\", "/")):
            return whole                                   # \\uXXXX, \\", \\\\, \\/ : valid
        if letter:
            if letter + rest in _LATEX_ESCAPE_WORDS:
                return "\\\\" + token                          # \\frac -> \\\\frac
            return whole                                   # \\nThe: a real newline
        return "\\\\" + token                                  # \\lambda, \\(, \\underbrace ...
    return _JSON_ESCAPE.sub(repl, text)


def _restore_latex(value):
    """JSON decodes \\f and \\b as form feed/backspace, so \\frac becomes "rac" and \\binom
    "inom". Math text never contains these control characters, so they are turned back into LaTeX."""
    if isinstance(value, str):
        return value.replace("\x0c", "\\f").replace("\x08", "\\b")
    if isinstance(value, dict):
        return {k: _restore_latex(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_latex(v) for v in value]
    return value


def chat_json(system_prompt: str, user_prompt: str, role: str = "general",
              temperature: float = 0.2, required_keys: tuple = (),
              purpose: str = "other") -> dict:
    """
    Sends a request to the selected provider (local Ollama or Groq) and returns the parsed
    dict. Retries on broken JSON or missing keys; raises LLMError if every attempt fails.
    purpose: step name shown in the request counter (e.g. "generation", "verify_code").
    """
    last_error = None
    for attempt in range(1, MAX_JSON_ATTEMPTS + 1):
        try:
            content = _raw_completion(system_prompt, user_prompt, role, temperature, purpose)
            data = _parse_json_object(content)
            missing = [k for k in required_keys if k not in data]
            if missing:
                raise ValueError(f"Missing key(s): {', '.join(missing)}")
            return data
        except (json.JSONDecodeError, ValueError) as e:
            last_error = e
            print(f" -> The model returned invalid JSON (attempt {attempt}/{MAX_JSON_ATTEMPTS}): {e}")

    raise LLMError(f"The model returned no valid JSON in {MAX_JSON_ATTEMPTS} attempts: {last_error}")
