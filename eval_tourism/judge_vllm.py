import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Type, Union

from pydantic import BaseModel
from deepeval.models import DeepEvalBaseLLM
from openai import OpenAI, AsyncOpenAI


def _extract_json_object(text: str) -> str:
    """
    Extract the FIRST complete JSON object from LLM output using brace balancing,
    while respecting JSON strings and escape sequences.
    """
    s = (text or "").strip()
    if not s:
        return s

    if s.startswith("{") and s.endswith("}"):
        return s

    start = s.find("{")
    if start == -1:
        return s

    depth = 0
    in_str = False
    esc = False

    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]

    return s[start:]


def _repair_common_json_issues(obj_text: str) -> str:
    """
    Best-effort repairs:
    - strip markdown code fences
    - normalize smart quotes
    - remove newlines inside JSON
    - clip to outermost { ... }
    """
    t = (obj_text or "").strip()

    # remove markdown fences
    t = re.sub(r"^\s*```(?:json)?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*```\s*$", "", t)

    # normalize quotes
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")

    # remove problematic newlines
    t = t.replace("\n", " ").replace("\r", " ")

    # clip to outermost JSON
    l = t.find("{")
    r = t.rfind("}")
    if l != -1 and r != -1 and r > l:
        t = t[l:r+1]

    # close any braces left open outside of strings
    if t.lstrip().startswith("{"):
        depth = 0
        in_str = False
        esc = False
        for ch in t:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

        if (not in_str) and depth > 0:
            t = t + ("}" * depth)

    return t

def _looks_truncated_json(t: str) -> bool:
    """
    Detect truncation / imbalance outside of strings.
    """
    s = (t or "").strip()
    if not s:
        return True

    depth = 0
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return True

    return depth != 0 or in_str


def _schema_hint(schema: Type[BaseModel]) -> str:
    try:
        keys = list(schema.model_fields.keys())  # pydantic v2
    except Exception:
        try:
            keys = list(schema.__fields__.keys())  # pydantic v1
        except Exception:
            keys = []

    if not keys:
        return "Return ONLY a single JSON object that matches the required schema."

    if "truths" in keys:
        return (
            "Return ONLY JSON. The key 'truths' must be a JSON array of strings. "
            "Limit to at most 20 items, remove duplicates, and do NOT repeat the same sentence."
        )

    return f"Return ONLY JSON with keys: {keys}. Do not add extra keys or any explanation."


def _dump_bad_json(raw_text: str, prompt: str, dump_dir: Path) -> Path:
    dump_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"bad_json_{ts}_{uuid.uuid4().hex[:16]}.txt"
    p = dump_dir / name
    p.write_text(
        "### RAW_OUTPUT\n"
        + (raw_text or "")
        + "\n\n### PROMPT\n"
        + (prompt or "")
        + "\n",
        encoding="utf-8",
        errors="ignore",
    )
    return p


class CustomVLLMJudge(DeepEvalBaseLLM):
    """
    DeepEval calls:
      - load_model()
      - generate(prompt, schema=...)
      - a_generate(prompt, schema=...)  (async)

    This judge talks to an OpenAI-compatible vLLM server.
    It tries hard to produce valid JSON for schema-based outputs.
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        super().__init__()
        self.model_id = model_id or os.getenv("EVAL_MODEL_ID", "taide/Gemma-3-TAIDE-12b-Chat")
        self.base_url = base_url or os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        self.api_key = api_key or os.getenv("VLLM_API_KEY", "EMPTY")

        self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        self.aclient = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)

        self.temperature = float(os.getenv("EVAL_TEMPERATURE", "0"))
        self.max_tokens = int(os.getenv("EVAL_MAX_TOKENS", "2048"))

        self.dump_dir = Path(os.getenv("EVAL_BAD_JSON_DIR", "./bad_json"))
        self.guided_mode = os.getenv("VLLM_GUIDED_MODE", "guided_json").strip()
        self.repair_rounds = int(os.getenv("EVAL_JSON_REPAIR_ROUNDS", "2"))

    def load_model(self):
        return None

    def get_model_name(self):
        return f"vLLM({self.model_id})"

    def _make_extra_body(self, schema: Optional[Type[BaseModel]]):
        if schema is None:
            return None

        schema_dict = schema.model_json_schema()

        if self.guided_mode == "guided_json":
            extra_body = {"guided_json": schema_dict}
            backend = os.getenv("VLLM_GUIDED_DECODING_BACKEND")
            if backend:
                extra_body["guided_decoding_backend"] = backend
            return extra_body

        if self.guided_mode == "guided_decoding":
            return {"guided_decoding": {"type": "json", "json_schema": schema_dict}}

        if self.guided_mode in ("none", "off", "disable", "disabled"):
            return None

        return {"guided_json": schema_dict}

    def _coerce_to_schema(self, obj: Any, schema: Type[BaseModel]) -> BaseModel:
        if hasattr(schema, "model_validate"):  # pydantic v2
            return schema.model_validate(obj)  # type: ignore[attr-defined]
        return schema.parse_obj(obj)  # pydantic v1  # type: ignore[attr-defined]

    def generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None, **kwargs) -> Union[str, BaseModel]:
        extra_body = self._make_extra_body(schema)
        temperature = kwargs.pop("temperature", self.temperature)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)

        base_system = "You are a strict JSON generator. Do not output markdown. Do not output any explanation."
        if schema is not None:
            base_system += " " + _schema_hint(schema)

        messages = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": prompt},
        ]

        last_text = ""
        last_err: Optional[Exception] = None

        for _ in range(1 + self.repair_rounds):
            resp = self.client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
                **kwargs,
            )

            last_text = resp.choices[0].message.content or ""

            if schema is None:
                return last_text

            obj_text = _extract_json_object(last_text)
            obj_text = _repair_common_json_issues(obj_text)

            if not _looks_truncated_json(obj_text):
                try:
                    obj = json.loads(obj_text)
                    return self._coerce_to_schema(obj, schema)
                except Exception as e:
                    last_err = e
            else:
                last_err = ValueError("Model output looks truncated (unbalanced braces/quotes).")

            repair_instruction = (
                "The previous output was invalid JSON or did not match the required schema. "
                "Return a corrected JSON object ONLY. No other text. "
                "If the list is too long, keep it concise (<= 20 items) and remove duplicates."
            )
            messages = [
                {"role": "system", "content": base_system},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": last_text},
                {"role": "user", "content": repair_instruction},
            ]

        try:
            _dump_bad_json(last_text, prompt, self.dump_dir)
        except Exception:
            pass

        raise RuntimeError(f"Failed to produce valid JSON after retries. Last error: {last_err}")

    async def a_generate(self, prompt: str, schema: Optional[Type[BaseModel]] = None, **kwargs) -> Union[str, BaseModel]:
        extra_body = self._make_extra_body(schema)
        temperature = kwargs.pop("temperature", self.temperature)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)

        base_system = "You are a strict JSON generator. Do not output markdown. Do not output any explanation."
        if schema is not None:
            base_system += " " + _schema_hint(schema)

        messages = [
            {"role": "system", "content": base_system},
            {"role": "user", "content": prompt},
        ]

        last_text = ""
        last_err: Optional[Exception] = None

        for _ in range(1 + self.repair_rounds):
            resp = await self.aclient.chat.completions.create(
                model=self.model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
                **kwargs,
            )

            last_text = resp.choices[0].message.content or ""

            if schema is None:
                return last_text

            obj_text = _extract_json_object(last_text)
            obj_text = _repair_common_json_issues(obj_text)

            if not _looks_truncated_json(obj_text):
                try:
                    obj = json.loads(obj_text)
                    return self._coerce_to_schema(obj, schema)
                except Exception as e:
                    last_err = e
            else:
                last_err = ValueError("Model output looks truncated (unbalanced braces/quotes).")

            repair_instruction = (
                "The previous output was invalid JSON or did not match the required schema. "
                "Return a corrected JSON object ONLY. No other text. "
                "If the list is too long, keep it concise (<= 20 items) and remove duplicates."
            )
            messages = [
                {"role": "system", "content": base_system},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": last_text},
                {"role": "user", "content": repair_instruction},
            ]

        try:
            _dump_bad_json(last_text, prompt, self.dump_dir)
        except Exception:
            pass

        raise RuntimeError(f"Failed to produce valid JSON after retries. Last error: {last_err}")