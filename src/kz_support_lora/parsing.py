"""Сырой ответ модели → список вызовов `{"name", "arguments"}`.

Пустой список — модель ответила текстом. Сломанный вызов не теряется: он
возвращается с сырой строкой в `arguments` и не проходит схему.
"""

import json
import re

_CALL_START = re.compile(r'\{\s*"name"\s*:')


def _broken(text: str) -> dict:
    return {"name": "", "arguments": text}


def _call(value, text: str) -> dict:
    if not isinstance(value, dict) or not isinstance(value.get("name"), str):
        return _broken(text)
    # Qwen пишет arguments, Llama 3.1 — parameters.
    arguments = value.get("arguments", value.get("parameters", {}))
    return {"name": value["name"], "arguments": arguments}


def _json_calls(text: str) -> list[dict]:
    """Один или несколько JSON-объектов подряд (Llama разделяет их `;`)."""
    calls, position = [], 0
    while (position := text.find("{", position)) != -1:
        try:
            value, end = json.JSONDecoder().raw_decode(text, position)
        except json.JSONDecodeError:
            return [*calls, _broken(text[position:])]
        calls.append(_call(value, text[position:end]))
        position = end
    return calls


def parse(raw: str, fmt: str) -> list[dict]:
    """`fmt`: hermes (Qwen), llama, claude."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    text = text.replace("<|python_tag|>", "").strip()
    if fmt == "hermes":
        blocks = re.findall(
            r"<tool_call>(.*?)(?=</tool_call>|<tool_call>|\Z)", text, re.DOTALL
        )
        calls = []
        for block in blocks:
            try:
                calls.append(_call(json.loads(block), block.strip()))
            except json.JSONDecodeError:
                calls.append(_broken(block.strip()))
        if calls:
            return calls
        # JSON вызова без тегов — не родной формат, но и не ответ текстом.
        return [_broken(text)] if _CALL_START.search(text) else []
    match = _CALL_START.search(text)
    if match:
        return _json_calls(text[match.start() :].rstrip("` \n"))
    return [_broken(text)] if text.startswith("{") else []
