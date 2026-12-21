"""Turn a pydantic model into a JSON schema the structured-output API accepts.

The API wants a self-contained schema: no $ref, every object closed with
additionalProperties: false and every property listed in required. Validation
keywords it may not support (lengths, ranges, patterns) are stripped; pydantic
still validates the reply afterwards.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

_DROP = {"title", "default", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
         "minLength", "maxLength", "pattern", "minItems", "maxItems", "format"}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [resolve(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = copy.deepcopy(defs[node["$ref"].rsplit("/", 1)[-1]])
            extra = {k: v for k, v in node.items() if k != "$ref"}
            return resolve({**target, **extra})
        out = {}
        for k, v in node.items():
            if k == "properties" and isinstance(v, dict):
                out[k] = {name: resolve(sub) for name, sub in v.items()}  # field names are kept, even "title"
            elif k not in _DROP:
                out[k] = resolve(v)
        if out.get("type") == "object" or "properties" in out:
            out["type"] = "object"
            out.setdefault("properties", {})
            out["required"] = list(out["properties"].keys())
            out["additionalProperties"] = False
        return out

    return resolve(schema)


def fill_missing(data: Any, schema: dict[str, Any], path: str = "") -> tuple[Any, list[str]]:
    """Fill fields a model left out with empty values ("" / [] / false), recursively.

    Strict schemas should prevent omissions, but some providers don't enforce them. Only
    strings, lists and booleans are filled; a missing enum or number still fails validation,
    because no empty value is safe for those. Returns the data and the paths filled.
    """
    filled: list[str] = []
    if isinstance(data, dict) and schema.get("type") == "object":
        out = dict(data)
        for name, sub in schema.get("properties", {}).items():
            where = f"{path}.{name}" if path else name
            if name not in out or out[name] is None:
                if "enum" in sub:
                    continue
                empty = {"string": "", "array": [], "boolean": False}.get(sub.get("type", ""))
                if empty is not None:
                    out[name] = copy.deepcopy(empty)
                    filled.append(where)
                continue
            out[name], more = fill_missing(out[name], sub, where)
            filled += more
        return out, filled
    if isinstance(data, list) and isinstance(schema.get("items"), dict):
        items = []
        for i, item in enumerate(data):
            new, more = fill_missing(item, schema["items"], f"{path}[{i}]")
            items.append(new)
            filled += more
        return items, filled
    return data, filled


def missing_fields(data: Any, schema: dict[str, Any]) -> list[str]:
    """Top-level required fields absent from a reply (for a precise repair message)."""
    if not isinstance(data, dict):
        return list(schema.get("properties", {}))
    return [k for k in schema.get("properties", {}) if k not in data]


class ReplyInvalid(ValueError):
    """A model's reply couldn't be turned into the expected structure."""


def validate_reply(model: type[BaseModel], schema: dict[str, Any], data: Any) -> tuple[BaseModel, list[str]]:
    """Fill harmless omissions, validate, then check essential content. Raises ReplyInvalid with a
    message precise enough to send back to the model as a repair request."""
    from pydantic import ValidationError

    if not isinstance(data, dict):
        raise ReplyInvalid("the reply was not a JSON object")
    filled_data, filled = fill_missing(data, schema)
    try:
        result = model.model_validate(filled_data)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'reply'}: {e['msg']}" for e in exc.errors()[:8])
        raise ReplyInvalid(details) from exc
    problems = result.content_problems() if hasattr(result, "content_problems") else []
    if problems:
        raise ReplyInvalid("; ".join(problems))
    return result, filled


def repair_request(problem: str, schema: dict[str, Any]) -> str:
    fields = ", ".join(schema.get("properties", {}))
    return (f"Your reply had a problem: {problem}\n"
            f"Reply again with the complete result, including every one of these fields: {fields}.")
