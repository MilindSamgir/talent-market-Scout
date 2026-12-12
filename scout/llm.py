"""LLM access: provider-agnostic model init and a structured-output call with retry + fallback."""
from __future__ import annotations

import os
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when structured output could not be obtained from primary or fallback model."""


def get_llm(fallback: bool = False):
    """Return a chat model, or None if no fallback model is configured."""
    from langchain.chat_models import init_chat_model

    name: Optional[str] = (
        os.getenv("FALLBACK_MODEL") if fallback else os.getenv("LLM_MODEL", "anthropic:claude-sonnet-5-5")
    )
    if not name:
        return None
    return init_chat_model(name)


def structured_call(schema: Type[T], messages: list, attempts: int = 3) -> T:
    """Call the model with a Pydantic schema. Retries on malformed output, then tries the fallback model."""
    last: Optional[Exception] = None
    for use_fallback in (False, True):
        llm = get_llm(use_fallback)
        if llm is None:
            continue
        runnable = llm.with_structured_output(schema)
        for _ in range(attempts):
            try:
                result = runnable.invoke(messages)
                if result is None:
                    raise ValueError("model returned no structured output")
                return result
            except Exception as exc:  # malformed output, validation error, API error
                last = exc
    raise LLMError(f"{schema.__name__}: {type(last).__name__ if last else 'no model available'}")
