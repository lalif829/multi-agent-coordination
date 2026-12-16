"""LLM client wrapper: configurable endpoint, derived seeds, and one JSONL record per call.

Every LLM call in the study goes through `LLMClient.complete`, so token counts,
latency and parse outcomes are attributable to (run, condition, instance, seed,
stage, agent, round).
"""

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Native SWE-Debate hardcodes this model in the pipeline; keep it as the default.
DEFAULT_MODEL = "deepseek-v3"


def _env(*names: str, default: Optional[str] = None) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class LLMConfig:
    model: str = DEFAULT_MODEL
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    timeout: float = 60.0
    # Retries for transport/API errors only; parse retries are the caller's decision.
    max_retries: int = 3
    retry_backoff: float = 2.0
    # Some OpenAI-compatible providers reject `seed`; turn off for those.
    send_seed: bool = True
    # Newer OpenAI models reject `max_tokens` and require `max_completion_tokens`.
    token_param: str = "max_tokens"
    # The gpt-6* models reject any non-default temperature; turn off to use the model's default
    # sampling for every call (the requested value is still logged as `temperature_requested`).
    send_temperature: bool = True
    # Hard cap on requests this client sends (None = no cap); a capped call is logged as failed
    max_calls: Optional[int] = None
    log_path: Optional[str] = None

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            model=_env("COORD_MODEL", default=DEFAULT_MODEL),
            base_url=_env("COORD_API_BASE", "OPENAI_API_BASE", "CUSTOM_LLM_API_BASE"),
            api_key=_env("COORD_API_KEY", "OPENAI_API_KEY", "CUSTOM_LLM_API_KEY"),
            timeout=float(_env("COORD_TIMEOUT", default="60")),
            max_retries=int(_env("COORD_MAX_RETRIES", default="3")),
            send_seed=_env_bool("COORD_SEND_SEED", True),
            token_param=_env("COORD_TOKEN_PARAM", default="max_tokens"),
            send_temperature=_env_bool("COORD_SEND_TEMPERATURE", True),
            max_calls=int(_env("COORD_MAX_CALLS")) if _env("COORD_MAX_CALLS") else None,
            log_path=_env("COORD_LOG_PATH"),
        )


def derive_seed(*parts: Any) -> int:
    """Deterministic 31-bit seed from arbitrary parts, e.g. (instance, condition, seed, agent, round)."""
    key = "\x1f".join(str(p) for p in parts)
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF


def hash_messages(messages: List[Dict[str, Any]]) -> str:
    payload = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class CallRecord:
    call_id: str
    ts: str
    model: str
    seed: Optional[int]
    # Temperature actually sent (None = provider default) and the value the pipeline asked for
    temperature: Optional[float]
    max_tokens: Optional[int]
    prompt_hash: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    latency_ms: float
    attempts: int
    ok: bool
    error: Optional[str] = None
    temperature_requested: Optional[float] = None
    response_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    # Run context (run_id, condition, instance_id, seed, cache_version, ...) and per-call tags
    # (stage, agent_id, round). Kept as dicts so new keys don't require schema changes.
    context: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResult:
    text: str
    record: CallRecord


class CallLimitExceeded(RuntimeError):
    """The client's max_calls budget is spent."""


class CallLogger:
    """Thread-safe JSONL appender. A logger with no path keeps records in memory only."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.records: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def write(self, event: Dict[str, Any]) -> None:
        with self._lock:
            self.records.append(event)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")


class LLMClient:
    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        call_logger: Optional[CallLogger] = None,
        client: Any = None,
    ):
        self.config = config or LLMConfig.from_env()
        self.call_logger = call_logger or CallLogger(self.config.log_path)
        self.context: Dict[str, Any] = {}
        self.calls_made = 0
        self._count_lock = threading.Lock()
        if client is None:
            from openai import OpenAI

            client = OpenAI(
                base_url=self.config.base_url or None,
                api_key=self.config.api_key or "missing-api-key",
                timeout=self.config.timeout,
            )
        self._client = client

    def set_context(self, **context: Any) -> None:
        """Replace the run context attached to every subsequent record."""
        self.context = dict(context)

    def update_context(self, **context: Any) -> None:
        self.context.update(context)

    def reset_call_count(self) -> None:
        with self._count_lock:
            self.calls_made = 0

    def _reserve_call(self) -> bool:
        with self._count_lock:
            if self.config.max_calls is not None and self.calls_made >= self.config.max_calls:
                return False
            self.calls_made += 1
            return True

    def seed_for(self, tags: Dict[str, Any], prompt_hash: str) -> int:
        # The prompt hash keeps repeated same-stage calls (e.g. each DFS step) on distinct seeds;
        # agent_id separates agents that receive byte-identical prompts.
        return derive_seed(
            self.context.get("instance_id"),
            self.context.get("condition"),
            self.context.get("seed", 0),
            tags.get("stage"),
            tags.get("agent_id"),
            tags.get("round"),
            tags.get("attempt", 0),
            prompt_hash,
        )

    def complete(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        tags: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
    ) -> LLMResult:
        tags = dict(tags or {})
        prompt_hash = hash_messages(messages)
        if seed is None:
            seed = self.seed_for(tags, prompt_hash)

        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "timeout": self.config.timeout,
        }
        if self.config.send_temperature:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs[self.config.token_param] = max_tokens
        if self.config.send_seed:
            kwargs["seed"] = seed

        start = time.monotonic()
        attempts = 0
        last_error: Optional[Exception] = None
        response = None
        if not self._reserve_call():
            last_error = CallLimitExceeded(f"call limit of {self.config.max_calls} reached")
        while last_error is None and attempts <= self.config.max_retries:
            attempts += 1
            try:
                response = self._client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # provider SDKs raise many exception types
                if attempts > self.config.max_retries:
                    last_error = e
                    break
                time.sleep(self.config.retry_backoff ** (attempts - 1))
        latency_ms = (time.monotonic() - start) * 1000

        usage = getattr(response, "usage", None) if response is not None else None
        record = CallRecord(
            call_id=uuid.uuid4().hex,
            ts=datetime.now(timezone.utc).isoformat(),
            model=self.config.model,
            seed=seed if self.config.send_seed else None,
            temperature=temperature if self.config.send_temperature else None,
            max_tokens=max_tokens,
            prompt_hash=prompt_hash,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            latency_ms=round(latency_ms, 1),
            attempts=attempts,
            ok=response is not None,
            error=None if response is not None else repr(last_error),
            response_model=getattr(response, "model", None),
            system_fingerprint=getattr(response, "system_fingerprint", None),
            temperature_requested=temperature,
            context=dict(self.context),
            tags=tags,
        )
        self.call_logger.write({"event": "llm_call", **asdict(record)})

        if response is None:
            raise last_error  # type: ignore[misc]

        text = response.choices[0].message.content or ""
        return LLMResult(text=text, record=record)

    def log_parse(self, call_id: str, ok: bool, error: Optional[str] = None, **tags: Any) -> None:
        """Record whether a call's output parsed, linked to the call by call_id."""
        self.call_logger.write(
            {
                "event": "parse",
                "call_id": call_id,
                "ok": ok,
                "error": error,
                "ts": datetime.now(timezone.utc).isoformat(),
                "context": dict(self.context),
                "tags": tags,
            }
        )
