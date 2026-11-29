"""Claude API plumbing for the offline LLM baseline: usage parsing, cost, response
cache, token counting, the Batch API client, and the spend ledger.

Rules this module follows:
- Cost uses the three input fields separately (uncached input, cache write, cache
  read) plus output. A missing field raises; it is never treated as zero.
- All prices come from configs/costs.yaml.
- Cache keys and token counts are per model, never per prompt alone.
- Batch results come back in any order and are joined on `custom_id` only.
- Any spending run prints an estimate, needs `--confirm`, and is refused if recorded
  spend plus the estimate would pass `budget.hard_stop_usd`.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT
DEFAULT_RATE_CARD = ROOT / "configs" / "costs.yaml"
DEFAULT_CACHE_DIR = ROOT / "cache"
DEFAULT_BATCH_STATE_DIR = ROOT / "results" / "batches"
DEFAULT_LEDGER_PATH = ROOT / "results" / "spend_ledger.jsonl"


def load_env(path: Path | str | None = None, *, override: bool = False) -> list[str]:
    """Load the project's `.env` into os.environ. Returns the variable names set,
    never their values."""
    from dotenv import dotenv_values

    env_path = Path(path) if path else PROJECT_ROOT / ".env"
    if not env_path.exists():
        return []
    loaded = []
    for name, value in dotenv_values(env_path).items():
        if value and (override or not os.environ.get(name)):
            os.environ[name] = value
            loaded.append(name)
    return loaded


# ---------------------------------------------------------------------------------
# Usage blocks
# ---------------------------------------------------------------------------------

ANTHROPIC_USAGE_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


class UsageFieldMissing(KeyError):
    """A usage block did not report a required field."""


class UsageNotCostable(ValueError):
    """Costing was attempted on usage whose cache fields were never reported."""


@dataclass(frozen=True)
class Usage:
    """Four separate token counts from one response (or a sum of responses).

    The cache fields are `None` when a provider does not report them; `None` is not
    zero, and `as_cost_kwargs` refuses to price it.
    """

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    model: str | None = None
    provider: str | None = None

    @property
    def cache_fields_reported(self) -> bool:
        return (
            self.cache_creation_input_tokens is not None
            and self.cache_read_input_tokens is not None
        )

    def as_cost_kwargs(self) -> dict[str, int]:
        if not self.cache_fields_reported:
            raise UsageNotCostable(
                f"provider {self.provider!r} did not report cache token fields for "
                f"model {self.model!r}; they are null, not zero, so this response "
                "cannot be priced."
            )
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_input_tokens,
            "cache_write_tokens": self.cache_creation_input_tokens,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "output_tokens": self.output_tokens,
        }

    def __add__(self, other: "Usage") -> "Usage":
        """Sum two usages field by field. A cache field is `None` if either side is."""
        if not isinstance(other, Usage):
            return NotImplemented

        def add(a: int | None, b: int | None) -> int | None:
            return None if a is None or b is None else a + b

        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_creation_input_tokens=add(
                self.cache_creation_input_tokens, other.cache_creation_input_tokens
            ),
            cache_read_input_tokens=add(
                self.cache_read_input_tokens, other.cache_read_input_tokens
            ),
            model=self.model if self.model == other.model else None,
            provider=self.provider if self.provider == other.provider else None,
        )


def _require_int(block: Mapping[str, Any], field: str) -> int:
    if field not in block:
        raise UsageFieldMissing(
            f"usage block is missing {field!r}. Present fields: {sorted(block)}. "
            "A missing usage field is an error, not zero."
        )
    value = block[field]
    if value is None:
        raise UsageFieldMissing(f"usage field {field!r} is null; expected an integer")
    if isinstance(value, bool) or not isinstance(value, int):
        raise UsageFieldMissing(f"usage field {field!r} is {value!r}, expected an int")
    if value < 0:
        raise UsageFieldMissing(f"usage field {field!r} is negative: {value}")
    return value


def parse_usage(
    usage_block: Mapping[str, Any] | Any,
    *,
    model: str | None = None,
    provider: str | None = "anthropic",
    cache_fields_reported: bool = True,
) -> Usage:
    """Parse a response's usage block (a mapping or an SDK object). Every required
    field must be present and a non-negative int."""
    if usage_block is None:
        raise UsageFieldMissing("response carried no usage block at all")

    if not isinstance(usage_block, Mapping):
        usage_block = {
            f: getattr(usage_block, f) for f in ANTHROPIC_USAGE_FIELDS if hasattr(usage_block, f)
        }

    required = ("input_tokens", "output_tokens")
    if cache_fields_reported:
        required = ANTHROPIC_USAGE_FIELDS

    values = {f: _require_int(usage_block, f) for f in required}
    return Usage(
        input_tokens=values["input_tokens"],
        output_tokens=values["output_tokens"],
        cache_creation_input_tokens=values.get("cache_creation_input_tokens"),
        cache_read_input_tokens=values.get("cache_read_input_tokens"),
        model=model,
        provider=provider,
    )


class CachingNotEngaged(RuntimeError):
    """A run expected prompt caching and no request cached anything."""


def assert_caching_engaged(usages, *, model: str, prefix_tokens: int) -> None:
    """Raise if no request in a run wrote or read the prompt cache. The API returns no
    error for a prefix that is too short to cache, so this is the only way to notice."""
    usages = list(usages)
    if not usages:
        raise CachingNotEngaged(f"{model}: no usage blocks to check")
    wrote = sum((u.cache_creation_input_tokens or 0) for u in usages)
    read = sum((u.cache_read_input_tokens or 0) for u in usages)
    if wrote == 0 and read == 0:
        raise CachingNotEngaged(
            f"{model}: caching never engaged across {len(usages)} requests "
            f"(prefix {prefix_tokens:,} tokens). Either the prefix is below this "
            "model's minimum cacheable length, or cache_control was not set."
        )


# ---------------------------------------------------------------------------------
# Cost, from configs/costs.yaml
# ---------------------------------------------------------------------------------

TOKENS_PER_UNIT = 1_000_000


class UnknownModelError(KeyError):
    """A model id or alias is not in the rate card."""


@lru_cache(maxsize=8)
def load_rate_card(path: str | Path = DEFAULT_RATE_CARD) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        card = yaml.safe_load(fh)
    unit = card.get("rate_unit")
    if unit != "per_1m_tokens":
        raise ValueError(f"{path}: rate_unit is {unit!r}; only 'per_1m_tokens' is supported")
    return card


def resolve_model(model: str, card: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Resolve a model id or alias to (provider, model_id, entry). Exact id first,
    then alias; an alias shared by two providers is an error."""
    matches: list[tuple[str, str, dict[str, Any]]] = []
    for provider, pdata in (card.get("providers") or {}).items():
        models = (pdata or {}).get("models") or {}
        if model in models:
            return provider, model, models[model]
        for model_id, entry in models.items():
            if entry and entry.get("alias") == model:
                matches.append((provider, model_id, entry))

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        found = ", ".join(f"{p}/{m}" for p, m, _ in matches)
        raise UnknownModelError(f"alias {model!r} is ambiguous across: {found}")

    known = sorted(
        name
        for pdata in (card.get("providers") or {}).values()
        for name in ((pdata or {}).get("models") or {})
    )
    raise UnknownModelError(f"model {model!r} not in rate card. Known ids: {known}")


def effective_rates(
    model: str,
    *,
    batch: bool = False,
    cache_ttl: str = "5m",
    rate_card: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Per-token USD rates (`input`, `output`, `cache_read`, `cache_write`). The batch
    discount and cache multipliers multiply together."""
    card = rate_card if rate_card is not None else load_rate_card()
    provider, model_id, entry = resolve_model(model, card)

    mods = card.get("modifiers") or {}
    write_mults = mods.get("cache_write_multipliers") or {}
    if cache_ttl not in write_mults:
        raise ValueError(f"unknown cache_ttl {cache_ttl!r}; rate card defines {sorted(write_mults)}")

    if batch and not entry.get("supports_batch", False):
        raise ValueError(f"{provider}/{model_id} does not support the Batch API")

    base_input = float(entry["input"]) / TOKENS_PER_UNIT
    base_output = float(entry["output"]) / TOKENS_PER_UNIT

    batch_mult = float(mods["batch_discount"]) if batch else 1.0
    read_mult = float(mods["cache_read_multiplier"])
    write_mult = float(write_mults[cache_ttl])

    return {
        "input": base_input * batch_mult,
        "output": base_output * batch_mult,
        "cache_read": base_input * read_mult * batch_mult,
        "cache_write": base_input * write_mult * batch_mult,
    }


class CostBreakdown(dict):
    """Per-component costs in USD plus `total`."""

    @property
    def total(self) -> float:
        return self["total"]


def cost_breakdown(
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    *,
    cache_ttl: str = "5m",
    batch: bool = False,
    rate_card: dict[str, Any] | None = None,
) -> CostBreakdown:
    counts = {
        "input": input_tokens,
        "output": output_tokens,
        "cache_read": cache_read_tokens,
        "cache_write": cache_write_tokens,
    }
    for name, n in counts.items():
        if n < 0:
            raise ValueError(f"{name}_tokens must be >= 0, got {n}")

    rates = effective_rates(model, batch=batch, cache_ttl=cache_ttl, rate_card=rate_card)
    out = CostBreakdown({k: counts[k] * rates[k] for k in counts})
    out["total"] = sum(out.values())
    return out


def compute_cost(
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    *,
    cache_ttl: str = "5m",
    batch: bool = False,
    rate_card: dict[str, Any] | None = None,
) -> float:
    """Total USD for one request. `input_tokens` is uncached input only."""
    return cost_breakdown(
        model,
        input_tokens,
        output_tokens,
        cache_read_tokens,
        cache_write_tokens,
        cache_ttl=cache_ttl,
        batch=batch,
        rate_card=rate_card,
    )["total"]


# ---------------------------------------------------------------------------------
# Response cache: one JSON file per (provider, model, prompt hash, params hash)
# ---------------------------------------------------------------------------------

CACHE_FORMAT_VERSION = 1

# Request fields that change the output and so belong in the key.
DECODING_PARAM_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "stop_sequences",
    "seed",
    "response_format",
    "thinking",
)


class CacheCollisionError(RuntimeError):
    """A key already exists on disk with different content."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_sha256(system: str | None, messages: Iterable[Any]) -> str:
    """Hash of the system block plus every message."""
    return _sha256(_canonical_json({"system": system, "messages": list(messages)}))


def params_sha256(params: dict[str, Any] | None) -> str:
    """Hash of the decoding parameters that affect the output. Absent fields are
    left out rather than defaulted."""
    params = params or {}
    relevant = {k: params[k] for k in DECODING_PARAM_FIELDS if k in params}
    return _sha256(_canonical_json(relevant))


@dataclass(frozen=True)
class CacheKey:
    provider: str
    model_id: str
    prompt_sha256: str
    params_sha256: str

    @classmethod
    def build(
        cls,
        provider: str,
        model_id: str,
        *,
        system: str | None = None,
        messages: Iterable[Any] = (),
        params: dict[str, Any] | None = None,
    ) -> "CacheKey":
        if not provider or not model_id:
            raise ValueError("provider and model_id are required")
        return cls(
            provider=provider,
            model_id=model_id,
            prompt_sha256=content_sha256(system, messages),
            params_sha256=params_sha256(params),
        )

    @property
    def digest(self) -> str:
        return _sha256(
            _canonical_json([self.provider, self.model_id, self.prompt_sha256, self.params_sha256])
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "prompt_sha256": self.prompt_sha256,
            "params_sha256": self.params_sha256,
        }


@dataclass
class CacheEntry:
    key: CacheKey
    response: Any
    usage: dict[str, Any] | None
    request_params: dict[str, Any]
    timestamp_utc: str
    format_version: int = CACHE_FORMAT_VERSION

    def to_json(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "key": self.key.as_dict(),
            "provider": self.key.provider,
            "model": self.key.model_id,
            "timestamp_utc": self.timestamp_utc,
            "request_params": self.request_params,
            "usage": self.usage,
            "response": self.response,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "CacheEntry":
        return cls(
            key=CacheKey(**data["key"]),
            response=data["response"],
            usage=data["usage"],
            request_params=data["request_params"],
            timestamp_utc=data["timestamp_utc"],
            format_version=data["format_version"],
        )

    def content_payload(self) -> dict[str, Any]:
        """The parts that must match for two writes of one key to count as equal."""
        return {"response": self.response, "usage": self.usage, "request_params": self.request_params}


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    duplicate_writes: int = 0
    entries: int = 0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "entries": self.entries,
            "hits": self.hits,
            "misses": self.misses,
            "lookups": self.lookups,
            "hit_rate": self.hit_rate,
            "writes": self.writes,
            "duplicate_writes": self.duplicate_writes,
        }


class ResponseCache:
    """One JSON file per key under cache/responses/, sharded by digest prefix."""

    def __init__(self, root: str | Path = DEFAULT_CACHE_DIR) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._stats = CacheStats()

    def path_for(self, key: CacheKey) -> Path:
        digest = key.digest
        return self.root / "responses" / digest[:2] / f"{digest}.json"

    def get_or_none(self, key: CacheKey) -> CacheEntry | None:
        path = self.path_for(key)
        if not path.exists():
            self._stats.misses += 1
            return None
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("format_version") != CACHE_FORMAT_VERSION:
            raise CacheCollisionError(
                f"{path}: cache format_version {data.get('format_version')} != "
                f"{CACHE_FORMAT_VERSION}. Migrate or clear the cache explicitly."
            )
        self._stats.hits += 1
        return CacheEntry.from_json(data)

    def put(
        self,
        key: CacheKey,
        response: Any,
        *,
        usage: dict[str, Any] | None = None,
        request_params: dict[str, Any] | None = None,
    ) -> CacheEntry:
        """Write an entry atomically. Rewriting identical content is a no-op; writing
        different content to an existing key raises."""
        entry = CacheEntry(
            key=key,
            response=response,
            usage=usage,
            request_params=dict(request_params or {}),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )
        path = self.path_for(key)

        if path.exists():
            with open(path, encoding="utf-8") as fh:
                existing = CacheEntry.from_json(json.load(fh))
            if existing.content_payload() == entry.content_payload():
                self._stats.duplicate_writes += 1
                return existing
            raise CacheCollisionError(
                f"key {key.digest[:16]} already cached with different content at {path}. "
                "If the response legitimately varies, an input is missing from the key."
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(entry.to_json(), fh, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

        self._stats.writes += 1
        return entry

    def cache_stats(self) -> CacheStats:
        responses = self.root / "responses"
        self._stats.entries = sum(1 for _ in responses.rglob("*.json")) if responses.exists() else 0
        return self._stats


# ---------------------------------------------------------------------------------
# Token counting through the target model's own count_tokens endpoint
# ---------------------------------------------------------------------------------


class TokenCountUnavailable(RuntimeError):
    """The token-counting endpoint failed. There is no local fallback."""


class TokenCountingClient(Protocol):
    def count_tokens(self, *, model: str, system: str | None, messages: list[Any]) -> int: ...


@dataclass
class TokenCounter:
    """Counts tokens for one model and caches the result keyed by (model, content)."""

    client: TokenCountingClient
    provider: str = "anthropic"
    cache_root: Path = DEFAULT_CACHE_DIR

    def __post_init__(self) -> None:
        self.cache_root = Path(self.cache_root)
        self._dir = self.cache_root / "token_counts"
        self._dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _path(self, model: str, digest: str) -> Path:
        safe_model = model.replace("/", "_")
        return self._dir / self.provider / safe_model / f"{digest}.json"

    def count_tokens(self, model: str, messages: Iterable[Any], system: str | None = None) -> int:
        if not model:
            raise ValueError("model is required: token counts are per model")

        messages = list(messages)
        digest = content_sha256(system, messages)
        path = self._path(model, digest)

        if path.exists():
            with open(path, encoding="utf-8") as fh:
                cached = json.load(fh)
            if cached.get("model") != model:
                raise TokenCountUnavailable(
                    f"{path}: cached count is for model {cached.get('model')!r}, not {model!r}."
                )
            self.hits += 1
            return int(cached["input_tokens"])

        self.misses += 1
        try:
            count = self.client.count_tokens(model=model, system=system, messages=messages)
        except Exception as exc:
            raise TokenCountUnavailable(
                f"count_tokens failed for model {model!r}: {type(exc).__name__}: {exc}. "
                "Token counts must come from the target model's own endpoint."
            ) from exc

        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise TokenCountUnavailable(
                f"count_tokens returned {count!r} for model {model!r}; expected a positive integer"
            )

        self._write(path, {
            "provider": self.provider,
            "model": model,
            "content_sha256": digest,
            "input_tokens": count,
        })
        return count

    @staticmethod
    def _write(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def stats(self) -> dict[str, int | float]:
        lookups = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "lookups": lookups,
            "hit_rate": self.hits / lookups if lookups else 0.0,
        }


# ---------------------------------------------------------------------------------
# Batch API: build requests, submit, poll, join on custom_id
# ---------------------------------------------------------------------------------

MAX_BATCH_REQUESTS = 10_000
CACHE_TTL = "1h"  # batch cache hits are best-effort, so use the longer TTL
WARMUP_DEFAULT_N = 10
_CUSTOM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class BatchJoinError(RuntimeError):
    """Submitted and returned custom_ids do not match exactly."""


def custom_id_for(manifest_name: str, row_index: int, *, prefix: str = "") -> str:
    """Deterministic custom_id for a manifest row, e.g. `s1h_test_3000-000123`."""
    if row_index < 0:
        raise ValueError(f"row_index must be >= 0, got {row_index}")
    base = manifest_name.replace(":", "_").replace("/", "_")
    cid = f"{prefix}{base}-{row_index:06d}" if prefix else f"{base}-{row_index:06d}"
    if not _CUSTOM_ID_RE.match(cid):
        raise ValueError(f"custom_id {cid!r} is not in the permitted charset")
    return cid


def parse_custom_id(custom_id: str) -> tuple[str, int]:
    """Inverse of `custom_id_for`: (manifest_name, row_index)."""
    manifest, _, index = custom_id.rpartition("-")
    if not manifest or not index.isdigit():
        raise ValueError(f"malformed custom_id {custom_id!r}")
    return manifest, int(index)


@dataclass
class BatchRequest:
    custom_id: str
    params: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {"custom_id": self.custom_id, "params": self.params}


def build_batch_requests(
    manifest_name: str,
    row_indices: Sequence[int],
    clause_texts: Sequence[str],
    *,
    model: str,
    system_prompt: str,
    max_tokens: int,
    temperature: float | None = 0.0,
    cache_ttl: str = CACHE_TTL,
    prefix: str = "",
    extra_params: dict[str, Any] | None = None,
) -> list[BatchRequest]:
    """Build the batch payload. The system prompt is one block with `cache_control`;
    only the clause (in the user message) changes between requests."""
    if len(row_indices) != len(clause_texts):
        raise ValueError(f"{len(row_indices)} row indices but {len(clause_texts)} clause texts")
    if not row_indices:
        raise ValueError("no rows to submit")
    if len(row_indices) > MAX_BATCH_REQUESTS:
        raise ValueError(
            f"{len(row_indices)} requests exceeds the {MAX_BATCH_REQUESTS:,}-request "
            "batch limit; split the run"
        )
    if cache_ttl != CACHE_TTL:
        if cache_ttl not in ("5m", "1h"):
            raise ValueError(f"cache_ttl must be '5m' or '1h', got {cache_ttl!r}")

    system_block = [
        {
            "type": "text",
            "text": system_prompt,
            "cache_control": {"type": "ephemeral", "ttl": cache_ttl},
        }
    ]

    requests: list[BatchRequest] = []
    seen: set[str] = set()
    for row_index, clause in zip(row_indices, clause_texts):
        cid = custom_id_for(manifest_name, row_index, prefix=prefix)
        if cid in seen:
            raise ValueError(f"duplicate custom_id {cid!r}; row indices must be unique")
        seen.add(cid)
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "system": system_block,
            "messages": [{"role": "user", "content": clause}],
        }
        # None means leave the key out; some models reject `temperature`.
        if temperature is not None:
            params["temperature"] = temperature
        params.update(extra_params or {})
        requests.append(BatchRequest(custom_id=cid, params=params))
    return requests


@dataclass
class BatchState:
    """Saved as soon as a batch id is known, so a crash cannot cause a resubmit."""

    run_id: str
    batch_id: str
    provider: str
    model: str
    manifest_name: str
    n_requests: int
    custom_ids: list[str]
    cache_ttl: str
    submitted_at_utc: str
    is_warmup: bool = False
    status: str = "submitted"
    completed_at_utc: str | None = None

    def path(self, directory: str | Path = DEFAULT_BATCH_STATE_DIR) -> Path:
        return Path(directory) / f"{self.run_id}.json"

    def save(self, directory: str | Path = DEFAULT_BATCH_STATE_DIR) -> Path:
        path = self.path(directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(asdict(self), fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, run_id: str, directory: str | Path = DEFAULT_BATCH_STATE_DIR) -> "BatchState | None":
        path = Path(directory) / f"{run_id}.json"
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as fh:
            return cls(**json.load(fh))


@dataclass
class JoinedResults:
    """`succeeded`: custom_id -> message body. `failed`: custom_id -> result."""

    succeeded: dict[str, Any] = field(default_factory=dict)
    failed: dict[str, Any] = field(default_factory=dict)

    @property
    def n_succeeded(self) -> int:
        return len(self.succeeded)

    @property
    def n_failed(self) -> int:
        return len(self.failed)

    def row_indices(self) -> dict[int, Any]:
        return {parse_custom_id(cid)[1]: body for cid, body in self.succeeded.items()}


def join_on_custom_id(submitted_custom_ids: Iterable[str], results: Iterable[Any]) -> JoinedResults:
    """Join results to requests on custom_id only. Every submitted id must come back,
    and no unknown or duplicate id may appear."""
    expected = list(submitted_custom_ids)
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise BatchJoinError("submitted custom_ids contain duplicates")

    joined = JoinedResults()
    seen: set[str] = set()

    for item in results:
        cid = item.get("custom_id") if isinstance(item, dict) else getattr(item, "custom_id", None)
        if cid is None:
            raise BatchJoinError(f"result carries no custom_id: {item!r}")
        if cid in seen:
            raise BatchJoinError(f"duplicate custom_id in results: {cid!r}")
        seen.add(cid)
        if cid not in expected_set:
            raise BatchJoinError(
                f"unexpected custom_id {cid!r} in results; it was never submitted."
            )

        result = item.get("result") if isinstance(item, dict) else getattr(item, "result", None)
        rtype = result.get("type") if isinstance(result, dict) else getattr(result, "type", None)
        if rtype == "succeeded":
            body = (
                result.get("message") if isinstance(result, dict)
                else getattr(result, "message", None)
            )
            joined.succeeded[cid] = body
        else:
            joined.failed[cid] = result

    missing = expected_set - seen
    if missing:
        sample = sorted(missing)[:5]
        raise BatchJoinError(f"{len(missing)} submitted custom_id(s) did not come back, e.g. {sample}.")
    return joined


class BatchAPIClient(Protocol):
    def create_batch(self, requests: list[dict[str, Any]]) -> Any: ...
    def retrieve_batch(self, batch_id: str) -> Any: ...
    def batch_results(self, batch_id: str) -> Iterable[Any]: ...


@dataclass
class BatchClient:
    """Submit, poll and retrieve batches, with state saved on disk."""

    client: BatchAPIClient
    provider: str = "anthropic"
    state_dir: Path = DEFAULT_BATCH_STATE_DIR
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        self.state_dir = Path(self.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def submit(
        self,
        run_id: str,
        requests: Sequence[BatchRequest],
        *,
        model: str,
        manifest_name: str,
        cache_ttl: str = CACHE_TTL,
        is_warmup: bool = False,
        resume: bool = True,
    ) -> BatchState:
        """Submit a batch and save its id before anything else can fail. An existing
        run_id is resumed, not resubmitted."""
        existing = BatchState.load(run_id, self.state_dir)
        if existing is not None:
            if not resume:
                raise RuntimeError(
                    f"run_id {run_id!r} already has batch {existing.batch_id!r} on disk. "
                    "Resubmitting would spend twice. Use a new run_id, or resume."
                )
            return existing

        if not requests:
            raise ValueError("refusing to submit an empty batch")

        # Ids must be unique across the whole batch, including multi-model batches.
        ids = [r.custom_id for r in requests]
        if len(set(ids)) != len(ids):
            dupes = [c for c, k in Counter(ids).items() if k > 1]
            raise ValueError(
                f"{len(dupes)} duplicate custom_id(s) across the assembled batch, e.g. "
                f"{dupes[:3]}. Legs over the same rows must use distinct prefixes."
            )

        batch = self.client.create_batch([r.as_dict() for r in requests])
        batch_id = batch["id"] if isinstance(batch, dict) else batch.id

        state = BatchState(
            run_id=run_id,
            batch_id=batch_id,
            provider=self.provider,
            model=model,
            manifest_name=manifest_name,
            n_requests=len(requests),
            custom_ids=[r.custom_id for r in requests],
            cache_ttl=cache_ttl,
            submitted_at_utc=datetime.now(timezone.utc).isoformat(),
            is_warmup=is_warmup,
        )
        state.save(self.state_dir)
        return state

    def warmup_batch(
        self,
        run_id: str,
        requests: Sequence[BatchRequest],
        *,
        model: str,
        manifest_name: str,
        n: int = WARMUP_DEFAULT_N,
        cache_ttl: str = CACHE_TTL,
    ) -> BatchState:
        """Submit a few requests first so the cache prefix is written once."""
        if n <= 0:
            raise ValueError(f"warm-up size must be positive, got {n}")
        return self.submit(
            run_id,
            list(requests)[:n],
            model=model,
            manifest_name=manifest_name,
            cache_ttl=cache_ttl,
            is_warmup=True,
        )

    def poll(
        self,
        state: BatchState,
        *,
        initial_delay: float = 30.0,
        max_delay: float = 300.0,
        timeout: float = 24 * 3600,
        jitter: float = 0.1,
    ) -> BatchState:
        """Poll until the batch ends, with exponential backoff. Unknown statuses
        raise instead of being treated as still running."""
        deadline = time.monotonic() + timeout
        delay = initial_delay

        while True:
            batch = self.client.retrieve_batch(state.batch_id)
            status = (
                batch.get("processing_status")
                if isinstance(batch, dict)
                else getattr(batch, "processing_status", None)
            )
            if status == "ended":
                state.status = "ended"
                state.completed_at_utc = datetime.now(timezone.utc).isoformat()
                state.save(self.state_dir)
                return state
            if status in ("in_progress", "validating", "canceling"):
                pass
            elif status in ("canceled", "expired", "errored"):
                state.status = status
                state.save(self.state_dir)
                raise RuntimeError(
                    f"batch {state.batch_id} ended in status {status!r}; results for "
                    "any completed requests remain retrievable for 29 days"
                )
            else:
                state.status = "unknown"
                state.save(self.state_dir)
                raise RuntimeError(
                    f"batch {state.batch_id} reported an unrecognised processing_status "
                    f"{status!r}. State is on disk at {state.path(self.state_dir)}."
                )

            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"batch {state.batch_id} still {status!r} after {timeout / 3600:.1f}h. "
                    "State is on disk; re-run to resume rather than resubmitting."
                )

            self.sleep(delay * (1 + random.uniform(-jitter, jitter)))
            delay = min(delay * 2, max_delay)

    def retrieve(self, state: BatchState) -> JoinedResults:
        return join_on_custom_id(state.custom_ids, self.client.batch_results(state.batch_id))


# ---------------------------------------------------------------------------------
# Spend ledger (append-only) and the budget gate
# ---------------------------------------------------------------------------------


class BudgetExceeded(RuntimeError):
    """The run would push recorded spend past the hard stop."""


class LedgerEstimateError(ValueError):
    """An optimistic estimate was offered where the gating figure is required."""


@dataclass
class CostEstimate:
    """A pre-submission estimate, itemised."""

    run_id: str
    provider: str
    model: str
    n_requests: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    batch: bool
    cache_ttl: str
    estimated_usd: float
    token_source: str
    assume_cache_hits: bool = True
    assumptions: list[str] = field(default_factory=list)

    @property
    def is_gating(self) -> bool:
        """Only the no-cache-hits estimate may gate spend."""
        return not self.assume_cache_hits

    def render(self) -> str:
        lines = [
            f"Cost estimate: run {self.run_id}",
            f"  provider/model : {self.provider} / {self.model}",
            f"  requests       : {self.n_requests:,}",
            f"  batch          : {self.batch}   cache TTL: {self.cache_ttl}",
            f"  token source   : {self.token_source}",
            "",
            f"  input   (uncached) : {self.input_tokens:>12,}",
            f"  cache write        : {self.cache_write_tokens:>12,}",
            f"  cache read         : {self.cache_read_tokens:>12,}",
            f"  output             : {self.output_tokens:>12,}",
            "",
            f"  estimated cost     : ${self.estimated_usd:,.4f}",
        ]
        if self.assumptions:
            lines += ["", "  assumptions:"] + [f"    - {a}" for a in self.assumptions]
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LedgerEntry:
    """One ledger row. `cumulative_usd` includes this entry."""

    timestamp_utc: str
    run_id: str
    provider: str
    model: str
    batch_id: str | None
    input_tokens: int
    cache_creation_input_tokens: int | None
    cache_read_input_tokens: int | None
    output_tokens: int
    cost_usd: float
    cumulative_usd: float
    kind: str = "actual"  # "actual" | "estimate"
    estimated_usd: float | None = None
    n_requests: int | None = None
    notes: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_run_cost(
    run_id: str,
    *,
    provider: str,
    model: str,
    n_requests: int,
    system_tokens: int,
    per_request_input_tokens: Iterable[int],
    expected_output_tokens: int,
    batch: bool = True,
    cache_ttl: str = "1h",
    token_source: str = "count_tokens endpoint",
    assume_cache_hits: bool = True,
    rate_card: dict[str, Any] | None = None,
) -> CostEstimate:
    """Estimate a run's cost before submitting it.

    With cache hits, the prefix is written once and read by every later request. Without
    them (the pessimistic bound) every request writes the prefix, billed at the cache
    write multiplier rather than at plain input.
    """
    per_request = list(per_request_input_tokens)
    if len(per_request) != n_requests:
        raise ValueError(f"got {len(per_request)} per-request token counts for {n_requests} requests")
    if system_tokens < 0 or expected_output_tokens < 0:
        raise ValueError("token counts must be non-negative")

    variable_input = sum(per_request)
    if assume_cache_hits:
        cache_write = system_tokens
        cache_read = system_tokens * max(0, n_requests - 1)
        uncached_input = variable_input
        assumptions = [
            "cacheable prefix written once, then read on every later request",
            "batch cache hits are best-effort; this is the optimistic bound and may "
            "not be used to gate spend",
        ]
    else:
        cache_write = system_tokens * n_requests
        cache_read = 0
        uncached_input = variable_input
        assumptions = [
            "pessimistic bound: no cache hits, so every request writes the cacheable "
            f"prefix (billed at the {cache_ttl} write multiplier, not at plain input)",
            "this is the figure that gates spend",
        ]

    if system_tokens == 0:
        assumptions.append(
            "no cacheable prefix declared (system_tokens=0): both bounds collapse to "
            "plain input and neither models cache-write pricing."
        )

    estimated = compute_cost(
        model,
        input_tokens=uncached_input,
        output_tokens=expected_output_tokens * n_requests,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        cache_ttl=cache_ttl,
        batch=batch,
        rate_card=rate_card,
    )
    return CostEstimate(
        run_id=run_id,
        provider=provider,
        model=model,
        n_requests=n_requests,
        input_tokens=uncached_input,
        output_tokens=expected_output_tokens * n_requests,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        batch=batch,
        cache_ttl=cache_ttl,
        estimated_usd=estimated,
        token_source=token_source,
        assume_cache_hits=assume_cache_hits,
        assumptions=assumptions,
    )


@dataclass
class RunEstimate:
    """Both bounds for one run. `gating_usd` is the pessimistic one."""

    optimistic: CostEstimate
    pessimistic: CostEstimate

    @property
    def run_id(self) -> str:
        return self.pessimistic.run_id

    @property
    def gating_usd(self) -> float:
        return self.pessimistic.estimated_usd

    @property
    def optimistic_usd(self) -> float:
        return self.optimistic.estimated_usd

    def render(self) -> str:
        return (
            f"{self.pessimistic.render()}\n\n"
            f"  optimistic (all cache hits) : ${self.optimistic_usd:,.4f}\n"
            f"  pessimistic (no cache hits) : ${self.gating_usd:,.4f}  <-- gates spend\n"
            "  The actual cost lands between these."
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "optimistic_usd": self.optimistic_usd,
            "pessimistic_usd": self.gating_usd,
            "gating_usd": self.gating_usd,
            "optimistic": self.optimistic.as_dict(),
            "pessimistic": self.pessimistic.as_dict(),
        }


def estimate_run_cost_bracket(run_id: str, **kwargs: Any) -> RunEstimate:
    kwargs.pop("assume_cache_hits", None)
    return RunEstimate(
        optimistic=estimate_run_cost(run_id, assume_cache_hits=True, **kwargs),
        pessimistic=estimate_run_cost(run_id, assume_cache_hits=False, **kwargs),
    )


class SpendLedger:
    """Append-only JSONL record of real spend in results/spend_ledger.jsonl."""

    def __init__(self, path: str | Path = DEFAULT_LEDGER_PATH, rate_card: dict[str, Any] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rate_card = rate_card if rate_card is not None else load_rate_card()

    def entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(LedgerEntry(**json.loads(line)))
                except (json.JSONDecodeError, TypeError) as exc:
                    raise ValueError(f"{self.path}:{lineno}: unreadable entry: {exc}") from exc
        return rows

    def cumulative_usd(self, run_id: str | None = None) -> float:
        """Total actual spend (estimate rows excluded). `run_id` limits it to one run."""
        return sum(e.cost_usd for e in self.entries()
                   if e.kind == "actual" and (run_id is None or e.run_id == run_id))

    @property
    def hard_stop_usd(self) -> float:
        return float(self._rate_card["budget"]["hard_stop_usd"])

    def remaining_usd(self) -> float:
        return self.hard_stop_usd - self.cumulative_usd()

    def assert_within_budget(self, estimate: "RunEstimate | CostEstimate | float") -> float:
        """Raise BudgetExceeded if this run would pass the hard stop. Gates on the
        pessimistic figure. Returns the projected total."""
        if isinstance(estimate, RunEstimate):
            amount = estimate.gating_usd
        elif isinstance(estimate, CostEstimate):
            if not estimate.is_gating:
                raise LedgerEstimateError(
                    f"refusing to gate spend on the optimistic estimate for run "
                    f"{estimate.run_id!r}. Pass a RunEstimate or an estimate built with "
                    "assume_cache_hits=False."
                )
            amount = estimate.estimated_usd
        else:
            amount = float(estimate)
        if amount < 0:
            raise ValueError("estimate must be non-negative")

        spent = self.cumulative_usd()
        projected = spent + amount
        if projected > self.hard_stop_usd:
            raise BudgetExceeded(
                f"Refusing to run. Recorded spend ${spent:,.4f} + estimate "
                f"${amount:,.4f} = ${projected:,.4f}, which exceeds the hard stop of "
                f"${self.hard_stop_usd:,.2f} (budget.hard_stop_usd in configs/costs.yaml). "
                f"Remaining budget: ${self.remaining_usd():,.4f}."
            )
        return projected

    def _append(self, entry: LedgerEntry) -> LedgerEntry:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.as_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    def record_estimate(self, estimate: CostEstimate) -> LedgerEntry:
        """Record a pre-submission estimate. It does not count toward spend."""
        return self._append(
            LedgerEntry(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                run_id=estimate.run_id,
                provider=estimate.provider,
                model=estimate.model,
                batch_id=None,
                input_tokens=estimate.input_tokens,
                cache_creation_input_tokens=estimate.cache_write_tokens,
                cache_read_input_tokens=estimate.cache_read_tokens,
                output_tokens=estimate.output_tokens,
                cost_usd=0.0,
                cumulative_usd=self.cumulative_usd(),
                kind="estimate",
                estimated_usd=estimate.estimated_usd,
                n_requests=estimate.n_requests,
            )
        )

    def record_actual(
        self,
        run_id: str,
        usage: Usage,
        *,
        provider: str,
        model: str,
        batch_id: str | None = None,
        batch: bool = True,
        cache_ttl: str = "1h",
        estimated_usd: float | None = None,
        n_requests: int | None = None,
        notes: str | None = None,
    ) -> LedgerEntry:
        """Record the actual cost, computed from the separate usage fields."""
        cost = compute_cost(
            model,
            **usage.as_cost_kwargs(),
            cache_ttl=cache_ttl,
            batch=batch,
            rate_card=self._rate_card,
        )
        return self._append(
            LedgerEntry(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                run_id=run_id,
                provider=provider,
                model=model,
                batch_id=batch_id,
                input_tokens=usage.input_tokens,
                cache_creation_input_tokens=usage.cache_creation_input_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=cost,
                cumulative_usd=self.cumulative_usd() + cost,
                kind="actual",
                estimated_usd=estimated_usd,
                n_requests=n_requests,
                notes=notes,
            )
        )

    def estimate_vs_actual(self) -> list[dict[str, Any]]:
        out = []
        for e in self.entries():
            if e.kind != "actual" or e.estimated_usd is None:
                continue
            err = e.cost_usd - e.estimated_usd
            out.append(
                {
                    "run_id": e.run_id,
                    "model": e.model,
                    "estimated_usd": e.estimated_usd,
                    "actual_usd": e.cost_usd,
                    "error_usd": err,
                    "relative_error": err / e.estimated_usd if e.estimated_usd else None,
                }
            )
        return out


def require_confirmation(
    estimate: "RunEstimate | CostEstimate",
    ledger: SpendLedger,
    *,
    confirm: bool,
    stream: Any = None,
) -> float:
    """Print the estimate, check the hard stop, and stop unless `confirm` is set. The
    budget check runs first, so `--confirm` cannot override it."""
    import sys

    out = stream or sys.stdout
    print(estimate.render(), file=out)
    print(
        f"\n  recorded spend : ${ledger.cumulative_usd():,.4f}"
        f"\n  hard stop      : ${ledger.hard_stop_usd:,.2f}"
        f"\n  remaining      : ${ledger.remaining_usd():,.4f}",
        file=out,
    )

    projected = ledger.assert_within_budget(estimate)
    gating = estimate.gating_usd if isinstance(estimate, RunEstimate) else estimate.estimated_usd

    if not confirm:
        raise SystemExit(
            "\nNot sending. This is an estimate only. Re-run with --confirm to spend "
            f"up to ${gating:,.4f} (pessimistic bound)."
        )
    print(f"\n  Confirmed. Projected cumulative: ${projected:,.4f}\n", file=out)
    return projected
