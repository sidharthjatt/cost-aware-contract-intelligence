"""Data layer: LEDGAR loading, split guards, labels, frozen manifests, prompts and the
LLM output schema.

LEDGAR (`coastalcph/lex_glue`, config `ledgar`) has a chronological split: train
2016-2017 (60k), validation/dev 2018 (10k), test 2019 (10k). Rows are never reshuffled
across splits; row order inside a split is the address that the frozen manifests use.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

if TYPE_CHECKING:
    from datasets import Dataset, DatasetDict

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS_PATH = ROOT / "configs" / "labels.json"
DEFAULT_MANIFEST_DIR = ROOT / "configs" / "manifests"
DEFAULT_PROMPT_DIR = ROOT / "configs" / "prompts"

# ---------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------

DATASET_NAME = "coastalcph/lex_glue"
DATASET_CONFIG = "ledgar"
# Hub commit of coastalcph/lex_glue, pinned so the data cannot change underneath the
# frozen manifests. The manifests' sha256 values were re-checked against it.
DATASET_REVISION = "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c"

EXPECTED_SPLIT_SIZES: dict[str, int] = {"train": 60_000, "validation": 10_000, "test": 10_000}
EXPECTED_NUM_LABELS = 100
SPLIT_ALIASES = {"dev": "validation", "val": "validation"}
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"


class DatasetShapeError(AssertionError):
    """The loaded dataset does not match the expected LEDGAR shape."""


def resolve_split(split: str) -> str:
    """Map `dev`/`val` to the dataset's `validation`; pass other names through."""
    return SPLIT_ALIASES.get(split, split)


def load_ledgar(**load_kwargs: Any) -> "DatasetDict":
    """Load LEDGAR at the pinned revision and check split names, sizes, columns and
    the 100-class label space."""
    from datasets import load_dataset

    load_kwargs.setdefault("revision", DATASET_REVISION)
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG, **load_kwargs)

    missing = set(EXPECTED_SPLIT_SIZES) - set(ds)
    if missing:
        raise DatasetShapeError(
            f"missing splits {sorted(missing)}; got {sorted(ds)}. "
            f"Expected {sorted(EXPECTED_SPLIT_SIZES)}."
        )

    bad_sizes = {
        name: (len(ds[name]), expected)
        for name, expected in EXPECTED_SPLIT_SIZES.items()
        if len(ds[name]) != expected
    }
    if bad_sizes:
        detail = ", ".join(f"{k}: got {g}, expected {e}" for k, (g, e) in bad_sizes.items())
        raise DatasetShapeError(
            f"split sizes changed ({detail}). The chronological 60k/10k/10k split must "
            "not be re-split or reshuffled."
        )

    for name in EXPECTED_SPLIT_SIZES:
        cols = ds[name].column_names
        if TEXT_COLUMN not in cols or LABEL_COLUMN not in cols:
            raise DatasetShapeError(
                f"split {name!r} columns are {cols}; expected "
                f"{TEXT_COLUMN!r} and {LABEL_COLUMN!r}"
            )

    names = label_names(ds)
    if len(names) != EXPECTED_NUM_LABELS:
        raise DatasetShapeError(f"expected {EXPECTED_NUM_LABELS} label names, got {len(names)}")
    if len(set(names)) != len(names):
        raise DatasetShapeError("label names contain duplicates")

    return ds


def label_names(ds: "DatasetDict | Dataset") -> list[str]:
    """The 100 class names in the dataset's index order (`names[i]` is class `i`)."""
    split = ds if hasattr(ds, "features") else ds[next(iter(ds))]
    feature = split.features[LABEL_COLUMN]
    if not hasattr(feature, "names"):
        raise DatasetShapeError(f"label column is {feature!r}, not a ClassLabel with .names")
    return list(feature.names)


def get_split(ds: "DatasetDict", split: str) -> "Dataset":
    """Fetch a split by name, accepting the `dev` alias."""
    resolved = resolve_split(split)
    if resolved not in ds:
        raise KeyError(f"no split {split!r} (resolved to {resolved!r}); have {sorted(ds)}")
    return ds[resolved]


def text_sha256(text: str) -> str:
    """Per-example hash, used for leakage and duplicate checks."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_texts(texts: list[str]) -> str:
    """Order-sensitive sha256 over a list of texts. Each text is length-prefixed so
    different lists cannot produce the same byte stream."""
    h = hashlib.sha256()
    for text in texts:
        payload = text.encode("utf-8")
        h.update(f"{len(payload)}\n".encode("ascii"))
        h.update(payload)
    return h.hexdigest()


# ---------------------------------------------------------------------------------
# Split guards: selection code may not touch dev or test
# ---------------------------------------------------------------------------------

SELECTION_SPLITS = frozenset({"train_holdout_3000", "train"})
THRESHOLD_SPLITS = frozenset({"dev_2000", "validation", "dev"})
REPORTING_SPLITS = frozenset({"test_3000", "test_stratified_764", "test"})


class ForbiddenSplitError(RuntimeError):
    """A split was used for a purpose it is not allowed to serve."""


def assert_selection_split(name: str) -> str:
    """Allow only selection splits (choosing epochs, hyperparameters, signals)."""
    if name in REPORTING_SPLITS:
        raise ForbiddenSplitError(
            f"{name!r} is a reporting split and cannot be used to select anything. "
            f"Selection runs on {sorted(SELECTION_SPLITS)}."
        )
    if name in THRESHOLD_SPLITS:
        raise ForbiddenSplitError(
            f"{name!r} is reserved for router threshold calibration. Selecting a "
            f"checkpoint on it as well would tune twice on the same data. Use "
            f"{sorted(SELECTION_SPLITS)}."
        )
    if name not in SELECTION_SPLITS:
        raise ForbiddenSplitError(
            f"unknown split {name!r}; selection splits are {sorted(SELECTION_SPLITS)}"
        )
    return name


def assert_threshold_split(name: str) -> str:
    """Allow only the dev split (router threshold calibration)."""
    if name not in THRESHOLD_SPLITS:
        raise ForbiddenSplitError(
            f"router thresholds are calibrated on the dev split only, not on {name!r}. "
            f"Allowed: {sorted(THRESHOLD_SPLITS)}."
        )
    return name


# ---------------------------------------------------------------------------------
# Labels and strict output normalisation (no fuzzy matching)
# ---------------------------------------------------------------------------------

# Stripped from the ends of a candidate only, never from the interior.
_EDGE_CHARS = " \t\r\n\"'`“”‘’*_.,;:!?()[]{}<>"
_WHITESPACE = re.compile(r"\s+")


def normalize_key(text: str) -> str:
    """NFKC, edge punctuation removed, whitespace collapsed, casefolded. Interior
    punctuation is kept, so `Anti-Corruption Laws` and `Anti Corruption Laws` differ."""
    key = unicodedata.normalize("NFKC", text)
    key = key.strip(_EDGE_CHARS)
    key = _WHITESPACE.sub(" ", key)
    return key.casefold()


def load_labels(path: str | Path = DEFAULT_LABELS_PATH) -> list[str]:
    """Load the ordered label list from configs/labels.json."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return list(data["labels"])


def save_labels(labels: list[str], path: str | Path = DEFAULT_LABELS_PATH) -> Path:
    """Write the ordered label list. Index order is the dataset's order."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "coastalcph/lex_glue:ledgar",
        "num_labels": len(labels),
        "note": "Order is the dataset ClassLabel order; index i is class i. Do not sort.",
        "labels": list(labels),
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    return path


class LabelNormalizer:
    """Maps a model output string to a canonical label, or `None` if it does not
    match one. `None` is counted as a format failure, not guessed."""

    def __init__(self, labels: list[str]) -> None:
        self.labels = list(labels)
        self._lookup: dict[str, str] = {}
        collisions: dict[str, list[str]] = {}
        for label in self.labels:
            key = normalize_key(label)
            if key in self._lookup and self._lookup[key] != label:
                collisions.setdefault(key, [self._lookup[key]]).append(label)
            self._lookup[key] = label
        if collisions:
            raise ValueError(f"labels collide under normalization: {collisions}")

    @classmethod
    def from_file(cls, path: str | Path = DEFAULT_LABELS_PATH) -> "LabelNormalizer":
        return cls(load_labels(path))

    def normalize(self, output: str | None) -> str | None:
        if output is None:
            return None
        return self._lookup.get(normalize_key(output))

    def index_of(self, label: str) -> int:
        return self.labels.index(label)

    def __len__(self) -> int:
        return len(self.labels)

    def __contains__(self, output: object) -> bool:
        return isinstance(output, str) and self.normalize(output) is not None


@dataclass
class FormatFailureCounter:
    """Counts model outputs that did not map to a label, with a few examples."""

    total: int = 0
    unmatched: int = 0
    max_samples: int = 25
    samples: list[str] = field(default_factory=list)

    def record(self, raw_output: str | None, matched: str | None) -> str | None:
        self.total += 1
        if matched is None:
            self.unmatched += 1
            if len(self.samples) < self.max_samples:
                self.samples.append("<None>" if raw_output is None else raw_output)
        return matched

    @property
    def matched(self) -> int:
        return self.total - self.unmatched

    @property
    def failure_rate(self) -> float:
        return self.unmatched / self.total if self.total else 0.0

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "matched": self.matched,
            "unmatched": self.unmatched,
            "format_failure_rate": self.failure_rate,
            "samples": list(self.samples),
        }


# ---------------------------------------------------------------------------------
# Frozen manifests: fixed, hashed row sets every run evaluates on
# ---------------------------------------------------------------------------------

MANIFEST_FORMAT_VERSION = 1

MANIFEST_SPECS: dict[str, dict[str, Any]] = {
    "test_3000": {
        "split": "test",
        "n": 3000,
        "seed": 20260907,
        "sampling": "stratified-proportional-largest-remainder",
        "purpose": "reporting",
    },
    "dev_2000": {
        "split": "validation",
        "n": 2000,
        "seed": 20260907,
        "sampling": "stratified-proportional-largest-remainder",
        "purpose": "router threshold calibration ONLY (hard rule 1)",
    },
    # Checkpoint selection set, a stratified 5% of train, so selection and threshold
    # calibration never use the same rows.
    "train_holdout_3000": {
        "split": "train",
        "n": 3000,
        "seed": 20260907,
        "sampling": "stratified-proportional-largest-remainder",
        "purpose": "checkpoint/epoch and hyperparameter SELECTION only; never thresholds, never reporting",
    },
    # Few-shot exemplars, train split only.
    "exemplars_8": {
        "split": "train",
        "n": 8,
        "seed": 20260907,
        "sampling": "proportional-random",
        "purpose": "few-shot exemplars (train only); N may be cut 8 -> 4 by the stage-2 budget gate",
    },
}


class ManifestVerificationError(AssertionError):
    """A manifest no longer matches the dataset it was built from."""


@dataclass
class Manifest:
    """A frozen, verifiable evaluation sample."""

    name: str
    dataset: str
    config: str
    split: str
    purpose: str
    seed: int
    n: int
    sampling: str
    indices: list[int]
    text_sha256: str
    labels_sha256: str
    num_labels: int
    classes_represented: int
    min_class_count: int
    max_class_count: int
    class_counts: dict[str, int]
    format_version: int = MANIFEST_FORMAT_VERSION
    notes: list[str] = field(default_factory=list)

    def path(self, directory: str | Path = DEFAULT_MANIFEST_DIR) -> Path:
        return Path(directory) / f"{self.name}.json"

    def save(self, directory: str | Path = DEFAULT_MANIFEST_DIR) -> Path:
        path = self.path(directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        return path


def load_manifest(name: str, directory: str | Path = DEFAULT_MANIFEST_DIR) -> Manifest:
    """Load a manifest by name. Call `verify_manifest` to check it against the data."""
    path = Path(directory) / f"{name}.json"
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("format_version") != MANIFEST_FORMAT_VERSION:
        raise ManifestVerificationError(
            f"{path}: format_version {data.get('format_version')} != {MANIFEST_FORMAT_VERSION}"
        )
    return Manifest(**data)


def stratified_indices(labels: list[int], n: int, seed: int) -> list[int]:
    """Proportionally stratified sample of `n` row indices, ascending.

    Largest-remainder allocation over classes, then a seeded draw inside each class.
    Rare classes may get zero rows; they are neither dropped nor oversampled.
    """
    import numpy as np

    total = len(labels)
    if not 0 < n <= total:
        raise ValueError(f"n must be in (0, {total}], got {n}")

    by_class: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        by_class.setdefault(int(label), []).append(idx)

    # Floor each proportional share, then give leftover seats to the largest
    # fractional parts. Ties break on class index.
    quotas = {cls: len(rows) * n / total for cls, rows in by_class.items()}
    alloc = {cls: int(q) for cls, q in quotas.items()}
    remaining = n - sum(alloc.values())
    order = sorted(quotas, key=lambda cls: (-(quotas[cls] - alloc[cls]), cls))
    for cls in order[:remaining]:
        alloc[cls] += 1

    for cls, take in alloc.items():
        if take > len(by_class[cls]):
            raise ValueError(f"class {cls}: allocated {take} > available {len(by_class[cls])}")

    rng = np.random.default_rng(seed)
    picked: list[int] = []
    for cls in sorted(by_class):
        take = alloc[cls]
        if take == 0:
            continue
        rows = by_class[cls]
        chosen = rng.choice(len(rows), size=take, replace=False)
        picked.extend(rows[i] for i in chosen)

    picked.sort()  # ascending keeps the split's chronological order
    if len(picked) != n:
        raise ValueError(f"sampled {len(picked)} rows, expected {n}")
    return picked


def proportional_random_indices(labels: list[int], n: int, seed: int) -> list[int]:
    """Uniform random draw of `n` row indices, ascending. Used for few-shot exemplars,
    where largest-remainder would always return the 8 largest classes."""
    import numpy as np

    total = len(labels)
    if not 0 < n <= total:
        raise ValueError(f"n must be in (0, {total}], got {n}")
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(total, size=n, replace=False))


SAMPLERS = {
    "stratified-proportional-largest-remainder": stratified_indices,
    "proportional-random": proportional_random_indices,
}


def _class_stats(names: list[str], labels: list[int]) -> dict[str, Any]:
    counts = Counter(int(lbl) for lbl in labels)
    per_class = {name: counts.get(i, 0) for i, name in enumerate(names)}
    present = [c for c in per_class.values() if c > 0]
    return {
        "class_counts": per_class,
        "classes_represented": len(present),
        "min_class_count": min(per_class.values()),
        "max_class_count": max(per_class.values()),
    }


def build_manifest(name: str, ds: "DatasetDict", spec: dict[str, Any] | None = None) -> Manifest:
    """Build a manifest from a loaded dataset. Deterministic given (ds, spec)."""
    spec = dict(spec or MANIFEST_SPECS[name])
    split_name = resolve_split(spec["split"])
    split = get_split(ds, split_name)
    names = label_names(ds)

    sampling = spec["sampling"]
    if sampling not in SAMPLERS:
        raise ValueError(f"unknown sampling policy {sampling!r}; have {sorted(SAMPLERS)}")
    indices = SAMPLERS[sampling](list(split["label"]), spec["n"], spec["seed"])
    rows = split.select(indices)
    texts = list(rows["text"])
    stats = _class_stats(names, list(rows["label"]))

    num_absent = len(names) - stats["classes_represented"]
    notes = ["Indices are ascending, preserving the split's chronological row order."]
    if sampling == "stratified-proportional-largest-remainder":
        notes.append(
            "Proportional stratification with largest-remainder allocation; rare "
            "classes are neither dropped nor oversampled."
        )
    else:
        notes.append(
            "Uniform random draw over rows, i.e. a draw from the class prior. No "
            "stratification, and no label-coverage claim is made."
        )
    notes.append(f"{num_absent} of {len(names)} classes received zero examples.")

    return Manifest(
        name=name,
        dataset=DATASET_NAME,
        config=DATASET_CONFIG,
        split=split_name,
        purpose=spec.get("purpose", ""),
        seed=spec["seed"],
        n=spec["n"],
        sampling=sampling,
        indices=indices,
        text_sha256=hash_texts(texts),
        labels_sha256=hash_texts(names),
        num_labels=len(names),
        notes=notes,
        **stats,
    )


def verify_manifest(
    manifest: "Manifest | str",
    ds: "DatasetDict",
    directory: str | Path = DEFAULT_MANIFEST_DIR,
) -> Manifest:
    """Re-read the manifest's rows from the dataset and check that the text hash,
    label hash and class counts still match. Raises on any mismatch."""
    m = load_manifest(manifest, directory) if isinstance(manifest, str) else manifest

    if m.dataset != DATASET_NAME or m.config != DATASET_CONFIG:
        raise ManifestVerificationError(
            f"{m.name}: built from {m.dataset}:{m.config}, "
            f"current code targets {DATASET_NAME}:{DATASET_CONFIG}"
        )

    split = get_split(ds, m.split)
    if len(m.indices) != m.n:
        raise ManifestVerificationError(f"{m.name}: {len(m.indices)} indices recorded but n={m.n}")
    if len(set(m.indices)) != len(m.indices):
        raise ManifestVerificationError(f"{m.name}: duplicate indices")
    if m.indices != sorted(m.indices):
        raise ManifestVerificationError(f"{m.name}: indices are not ascending")
    out_of_range = [i for i in m.indices if not 0 <= i < len(split)]
    if out_of_range:
        raise ManifestVerificationError(
            f"{m.name}: {len(out_of_range)} indices out of range for split "
            f"{m.split!r} (size {len(split)}); first few: {out_of_range[:5]}"
        )

    names = label_names(ds)
    actual_labels_hash = hash_texts(names)
    if actual_labels_hash != m.labels_sha256:
        raise ManifestVerificationError(
            f"{m.name}: label space changed (expected {m.labels_sha256[:16]}, "
            f"got {actual_labels_hash[:16]})"
        )

    rows = split.select(m.indices)
    actual_text_hash = hash_texts(list(rows["text"]))
    if actual_text_hash != m.text_sha256:
        raise ManifestVerificationError(
            f"{m.name}: text drift. Expected sha256 {m.text_sha256}, got "
            f"{actual_text_hash}. Results computed against this manifest are invalid."
        )

    stats = _class_stats(names, list(rows["label"]))
    for key, expected in (
        ("class_counts", m.class_counts),
        ("classes_represented", m.classes_represented),
        ("min_class_count", m.min_class_count),
        ("max_class_count", m.max_class_count),
    ):
        if stats[key] != expected:
            raise ManifestVerificationError(f"{m.name}: recorded {key} does not match dataset")

    return m


def check_all_manifests(ds: "DatasetDict", directory: str | Path = DEFAULT_MANIFEST_DIR) -> dict:
    """Rebuild every manifest from the data and compare it with the committed file.
    Returns {name: text_sha256}. Writes nothing."""
    out = {}
    for name in MANIFEST_SPECS:
        built = build_manifest(name, ds)
        verify_manifest(built, ds)
        committed = verify_manifest(name, ds, directory)
        if json.loads(json.dumps(asdict(built))) != json.loads(json.dumps(asdict(committed))):
            raise ManifestVerificationError(f"{name}: rebuilding gives different contents")
        out[name] = committed.text_sha256
    return out


# ---------------------------------------------------------------------------------
# LLM output schema
# ---------------------------------------------------------------------------------


class ClauseClassification(BaseModel):
    """`{"label": "<one of the 100 labels>", "confidence": <float 0-1>}`"""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(description="Exactly one of the 100 canonical LEDGAR labels.")
    confidence: float = Field(ge=0.0, le=1.0, description="Verbalized confidence, 0-1.")


SCHEMA_JSON = '{"label": "<label>", "confidence": <number between 0 and 1>}'

# Some models put a <think>...</think> block before the answer. The answer is what
# follows that block, not the first JSON object in the text.
_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think\b[^>]*>.*\Z", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _strip_reasoning(text: str) -> str:
    """Remove a thinking block. An unclosed block means the output was cut off, so
    nothing is left to parse."""
    text = _THINK_BLOCK.sub("", text)
    return _UNCLOSED_THINK.sub("", text)


def _json_objects(text: str) -> list[str]:
    """Every balanced top-level `{...}` span, in order. Brace counting ignores braces
    inside JSON strings."""
    spans: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0:
                    spans.append(text[start : i + 1])
    return spans


class ParseFailure(ValueError):
    """The model output was not a usable ClauseClassification object."""


def parse_response(raw: str | None, *, strict: bool = False) -> ClauseClassification:
    """Parse a model output into a `ClauseClassification`.

    With `strict=True` the output must be exactly one bare JSON object. Otherwise the
    JSON is also looked for inside code fences and after a thinking block. The label is
    never guessed: an unknown label string fails normalisation later and is counted as
    a format failure.
    """
    if raw is None:
        raise ParseFailure("output was None")

    candidates = [raw.strip()]
    if not strict:
        body = _strip_reasoning(raw)
        fenced = _FENCE.search(body)
        if fenced:
            candidates.append(fenced.group(1).strip())
        # Last object first: the answer follows any reasoning.
        candidates.extend(reversed(_json_objects(body)))

    last: Exception | None = None
    for candidate in candidates:
        try:
            return ClauseClassification.model_validate(json.loads(candidate))
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            last = exc
    raise ParseFailure(f"could not parse output as {SCHEMA_JSON}: {last}") from last


# ---------------------------------------------------------------------------------
# Prompts. The rendered system prompt is the whole cacheable prefix; the clause goes
# in the user message. Templates are identified by their sha256.
# ---------------------------------------------------------------------------------

EXEMPLAR_MANIFEST = "exemplars_8"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    text: str
    sha256: str

    @property
    def short_sha(self) -> str:
        return self.sha256[:12]


@dataclass(frozen=True)
class RenderedPrompt:
    """A rendered system prompt that is the same for every request in a run."""

    text: str
    sha256: str
    template_name: str
    template_sha256: str
    n_exemplars: int
    exemplar_indices: tuple[int, ...] = ()
    exemplar_seed: int | None = None

    def as_metadata(self) -> dict:
        return {
            "template_name": self.template_name,
            "template_sha256": self.template_sha256,
            "prompt_sha256": self.sha256,
            "n_exemplars": self.n_exemplars,
            "exemplar_indices": list(self.exemplar_indices),
            "exemplar_seed": self.exemplar_seed,
        }


def load_template(name: str, directory: str | Path = DEFAULT_PROMPT_DIR) -> PromptTemplate:
    path = Path(directory) / f"{name}.txt"
    text = path.read_text(encoding="utf-8")
    return PromptTemplate(name=name, text=text, sha256=_sha256(text))


def format_labels_block(labels: Sequence[str]) -> str:
    """The labels one per line, in index order (never sorted: it is part of the
    cached prefix)."""
    return "\n".join(f"- {label}" for label in labels)


def render_zeroshot(
    labels: Sequence[str],
    *,
    template: PromptTemplate | None = None,
    directory: str | Path = DEFAULT_PROMPT_DIR,
) -> RenderedPrompt:
    tpl = template or load_template("zeroshot", directory)
    text = tpl.text.format(labels=format_labels_block(labels), schema=SCHEMA_JSON)
    return RenderedPrompt(
        text=text,
        sha256=_sha256(text),
        template_name=tpl.name,
        template_sha256=tpl.sha256,
        n_exemplars=0,
    )


def select_exemplars(
    n_exemplars: int,
    *,
    manifest_name: str = EXEMPLAR_MANIFEST,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
) -> tuple[list[int], int]:
    """Return (train_row_indices, seed) for the first `n_exemplars` of the frozen
    exemplar manifest."""
    if n_exemplars < 0:
        raise ValueError(f"n_exemplars must be >= 0, got {n_exemplars}")

    manifest = load_manifest(manifest_name, manifest_dir)
    if n_exemplars > manifest.n:
        raise ValueError(
            f"n_exemplars={n_exemplars} exceeds the {manifest.n} exemplars frozen in "
            f"{manifest_name!r}."
        )
    return list(manifest.indices[:n_exemplars]), manifest.seed


def render_fewshot(
    labels: Sequence[str],
    train: "Dataset",
    *,
    n_exemplars: int,
    template: PromptTemplate | None = None,
    directory: str | Path = DEFAULT_PROMPT_DIR,
    manifest_name: str = EXEMPLAR_MANIFEST,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    max_exemplar_chars: int | None = 1200,
) -> RenderedPrompt:
    """Render the few-shot system prompt. Each exemplar is shown in the exact
    request/answer shape the model must produce."""
    tpl = template or load_template("fewshot", directory)
    indices, seed = select_exemplars(
        n_exemplars, manifest_name=manifest_name, manifest_dir=manifest_dir
    )

    blocks = []
    for i, idx in enumerate(indices, start=1):
        row = train[idx]
        text = row["text"]
        if max_exemplar_chars is not None and len(text) > max_exemplar_chars:
            text = text[:max_exemplar_chars].rstrip() + " […]"
        # The fixed 0.9 demonstration confidence was tested as an anchor (probe C2).
        answer = f'{{"label": "{labels[int(row["label"])]}", "confidence": 0.9}}'
        blocks.append(f"Example {i}\nProvision:\n{text}\n\nAnswer:\n{answer}")

    rendered = tpl.text.format(
        labels=format_labels_block(labels),
        schema=SCHEMA_JSON,
        exemplars="\n\n---\n\n".join(blocks),
    )
    return RenderedPrompt(
        text=rendered,
        sha256=_sha256(rendered),
        template_name=tpl.name,
        template_sha256=tpl.sha256,
        n_exemplars=n_exemplars,
        exemplar_indices=tuple(indices),
        exemplar_seed=seed,
    )
