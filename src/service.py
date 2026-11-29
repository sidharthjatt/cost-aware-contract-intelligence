"""The deployed service: the fine-tuned DeBERTa encoder (ONNX FP32) behind FastAPI.

One tier. Escalation to Claude was measured and did not improve accuracy, so it was
removed. The router still runs: clauses whose top-two margin is below the
dev-calibrated threshold are returned with `needs_review: true`.

Startup: uvicorn opens the port at once and a 200-row canary runs in a background
thread. Until the canary passes, `/classify` returns 503. If it fails, the service
refuses predictions for the rest of the process's life. The canary exists because the
INT8 build of these weights scored at chance on one x86 CPU without raising an error.

Run:  uvicorn src.service:create_app --factory --port 8000
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, Field

from src.data import (
    DEFAULT_MANIFEST_DIR,
    get_split,
    hash_texts,
    label_names,
    load_labels,
    load_manifest,
    resolve_split,
)
from src.evaluation import LocalCost, local_usd_per_request, margin as margin_signal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SERVE_CONFIG = PROJECT_ROOT / "configs" / "serve.yaml"
CANARY_PATH = PROJECT_ROOT / "configs" / "canary_200.json"
INDEX_HTML_PATH = PROJECT_ROOT / "src" / "static" / "index.html"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
DEMO_FACTS_PATH = PROJECT_ROOT / "configs" / "demo_facts.json"

# Inputs longer than this are rejected with 422 before tokenisation.
MAX_INPUT_CHARS = 20_000
# Rough cold-start figure shown by the demo page while it waits.
CANARY_ESTIMATED_SECONDS = 90

TIER0_MODEL_DIR_ENV = "TIER0_MODEL_DIR"
TIER0_PRECISION_ENV = "TIER0_PRECISION"
SERVE_CONFIG_ENV = "SERVE_CONFIG"
PRECISIONS = ("fp32", "int8")

# ---------------------------------------------------------------------------------
# onnxruntime import. Telemetry must be disabled before the first session is created,
# otherwise its shutdown hook crashes the process at exit on macOS.
# ---------------------------------------------------------------------------------

_telemetry_off = False


def import_onnxruntime():
    global _telemetry_off
    import onnxruntime as ort

    if not _telemetry_off:
        ort.disable_telemetry_events()
        _telemetry_off = True
    return ort


def telemetry_disabled() -> bool:
    return _telemetry_off


# ---------------------------------------------------------------------------------
# Tier 0 encoder
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class TierResult:
    label: str | None
    confidence: float | None  # the margin
    tier: str
    top_k: tuple[tuple[str, float], ...] | None = None
    distribution: tuple[float, ...] | None = None


@dataclass
class Tier0Encoder:
    """The ONNX encoder. Loads the tokenizer and session once."""

    model_dir: Path
    labels: list[str]
    max_length: int = 512
    name: str = "tier0"

    def __post_init__(self) -> None:
        from transformers import AutoTokenizer

        ort = import_onnxruntime()
        self.model_dir = Path(self.model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Tier 0 model directory {self.model_dir} does not exist. Set it in "
                "configs/serve.yaml or with TIER0_MODEL_DIR."
            )
        onnx_files = sorted(self.model_dir.glob("*.onnx"))
        if len(onnx_files) != 1:
            raise FileNotFoundError(
                f"expected exactly one .onnx in {self.model_dir}, found {[f.name for f in onnx_files]}"
            )
        self._tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self._sess = ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"])
        self._wanted = {i.name for i in self._sess.get_inputs()}
        self._onnx_path = onnx_files[0]

    def logits(self, text: str) -> np.ndarray:
        enc = self._tok([text], truncation=True, max_length=self.max_length,
                        padding=True, return_tensors="np")
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in self._wanted}
        return self._sess.run(None, feeds)[0]

    def classify(self, text: str) -> TierResult:
        lg = self.logits(text)
        idx = int(lg.argmax(-1)[0])
        if idx >= len(self.labels):
            raise IndexError(f"predicted class {idx} but only {len(self.labels)} labels are configured")
        return TierResult(
            label=self.labels[idx],
            confidence=float(margin_signal(lg)[0]),
            tier=self.name,
            top_k=self.top_k(lg),
            distribution=self.distribution(lg),
        )

    def distribution(self, logits: np.ndarray) -> tuple[float, ...]:
        """Softmax over all classes in label order, rounded, for the demo chart. Not a
        calibrated probability; routing uses the unrounded margin."""
        row = np.asarray(logits)[0].astype(np.float64)
        e = np.exp(row - row.max())
        p = e / e.sum()
        return tuple(round(float(x), 6) for x in p)

    def top_k(self, logits: np.ndarray, k: int = 3) -> tuple[tuple[str, float], ...]:
        row = np.asarray(logits)[0].astype(np.float64)
        e = np.exp(row - row.max())
        p = e / e.sum()
        order = np.argsort(p)[::-1][:k]
        return tuple((self.labels[int(i)], float(p[int(i)])) for i in order)

    def describe(self) -> dict:
        return {"model_dir": str(self.model_dir), "onnx": self._onnx_path.name,
                "max_length": self.max_length, "n_labels": len(self.labels)}


# ---------------------------------------------------------------------------------
# Startup canary: 200 frozen train rows the model must classify at or above a floor.
# Train rows, so its accuracy is higher than test accuracy and not comparable to it.
# ---------------------------------------------------------------------------------

CANARY_SEED = 20260910
CANARY_N = 200
RESERVED_TRAIN_MANIFESTS = ("train_holdout_3000", "exemplars_8")


class CanaryFailure(RuntimeError):
    """Tier 0 did not reach the canary floor on this host."""


@dataclass(frozen=True)
class CanarySet:
    split: str
    n: int
    seed: int
    indices: list[int]
    text_sha256: str
    labels_sha256: str
    excluded_manifests: list[str]
    purpose: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "split": self.split,
            "n": self.n,
            "seed": self.seed,
            "excluded_manifests": self.excluded_manifests,
            "text_sha256": self.text_sha256,
            "labels_sha256": self.labels_sha256,
            "indices": self.indices,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CanarySet":
        return cls(
            split=d["split"], n=d["n"], seed=d["seed"], indices=list(d["indices"]),
            text_sha256=d["text_sha256"], labels_sha256=d["labels_sha256"],
            excluded_manifests=list(d["excluded_manifests"]), purpose=d["purpose"],
        )


def build_canary(ds, *, n: int = CANARY_N, seed: int = CANARY_SEED,
                 manifest_dir: Path = DEFAULT_MANIFEST_DIR) -> CanarySet:
    """Draw `n` train rows that no other manifest uses (how canary_200.json was built)."""
    split_name = resolve_split("train")
    split = get_split(ds, split_name)
    reserved: set[int] = set()
    for name in RESERVED_TRAIN_MANIFESTS:
        reserved |= set(load_manifest(name, manifest_dir).indices)
    eligible = np.array([i for i in range(len(split)) if i not in reserved])
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible train rows for n={n}")

    rng = np.random.default_rng(seed)
    picked = sorted(int(eligible[i]) for i in rng.choice(len(eligible), size=n, replace=False))
    rows = split.select(picked)
    return CanarySet(
        split=split_name, n=n, seed=seed, indices=picked,
        text_sha256=hash_texts(list(rows["text"])),
        labels_sha256=hash_texts(label_names(ds)),
        excluded_manifests=list(RESERVED_TRAIN_MANIFESTS),
        purpose=("startup smoke test for the deployed INT8 Tier 0; TRAIN rows, so "
                 "accuracy here is NOT comparable to test_3000"),
    )


def verify_canary(canary: CanarySet, ds) -> None:
    """Re-hash the canary rows and the label list; raise on any drift."""
    split = get_split(ds, canary.split)
    rows = split.select(canary.indices)
    if hash_texts(list(rows["text"])) != canary.text_sha256:
        raise CanaryFailure("canary text drift: the rows no longer match the recorded sha256")
    if hash_texts(label_names(ds)) != canary.labels_sha256:
        raise CanaryFailure("canary label-space drift: the 100 labels changed")


def onnxruntime_version() -> str | None:
    try:
        ort = import_onnxruntime()
    except ImportError:
        return None
    return getattr(ort, "__version__", None)


def cpu_isa_flags() -> dict[str, bool | None]:
    """avx512_vnni / avx512f / avx2 for this CPU. `None` means the flags could not be
    read (for example on arm64), which is different from `False`."""
    wanted = ("avx512_vnni", "avx512f", "avx2")
    flags: set[str] | None = None

    if platform.system() == "Linux":
        try:
            text = Path("/proc/cpuinfo").read_text()
        except OSError:
            text = ""
        for line in text.splitlines():
            if line.startswith("flags") and ":" in line:
                flags = set(line.split(":", 1)[1].split())
                break
    elif platform.system() == "Darwin":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                capture_output=True, text=True, timeout=5)
            if out.returncode == 0 and out.stdout.strip():
                flags = set(re.split(r"\s+", out.stdout.lower().strip()))
        except (OSError, subprocess.SubprocessError):
            flags = None

    if flags is None:
        return {k: None for k in wanted}
    return {k: (k in flags) for k in wanted}


def hardware_report() -> dict[str, Any]:
    return {
        "onnxruntime_version": onnxruntime_version(),
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_isa_flags": cpu_isa_flags(),
    }


@dataclass(frozen=True)
class CanaryResult:
    accuracy: float
    n: int
    n_correct: int
    floor: float
    passed: bool
    hardware: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"accuracy": self.accuracy, "n": self.n, "n_correct": self.n_correct,
                "floor": self.floor, "passed": self.passed, "hardware": self.hardware}


def run_canary(tier0, ds, canary: CanarySet, *, floor: float, on_progress=None) -> CanaryResult:
    """Classify every canary row; raise CanaryFailure if accuracy is below `floor`."""
    verify_canary(canary, ds)
    split = get_split(ds, canary.split)
    rows = split.select(canary.indices)
    names = label_names(ds)
    gold = [names[int(x)] for x in rows["label"]]
    texts = list(rows["text"])
    preds = []
    for i, t in enumerate(texts, start=1):
        preds.append(tier0.classify(t).label)
        if on_progress is not None and i % 10 == 0:
            on_progress(i, len(texts))
    n_correct = sum(1 for p, g in zip(preds, gold) if p == g)
    acc = n_correct / len(gold)
    result = CanaryResult(accuracy=acc, n=len(gold), n_correct=n_correct, floor=floor,
                          passed=acc >= floor, hardware=hardware_report())
    if not result.passed:
        raise CanaryFailure(
            f"Tier 0 canary failed: accuracy {acc:.4f} on {len(gold)} frozen train rows "
            f"is below the floor {floor:.4f}. Hardware: {result.hardware}. "
            "Refusing to serve predictions on this host."
        )
    return result


class Tier0NotQualified(RuntimeError):
    """The canary has not passed on this host, so no prediction is returned."""


class CanaryStatus(str, Enum):
    PENDING = "pending"  # running; refuses
    PASSED = "passed"    # serves
    FAILED = "failed"    # refuses for the life of the process
    SKIPPED = "skipped"  # disabled by the operator; serves and says so

    @property
    def serves(self) -> bool:
        return self in (CanaryStatus.PASSED, CanaryStatus.SKIPPED)


class CanaryGate:
    """Thread-safe, write-once canary state. Checked on every prediction."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._settled = threading.Event()
        self._status = CanaryStatus.PENDING
        self._result: dict[str, Any] | None = None
        self._error: str | None = None
        self._reason: str | None = None
        self._started = time.monotonic()
        self._finished_after: float | None = None
        self._rows_done = 0
        self._rows_total = 0

    def _settle(self, status: CanaryStatus, **kw) -> None:
        with self._lock:
            if self._status is not CanaryStatus.PENDING:
                raise RuntimeError(f"canary gate already settled as {self._status.value}")
            self._status = status
            self._finished_after = time.monotonic() - self._started
            for k, v in kw.items():
                setattr(self, f"_{k}", v)
        self._settled.set()

    def mark_passed(self, result: dict[str, Any]) -> None:
        self._settle(CanaryStatus.PASSED, result=result)

    def mark_failed(self, error: str) -> None:
        self._settle(CanaryStatus.FAILED, error=error)

    def mark_skipped(self, reason: str) -> None:
        self._settle(CanaryStatus.SKIPPED, reason=reason)

    def note_progress(self, done: int, total: int) -> None:
        with self._lock:
            self._rows_done, self._rows_total = done, total

    def wait_until_settled(self, timeout: float) -> CanaryStatus:
        """Hold the caller up to `timeout` seconds. On Cloud Run this keeps CPU
        allocated so the background canary can make progress."""
        self._settled.wait(timeout=max(0.0, timeout))
        return self.status

    @property
    def status(self) -> CanaryStatus:
        with self._lock:
            return self._status

    def check_may_serve(self) -> None:
        status = self.status
        if status.serves:
            return
        if status is CanaryStatus.FAILED:
            raise Tier0NotQualified(
                f"Tier 0 is not qualified on this host: the startup canary failed "
                f"({self._error}). This is permanent for the life of the process."
            )
        raise Tier0NotQualified(
            "Warming up: the startup canary has not finished, so no prediction is returned yet."
        )

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            d: dict[str, Any] = {
                "status": self._status.value,
                "serves_predictions": self._status.serves,
                "elapsed_s": round(
                    self._finished_after if self._finished_after is not None
                    else time.monotonic() - self._started, 2),
            }
            if self._status is CanaryStatus.PENDING and self._rows_total:
                d["progress"] = {"rows_done": self._rows_done, "rows_total": self._rows_total}
            if self._result is not None:
                d.update(self._result)
            if self._error is not None:
                d["error"] = self._error
            if self._reason is not None:
                d["reason"] = self._reason
            return d


# ---------------------------------------------------------------------------------
# Configuration (configs/serve.yaml)
# ---------------------------------------------------------------------------------


class PrecisionMismatch(RuntimeError):
    """The threshold was calibrated for a different precision than is served."""


class ThresholdArtefactMismatch(RuntimeError):
    """The threshold was calibrated against different weights than are served."""


@dataclass(frozen=True)
class RouterThreshold:
    signal: str
    threshold: float
    precision: str
    calibration_mode: str
    percentile: float
    calibrated_on: str
    artefact: str
    seed: int
    target_escalation_rate: float
    achieved_escalation_rate_on_dev: float
    retained_tier0_accuracy_on_dev: float
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: Path) -> "RouterThreshold":
        if not path.exists():
            raise FileNotFoundError(f"no router threshold at {path}. Run `scripts/evaluate.py calibrate`.")
        d = json.loads(path.read_text())
        if d["calibrated_on"] != "dev_2000":
            raise ValueError(f"threshold was calibrated on {d['calibrated_on']!r}; only dev_2000 is allowed")
        if d.get("calibration_mode") != "percentile":
            raise ValueError(f"threshold uses calibration_mode={d.get('calibration_mode')!r}; expected percentile")
        return cls(
            signal=d["signal"], threshold=float(d["threshold"]),
            precision=d["precision"],
            calibration_mode=d["calibration_mode"],
            percentile=float(d["percentile"]),
            calibrated_on=d["calibrated_on"], artefact=d["artefact"],
            seed=int(d["seed"]),
            target_escalation_rate=float(d["target_escalation_rate"]),
            achieved_escalation_rate_on_dev=float(d["achieved_escalation_rate_on_dev"]),
            retained_tier0_accuracy_on_dev=float(d["retained_tier0_accuracy_on_dev"]),
            raw=d,
        )

    def as_dict(self) -> dict[str, Any]:
        return {"signal": self.signal, "threshold": self.threshold,
                "precision": self.precision,
                "calibration_mode": self.calibration_mode,
                "percentile": self.percentile,
                "calibrated_on": self.calibrated_on, "artefact": self.artefact,
                "seed": self.seed,
                "target_escalation_rate": self.target_escalation_rate,
                "achieved_escalation_rate_on_dev": self.achieved_escalation_rate_on_dev,
                "retained_tier0_accuracy_on_dev": self.retained_tier0_accuracy_on_dev}


@dataclass(frozen=True)
class ServiceConfig:
    tier0_precision: str
    tier0_model_dir: Path
    tier0_max_length: int
    threshold: RouterThreshold
    canary_row_set: Path
    canary_min_accuracy: float
    canary_measured_accuracy: float
    canary_enabled: bool
    tier0_model_dir_from_env: bool
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: Path | str | None = None, *, root: Path | None = None) -> "ServiceConfig":
        import yaml

        path = Path(path or os.environ.get(SERVE_CONFIG_ENV) or DEFAULT_SERVE_CONFIG)
        root = root or PROJECT_ROOT
        d = yaml.safe_load(path.read_text())

        precision = os.environ.get(TIER0_PRECISION_ENV, "").strip() or d["tier0"]["precision"]
        if precision not in PRECISIONS:
            raise ValueError(f"tier0.precision must be one of {PRECISIONS}, got {precision!r}")

        def keyed(section: dict, name: str):
            """Precision-keyed fields: FP32 and INT8 never share a threshold, artefact
            or canary figure."""
            v = section[name]
            if not isinstance(v, dict):
                raise ValueError(f"configs/serve.yaml: {name!r} must be keyed by precision")
            if precision not in v:
                raise ValueError(f"{name!r} has no entry for precision {precision!r}")
            return v[precision]

        threshold = RouterThreshold.load(root / keyed(d["router"], "threshold_file"))
        if threshold.precision != precision:
            raise PrecisionMismatch(
                f"serving precision {precision!r} but the threshold was calibrated on "
                f"{threshold.precision!r} logits."
            )

        # TIER0_MODEL_DIR overrides the file (used when the model is mounted in Docker).
        override = os.environ.get(TIER0_MODEL_DIR_ENV, "").strip()
        if override:
            model_dir = Path(override)
            if not model_dir.is_absolute():
                model_dir = root / model_dir
        else:
            model_dir = root / keyed(d["tier0"], "model_dir")

        served, calibrated = model_dir.name, Path(threshold.artefact).name
        if served != calibrated:
            raise ThresholdArtefactMismatch(
                f"Tier 0 serves {served!r} but the threshold was calibrated on "
                f"{calibrated!r}. Recalibrate on dev_2000 before serving new weights."
            )
        if threshold.signal != d["router"]["signal"]:
            raise ThresholdArtefactMismatch(
                f"serve.yaml routes on {d['router']['signal']!r} but the threshold is for {threshold.signal!r}"
            )

        return cls(
            tier0_precision=precision,
            tier0_model_dir=model_dir,
            tier0_max_length=int(d["tier0"]["max_length"]),
            threshold=threshold,
            canary_row_set=root / d["canary"]["row_set"],
            canary_min_accuracy=float(keyed(d["canary"], "min_accuracy")),
            canary_measured_accuracy=float(keyed(d["canary"], "measured_accuracy")),
            canary_enabled=bool(d["canary"]["enabled"]),
            tier0_model_dir_from_env=bool(override),
            raw=d,
        )


# ---------------------------------------------------------------------------------
# Classification and the HTTP app
# ---------------------------------------------------------------------------------


class ClassifyRequest(BaseModel):
    # Defined at module level so FastAPI reads it as a JSON body, not query params.
    text: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)


@dataclass(frozen=True)
class MarginRouter:
    """Flags a clause when its margin is below the dev-calibrated threshold."""

    threshold: float
    signal: str = "margin"

    def low_confidence(self, r: TierResult) -> bool:
        if r.label is None:
            return True
        if r.confidence is None:
            raise ValueError(f"tier {r.tier} returned no {self.signal}")
        return r.confidence < self.threshold


@dataclass
class Classifier:
    tier0: Any
    router: MarginRouter
    config: ServiceConfig
    gate: "CanaryGate | None" = None

    def classify(self, text: str) -> dict:
        # The gate is checked here, on every prediction, not only in the endpoint.
        if self.gate is not None:
            self.gate.check_may_serve()
        started = time.perf_counter()
        t0 = self.tier0.classify(text)
        tier0_ms = (time.perf_counter() - started) * 1000.0
        cost: LocalCost = local_usd_per_request(precision=self.config.tier0_precision)
        low = self.router.low_confidence(t0)
        return {
            "label": t0.label,
            "timing_ms": {
                "tier0_inference": round(tier0_ms, 2),
                "server_total": round((time.perf_counter() - started) * 1000.0, 2),
            },
            "margin": t0.confidence,
            "tier_used": t0.tier,
            "estimated_cost_usd": cost.usd,
            "low_confidence": low,
            "needs_review": low,
            "needs_review_meaning": "low confidence — human review recommended" if low else None,
            "top_3": [{"label": lbl, "score": sc} for lbl, sc in t0.top_k] if t0.top_k is not None else None,
            "distribution": list(t0.distribution) if t0.distribution is not None else None,
            "cost_detail": {
                "usd_per_1k": cost.usd * 1000.0,
                "per_tier": [{"tier": "tier0", "usd": cost.usd, "basis": cost.basis,
                              "is_estimate": cost.is_estimate,
                              "tariff_is_assumed": cost.tariff_is_assumed}],
                "is_estimate": cost.is_estimate,
                "tariff_is_assumed": cost.tariff_is_assumed,
                "source": "configs/costs.yaml",
            },
            "router": {
                "signal": self.router.signal,
                "threshold": self.router.threshold,
                "calibrated_on": self.config.threshold.calibrated_on,
                "calibrated_artefact": self.config.threshold.artefact,
            },
        }


def build_classifier(config: ServiceConfig | None = None, *, tier0=None) -> Classifier:
    """`tier0` can be injected so the HTTP layer is testable without the model files."""
    config = config or ServiceConfig.load()
    labels = load_labels()
    tier0 = tier0 if tier0 is not None else Tier0Encoder(
        model_dir=config.tier0_model_dir, labels=labels, max_length=config.tier0_max_length)
    return Classifier(tier0=tier0, config=config,
                      router=MarginRouter(threshold=config.threshold.threshold,
                                          signal=config.threshold.signal),
                      gate=CanaryGate())


def run_startup_canary(clf: Classifier, ds=None) -> dict[str, Any]:
    cfg = clf.config
    if not cfg.canary_enabled:
        return {"ran": False, "reason": "disabled in configs/serve.yaml", "hardware": hardware_report()}
    from src.data import load_ledgar

    canary = CanarySet.from_dict(json.loads(cfg.canary_row_set.read_text()))
    ds = ds if ds is not None else load_ledgar()
    started = time.monotonic()
    result = run_canary(clf.tier0, ds, canary, floor=cfg.canary_min_accuracy,
                        on_progress=clf.gate.note_progress if clf.gate is not None else None)
    hw = result.hardware
    print(f"Tier 0 canary passed: {result.n_correct}/{result.n} = {result.accuracy:.4f} "
          f"(floor {cfg.canary_min_accuracy:.4f}, reference {cfg.canary_measured_accuracy:.4f}) "
          f"in {time.monotonic() - started:.1f}s | precision={cfg.tier0_precision} "
          f"artefact={cfg.tier0_model_dir.name} | {hw.get('system')}/{hw.get('machine')} "
          f"isa={hw.get('cpu_isa_flags')}", flush=True)
    return {"ran": True, "reference_accuracy": cfg.canary_measured_accuracy, **result.as_dict()}


def create_app(config: ServiceConfig | None = None, *, tier0=None,
               run_canary_on_start: bool = True, canary_background: bool = True, ds=None):
    """Build the FastAPI app. The canary runs in a background thread by default, so
    the port opens immediately; `/classify` answers 503 until it passes."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse

    clf = build_classifier(config, tier0=tier0)
    gate = clf.gate
    assert gate is not None

    static_provenance = {
        "process": uuid4().hex[:12],
        "revision": os.environ.get("K_REVISION") or None,
        "region": os.environ.get("SERVICE_REGION") or None,
        "precision": clf.config.tier0_precision,
        "artefact": clf.config.tier0_model_dir.name,
        "onnxruntime_version": onnxruntime_version(),
        "cpu_isa_flags": cpu_isa_flags(),
        "machine": platform.machine(),
        "ort_telemetry_disabled": telemetry_disabled(),
    }

    def served_by() -> dict:
        c = gate.as_dict()
        return {**static_provenance,
                "canary": {k: c.get(k) for k in
                           ("status", "serves_predictions", "accuracy", "n_correct", "n", "floor")}}

    def run_canary_into_gate(*, reraise: bool) -> None:
        try:
            result = run_startup_canary(clf, ds)
        except Exception as exc:  # any error means the host is not qualified
            print(f"Tier 0 canary failed; this service will not predict: "
                  f"{type(exc).__name__}: {exc}", flush=True)
            gate.mark_failed(str(exc) if isinstance(exc, CanaryFailure) else f"{type(exc).__name__}: {exc}")
            if reraise:
                raise
            return
        if result.get("ran"):
            gate.mark_passed(result)
        else:
            gate.mark_skipped(str(result.get("reason", "canary disabled")))

    if not run_canary_on_start:
        gate.mark_skipped("explicitly skipped by the caller")
    elif canary_background:
        threading.Thread(target=run_canary_into_gate, name="canary",
                         kwargs={"reraise": False}, daemon=True).start()
    else:
        run_canary_into_gate(reraise=True)

    app = FastAPI(title="Cost-Aware Contract Intelligence",
                  description="LEDGAR clause classifier: fine-tuned DeBERTa-v3-base, ONNX FP32.")

    def facts() -> dict:
        try:
            return json.loads(DEMO_FACTS_PATH.read_text())
        except FileNotFoundError as exc:
            raise RuntimeError(f"{DEMO_FACTS_PATH} is missing") from exc

    def cost_comparison(answer: dict) -> dict:
        """This request's cost against the measured mean Sonnet 5 cost per clause."""
        api = facts().get("api_comparator", {})
        served = float(answer.get("estimated_cost_usd") or 0.0)
        api_per = float(api.get("usd_per_clause") or 0.0)
        vol = 100_000
        return {
            "served_usd": served,
            "api_usd": api_per,
            "api_model": api.get("model"),
            "api_basis": api.get("basis"),
            "ratio": (api_per / served) if served else None,
            "monthly_volume": vol,
            "served_monthly_usd": served * vol,
            "api_monthly_usd": api_per * vol,
            "saving_monthly_usd": (api_per - served) * vol,
            "source": api.get("source"),
            "served_basis": answer.get("cost_detail", {}).get("per_tier", [{}])[0].get("basis"),
            "tariff_is_assumed": answer.get("cost_detail", {}).get("tariff_is_assumed"),
        }

    max_warm_wait_s = 25

    @app.get("/health")
    def health(wait_for_canary: float = 0.0) -> dict:
        if wait_for_canary > 0:
            gate.wait_until_settled(min(float(wait_for_canary), max_warm_wait_s))
        return {
            "status": "ok",
            "architecture": f"tier0_{clf.config.tier0_precision} (single tier with a needs_review flag)",
            "tier0": {**clf.tier0.describe(), "precision": clf.config.tier0_precision,
                      "model_dir_from_env": clf.config.tier0_model_dir_from_env},
            "router": clf.config.threshold.as_dict(),
            "canary": gate.as_dict(),
            "runtime": {
                "onnxruntime_version": onnxruntime_version(),
                "cpu_isa_flags": cpu_isa_flags(),
                "ort_telemetry_disabled": telemetry_disabled(),
                "machine": platform.machine(),
                "region": os.environ.get("SERVICE_REGION") or None,
            },
            "served_by": served_by(),
        }

    @app.post("/classify")
    def classify(req: ClassifyRequest) -> dict:
        try:
            answer = clf.classify(req.text)
        except Tier0NotQualified as exc:
            status = gate.status
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "tier0_not_qualified",
                    "canary_status": status.value,
                    "retryable": status is CanaryStatus.PENDING,
                    "message": str(exc),
                    "estimated_wait_seconds": CANARY_ESTIMATED_SECONDS if status is CanaryStatus.PENDING else None,
                },
            ) from exc
        return {**answer, "served_by": served_by(), "cost_comparison": cost_comparison(answer)}

    @app.get("/facts")
    def get_facts() -> dict:
        return facts()

    @app.get("/figures/{name}")
    def figure(name: str):
        safe = Path(name).name  # basename only, no directory traversal
        if not safe.endswith(".png"):
            raise HTTPException(status_code=404, detail="not found")
        path = FIGURES_DIR / safe
        if not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(path, media_type="image/png",
                            headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return INDEX_HTML_PATH.read_text(encoding="utf-8")

    return app
