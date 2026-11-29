"""Evaluation: classification metrics, paired bootstrap, McNemar, routing signals,
threshold calibration, the local cost model, and the extra metrics added later
(precision, recall, PR-AUC, calibration error).

Macro-F1 is the primary metric. LEDGAR is long-tailed, so accuracy mostly reflects the
large classes. Model outputs that do not map to a label count as wrong; they are never
dropped from the denominator.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import comb
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yaml

from src.data import assert_threshold_split

ROOT = Path(__file__).resolve().parents[1]
COSTS_PATH = ROOT / "configs" / "costs.yaml"

# ---------------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------------


@dataclass
class ClassificationReport:
    macro_f1: float
    accuracy: float
    n: int
    n_unmatched: int
    format_failure_rate: float
    classes_in_gold: int
    classes_predicted: int
    classes_averaged: int
    absent_classes: list[str] = field(default_factory=list)
    per_class_f1: dict[str, float] = field(default_factory=dict)
    unmatched_samples: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "macro_f1": self.macro_f1,
            "accuracy": self.accuracy,
            "n": self.n,
            "n_unmatched": self.n_unmatched,
            "format_failure_rate": self.format_failure_rate,
            "classes_in_gold": self.classes_in_gold,
            "classes_predicted": self.classes_predicted,
            "classes_averaged": self.classes_averaged,
            "absent_classes": self.absent_classes,
            "per_class_f1": self.per_class_f1,
        }

    def render(self) -> str:
        text = (
            f"  macro-F1            : {self.macro_f1:.4f}   (primary metric)\n"
            f"  accuracy            : {self.accuracy:.4f}\n"
            f"  n                   : {self.n}\n"
            f"  unmatched outputs   : {self.n_unmatched} "
            f"({self.format_failure_rate:.2%}), counted as wrong\n"
            f"  classes in gold     : {self.classes_in_gold}\n"
            f"  classes predicted   : {self.classes_predicted}\n"
            f"  classes averaged    : {self.classes_averaged}"
        )
        if self.absent_classes:
            text += (
                f"\n  note: {len(self.absent_classes)} class(es) with no gold examples "
                f"were averaged in as 0.0: {', '.join(self.absent_classes[:5])}"
            )
        return text


def score(
    gold: Sequence[str],
    predicted: Sequence[str | None],
    *,
    labels: Sequence[str] | None = None,
    unmatched_samples: Sequence[str] = (),
    allow_absent_classes: bool = False,
) -> ClassificationReport:
    """Score predicted label strings against gold label strings.

    `None` in `predicted` means the output did not match any label and counts as wrong.
    `labels` is the set macro-F1 averages over (default: classes present in gold).
    Averaging over a class with no gold examples adds a 0.0 and lowers macro-F1, so it
    must be allowed explicitly with `allow_absent_classes=True`.
    """
    from sklearn.metrics import f1_score

    if len(gold) != len(predicted):
        raise ValueError(f"{len(gold)} gold labels but {len(predicted)} predictions")
    if not gold:
        raise ValueError("nothing to score")

    # A sentinel keeps unmatched outputs in the denominator without creating a class
    # that could ever be counted correct.
    UNMATCHED = "\x00__UNMATCHED__"
    preds = [UNMATCHED if p is None else p for p in predicted]

    average_over = list(labels) if labels is not None else sorted(set(gold))
    gold_set = set(gold)
    absent = [c for c in average_over if c not in gold_set]
    if absent and not allow_absent_classes:
        raise ValueError(
            f"{len(absent)} of {len(average_over)} classes to average over have no gold "
            f"examples ({absent[:5]}). Each would score 0.0 and lower macro-F1. Pass "
            "allow_absent_classes=True to accept this, or labels=None to average over "
            "the classes actually present."
        )

    per_class = f1_score(gold, preds, labels=average_over, average=None, zero_division=0)

    n_unmatched = sum(1 for p in predicted if p is None)
    return ClassificationReport(
        macro_f1=float(sum(per_class) / len(per_class)),
        accuracy=sum(g == p for g, p in zip(gold, preds)) / len(gold),
        n=len(gold),
        n_unmatched=n_unmatched,
        format_failure_rate=n_unmatched / len(gold),
        classes_in_gold=len(set(gold)),
        classes_predicted=len({p for p in predicted if p is not None}),
        classes_averaged=len(average_over),
        absent_classes=absent,
        per_class_f1={c: float(f) for c, f in zip(average_over, per_class)},
        unmatched_samples=list(unmatched_samples),
    )


# ---------------------------------------------------------------------------------
# Paired bootstrap over rows, and exact McNemar
# ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedBootstrap:
    """Paired-bootstrap interval on `stat_b - stat_a`. `p_sign` is two-sided: twice
    the smaller tail mass on either side of 0."""

    delta: float
    lo: float
    hi: float
    ci: float
    n_resamples: int
    n_rows: int
    p_sign: float

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0.0 or self.hi < 0.0

    def render(self, name: str = "delta") -> str:
        verdict = "excludes 0" if self.excludes_zero else "includes 0"
        return (
            f"  {name:<28}: {self.delta:+.4f}   "
            f"{self.ci:.0%} CI [{self.lo:+.4f}, {self.hi:+.4f}]  {verdict}\n"
            f"  {'':<28}  paired over {self.n_rows} rows, "
            f"{self.n_resamples} resamples, p={self.p_sign:.4f}"
        )


def fast_macro_f1(gold: np.ndarray, pred: np.ndarray, n_labels: int) -> float:
    """Vectorised macro-F1 over label ids 0..n_labels-1, for bootstrap resamples.
    `pred` may hold -1 for an unmatched output. Checked against `score` before use."""
    correct = gold == pred
    tp = np.bincount(gold[correct], minlength=n_labels)
    pred_pos = np.bincount(pred[pred >= 0], minlength=n_labels)
    gold_pos = np.bincount(gold, minlength=n_labels)
    denom = pred_pos + gold_pos
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def paired_bootstrap(
    n_rows: int,
    stat_a: Callable[[np.ndarray], float],
    stat_b: Callable[[np.ndarray], float],
    *,
    n_resamples: int = 10_000,
    seed: int,
    ci: float = 0.95,
) -> PairedBootstrap:
    """Percentile bootstrap on `stat_b(idx) - stat_a(idx)`. Both arms are evaluated on
    the same resampled rows, so shared row noise cancels in the difference. The arms
    must be aligned row for row."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if not 0.0 < ci < 1.0:
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    rng = np.random.default_rng(seed)
    base = np.arange(n_rows)
    point = stat_b(base) - stat_a(base)

    deltas = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n_rows, size=n_rows)
        deltas[i] = stat_b(idx) - stat_a(idx)

    tail = (1.0 - ci) / 2.0
    lo, hi = np.quantile(deltas, [tail, 1.0 - tail])
    below = float((deltas <= 0.0).mean())
    p = min(1.0, 2.0 * min(below, 1.0 - below))
    return PairedBootstrap(
        delta=float(point),
        lo=float(lo),
        hi=float(hi),
        ci=ci,
        n_resamples=n_resamples,
        n_rows=n_rows,
        p_sign=p,
    )


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar test on the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


# ---------------------------------------------------------------------------------
# Routing signals from Tier 0 logits. Higher always means more confident.
# ---------------------------------------------------------------------------------


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def max_softmax(logits: np.ndarray) -> np.ndarray:
    return softmax(logits).max(axis=-1)


def margin(logits: np.ndarray) -> np.ndarray:
    """Top-1 minus top-2 softmax probability. This is the deployed routing signal."""
    p = np.sort(softmax(logits), axis=-1)
    return p[..., -1] - p[..., -2]


def neg_entropy(logits: np.ndarray) -> np.ndarray:
    """Negated entropy of the softmax (nats), so that higher means more confident."""
    p = softmax(logits)
    return (p * np.log(np.clip(p, 1e-12, None))).sum(axis=-1)


CLOSED_FORM: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "max_softmax": max_softmax,
    "margin": margin,
    "neg_entropy": neg_entropy,
}


def feature_matrix(logits: np.ndarray) -> np.ndarray:
    """Features for the learned difficulty predictor, from the same logits only."""
    p = softmax(logits)
    srt = np.sort(p, axis=-1)
    return np.column_stack([
        srt[:, -1],
        srt[:, -1] - srt[:, -2],
        (p * np.log(np.clip(p, 1e-12, None))).sum(-1),
        srt[:, -3] if p.shape[1] >= 3 else np.zeros(len(p)),
        logits.max(axis=-1),
        logits.std(axis=-1),
    ])


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """AUROC by the rank (Mann-Whitney U) identity, with average ranks for ties.
    `positive` marks rows the score should rank high (here: Tier 0 was correct)."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"AUROC undefined with {n_pos} correct and {n_neg} wrong rows; one class is empty."
        )
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    s = score[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


@dataclass(frozen=True)
class SignalComparison:
    aurocs: dict[str, float]
    random_null: float
    random_null_ci95: tuple[float, float]
    oracle: float
    n: int
    n_correct: int
    split: str


def compare_signals(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    split: str,
    n_folds: int = 5,
    seed: int = 20260908,
    n_null: int = 1000,
) -> SignalComparison:
    """AUROC of each signal for predicting Tier 0 correctness, on the dev split only.
    The learned predictor is scored with cross-fitting so it is compared fairly."""
    assert_threshold_split(split)
    correct = np.asarray(labels) == np.asarray(logits).argmax(-1)

    aurocs = {name: auroc(fn(logits), correct) for name, fn in CLOSED_FORM.items()}
    aurocs["trained_difficulty"] = _cross_fitted_auroc(
        feature_matrix(logits), correct, n_folds=n_folds, seed=seed
    )

    rng = np.random.default_rng(seed)
    null = np.array([auroc(rng.random(len(correct)), correct) for _ in range(n_null)])
    return SignalComparison(
        aurocs=aurocs,
        random_null=float(null.mean()),
        random_null_ci95=(float(np.percentile(null, 2.5)), float(np.percentile(null, 97.5))),
        oracle=1.0,
        n=len(correct),
        n_correct=int(correct.sum()),
        split=split,
    )


def _cross_fitted_auroc(X: np.ndarray, correct: np.ndarray, *, n_folds: int, seed: int) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    oof = np.zeros(len(correct))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, correct):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
        model.fit(X[tr], correct[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return auroc(oof, correct)


@dataclass(frozen=True)
class Sweep:
    """Escalation rate against retained Tier 0 accuracy over candidate thresholds."""

    signal: str
    split: str
    thresholds: np.ndarray = field(repr=False)
    escalation_rate: np.ndarray = field(repr=False)
    retained_accuracy: np.ndarray = field(repr=False)

    def threshold_for_escalation(self, target: float) -> float:
        idx = int(np.argmin(np.abs(self.escalation_rate - target)))
        return float(self.thresholds[idx])


def sweep_thresholds(logits: np.ndarray, labels: np.ndarray, *, signal: str, split: str,
                     n_points: int = 201) -> Sweep:
    """Calibrate on dev only. A row escalates when its signal is below the threshold."""
    assert_threshold_split(split)
    score = CLOSED_FORM[signal](logits)
    correct = np.asarray(labels) == np.asarray(logits).argmax(-1)
    qs = np.linspace(0.0, 1.0, n_points)
    ths = np.quantile(score, qs)
    esc = np.array([(score < t).mean() for t in ths])
    ret = np.array([correct[score >= t].mean() if (score >= t).any() else np.nan for t in ths])
    return Sweep(signal=signal, split=split, thresholds=ths,
                 escalation_rate=esc, retained_accuracy=ret)


_PREFIX = {"dev_2000": "dev", "train_holdout_3000": "sel", "test_3000": "test"}


@dataclass(frozen=True)
class SplitLogits:
    split: str
    logits: np.ndarray
    labels: np.ndarray
    row_indices: np.ndarray | None
    absent_classes: np.ndarray
    n_classes: int


def load_split(npz_path: Path | str, split: str, *, for_calibration: bool = False) -> SplitLogits:
    """Read one split's logits from a Tier 0 `.npz`. With `for_calibration=True` only
    the dev split is allowed."""
    if for_calibration:
        assert_threshold_split(split)
    if split not in _PREFIX:
        raise KeyError(f"unknown split {split!r}; expected one of {sorted(_PREFIX)}")
    p = _PREFIX[split]

    with np.load(npz_path) as z:
        keys = set(z.files)
        if f"{p}_logits" not in keys:
            raise KeyError(f"{npz_path} has no {p}_logits (found {sorted(keys)}).")
        logits = np.asarray(z[f"{p}_logits"], dtype=float)
        labels = np.asarray(z[f"{p}_labels"] if f"{p}_labels" in keys else z["dev_labels"])
        idx_key = {"dev": "dev_2000_indices", "test": "test_3000_indices"}.get(p)
        row_idx = np.asarray(z[idx_key]) if idx_key in keys else None
        absent = np.asarray(z["dev_absent_classes"]) if "dev_absent_classes" in keys else np.array([], int)

    if len(logits) != len(labels):
        raise ValueError(f"{split}: {len(logits)} logit rows but {len(labels)} labels")
    return SplitLogits(split=split, logits=logits, labels=labels, row_indices=row_idx,
                       absent_classes=absent if p == "dev" else np.array([], int),
                       n_classes=logits.shape[1])


# ---------------------------------------------------------------------------------
# Additional metrics (computed 2026-11-29 from the published FP32 model)
# ---------------------------------------------------------------------------------


def expected_calibration_error(probs: np.ndarray, gold: np.ndarray, n_bins: int = 15) -> dict:
    """ECE with equal-width bins on the top-1 probability. Returns the ECE and the
    per-bin data for a reliability diagram."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == gold).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin i holds (edges[i], edges[i+1]]; a confidence of exactly 0 goes into bin 0.
    which = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    bins, ece = [], 0.0
    n = len(conf)
    for b in range(n_bins):
        mask = which == b
        count = int(mask.sum())
        if count:
            acc_b, conf_b = float(correct[mask].mean()), float(conf[mask].mean())
            ece += abs(acc_b - conf_b) * count / n
        else:
            acc_b = conf_b = None
        bins.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "count": count,
                     "accuracy": acc_b, "mean_confidence": conf_b})
    return {"ece": float(ece), "n_bins": n_bins, "bins": bins}


def extra_metrics(logits: np.ndarray, gold: np.ndarray, names: list[str], *, n_bins: int = 15) -> dict:
    """Precision, recall, one-vs-rest PR-AUC, ECE and best/worst classes from logits.
    Averages run over the classes present in gold, as macro-F1 does."""
    from sklearn.metrics import average_precision_score, precision_recall_fscore_support

    logits = np.asarray(logits, dtype=np.float64)
    gold = np.asarray(gold).astype(int)
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    present = sorted(set(gold.tolist()))

    out: dict[str, Any] = {"n": int(len(gold)), "classes_averaged": len(present)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            gold, pred, labels=present, average=avg, zero_division=0)
        out[f"{avg}_precision"] = float(p)
        out[f"{avg}_recall"] = float(r)
        out[f"{avg}_f1"] = float(f)

    ap = [float(average_precision_score((gold == c).astype(int), probs[:, c])) for c in present]
    out["macro_pr_auc_ovr"] = float(np.mean(ap))

    cal = expected_calibration_error(probs, gold, n_bins=n_bins)
    out["ece"] = cal["ece"]
    out["ece_n_bins"] = n_bins
    out["reliability_bins"] = cal["bins"]

    rep = score([names[i] for i in gold], [names[i] for i in pred])
    support = Counter(gold.tolist())
    ranked = sorted(rep.per_class_f1.items(), key=lambda kv: (-kv[1], kv[0]))
    row = lambda kv: {"label": kv[0], "f1": kv[1], "support": support[names.index(kv[0])]}  # noqa: E731
    out["best_5_classes_by_f1"] = [row(kv) for kv in ranked[:5]]
    out["worst_5_classes_by_f1"] = [row(kv) for kv in ranked[::-1][:5]]
    out["macro_f1_check"] = rep.macro_f1
    return out


# ---------------------------------------------------------------------------------
# Local cost model: amortised device cost plus measured energy, from costs.yaml
# ---------------------------------------------------------------------------------

JOULES_PER_KWH = 3.6e6


class TariffUnavailableError(RuntimeError):
    """Only an assumed tariff exists and the caller did not ask for it."""


class MeasurementUnavailable(RuntimeError):
    """A per-precision measurement needed for cost is missing."""


@dataclass(frozen=True)
class Tariff:
    usd_per_kwh: float
    is_assumed: bool
    basis: str


@dataclass(frozen=True)
class LocalCost:
    usd: float
    basis: str
    is_estimate: bool
    tariff_is_assumed: bool = False


def load_hardware(path: Path | None = None) -> dict:
    return yaml.safe_load((path or COSTS_PATH).read_text())["local_hardware"]


def resolve_tariff(hw: dict, *, allow_assumed: bool = False) -> Tariff:
    """The measured electricity tariff if there is one; the assumed one only when the
    caller asks for it, and then marked as assumed."""
    measured = hw.get("electricity_cost_usd_per_kwh_measured")
    if measured is not None:
        return Tariff(float(measured), False, "measured from tariff document")

    assumed = hw.get("electricity_cost_usd_per_kwh_assumed")
    if assumed is None:
        raise TariffUnavailableError(
            "configs/costs.yaml has neither electricity_cost_usd_per_kwh_measured nor _assumed."
        )
    if not allow_assumed:
        raise TariffUnavailableError(
            f"electricity_cost_usd_per_kwh_measured is null. An assumed value ({assumed} "
            "USD/kWh) exists but is only used when allow_assumed=True."
        )
    return Tariff(
        float(assumed), True,
        "ASSUMED: ~Rs 8/kWh guess at a Rajasthan domestic slab, supplied in "
        "conversation, never verified against a bill",
    )


def device_cost_usd(hw: dict) -> float:
    """Device price, converted from INR with the recorded FX rate."""
    return float(hw["device_cost_amount"]) / float(hw["fx"]["usd_per_inr_rate"])


def energy_usd_per_1k(joules_per_request: float, tariff_usd_per_kwh: float) -> float:
    return 1000.0 * (joules_per_request / JOULES_PER_KWH) * tariff_usd_per_kwh


_TIER0_ROW = {"int8": "tier0_encoder_onnx_int8", "fp32": "tier0_encoder_onnx_fp32"}


def _tier0_hw(hw: dict, precision: str) -> dict:
    try:
        key = _TIER0_ROW[precision]
    except KeyError:
        raise ValueError(f"unknown Tier 0 precision {precision!r}; "
                         f"expected one of {sorted(_TIER0_ROW)}") from None
    row = hw["per_tier_throughput"][key]
    missing = [f for f in ("energy_joules_per_request", "requests_per_second") if row.get(f) is None]
    if missing:
        raise MeasurementUnavailable(
            f"configs/costs.yaml has no measured {', '.join(missing)} for {key}. "
            "Measure it with `scripts/evaluate.py bench` rather than borrowing the other "
            "precision's figures."
        )
    return row


def local_usd_per_request(*, hw: dict | None = None, allow_assumed_tariff: bool = True,
                          lifetime_requests: int | None = None,
                          precision: str = "fp32") -> LocalCost:
    """Cost of one local request: device cost spread over its projected lifetime
    requests, plus measured marginal energy, for the given precision."""
    hw = load_hardware() if hw is None else hw
    tariff = resolve_tariff(hw, allow_assumed=allow_assumed_tariff)
    row = _tier0_hw(hw, precision)
    if lifetime_requests is not None:
        n = int(lifetime_requests)
    else:
        n = int(round(float(row["requests_per_second"]) * 3600 * 24 * 365
                      * float(hw["device_lifetime_years"]) * float(hw["duty_cycle"])))
    capital = device_cost_usd(hw) / n
    energy = energy_usd_per_1k(float(row["energy_joules_per_request"]), tariff.usd_per_kwh) / 1000.0
    return LocalCost(
        usd=capital + energy,
        basis=(f"{precision}: capital {device_cost_usd(hw):.2f} USD / {n:,} lifetime "
               f"requests (at {float(row['requests_per_second']):.4f} req/s) "
               f"+ marginal energy {float(row['energy_joules_per_request']):.6f} J/req "
               f"at {tariff.usd_per_kwh} USD/kWh"),
        is_estimate=True,
        tariff_is_assumed=tariff.is_assumed,
    )
