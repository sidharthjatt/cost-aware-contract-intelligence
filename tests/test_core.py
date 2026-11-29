"""Core tests: data layer, metrics and statistics, LLM cost and batch plumbing.

Golden values come from committed files (results/, configs/) or from Anthropic's
published pricing example. No test calls an API or needs the model files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src import data, evaluation as ev, llm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CENT = 1e-9


def load_json(rel: str):
    return json.loads((ROOT / rel).read_text())


@pytest.fixture(scope="session")
def ledgar():
    """The real dataset at the pinned revision (downloaded once, then cached)."""
    return data.load_ledgar()


# ---------------------------------------------------------------------------------
# Data: labels, parsing, splits, manifests, prompts
# ---------------------------------------------------------------------------------


def test_labels_file_has_100_labels_in_dataset_order():
    labels = data.load_labels()
    assert len(labels) == 100 and len(set(labels)) == 100
    assert labels[0] == "Adjustments"


def test_normalizer_is_strict_no_fuzzy_matching():
    norm = data.LabelNormalizer(data.load_labels())
    assert norm.normalize('  "governing laws." ') == "Governing Laws"
    assert norm.normalize("Governing Law") is None          # near miss is not rescued
    assert norm.normalize("Anti Corruption Laws") is None   # interior hyphen matters
    assert norm.normalize(None) is None


@pytest.mark.parametrize("raw, label", [
    ('{"label": "Notices", "confidence": 0.8}', "Notices"),
    ('```json\n{"label": "Notices", "confidence": 0.8}\n```', "Notices"),
    ('<think>{"label": "Draft", "confidence": 0.1}</think>{"label": "Notices", "confidence": 0.7}', "Notices"),
])
def test_parse_response_reads_the_answer(raw, label):
    assert data.parse_response(raw).label == label


@pytest.mark.parametrize("raw", [
    '{"label": "Notices", "confidence": 1.5}',
    '{"label": "Notices", "confidence": 0.5, "extra": 1}',
    "<think>never finished",
    None,
])
def test_parse_response_rejects_bad_output(raw):
    with pytest.raises(data.ParseFailure):
        data.parse_response(raw)


def test_strict_parse_rejects_code_fences():
    with pytest.raises(data.ParseFailure):
        data.parse_response('```json\n{"label": "Notices", "confidence": 0.8}\n```', strict=True)


@pytest.mark.parametrize("split", ["test_3000", "test", "dev_2000", "validation"])
def test_selection_code_cannot_touch_dev_or_test(split):
    with pytest.raises(data.ForbiddenSplitError):
        data.assert_selection_split(split)


@pytest.mark.parametrize("split", ["test_3000", "train_holdout_3000", "train"])
def test_thresholds_calibrate_on_dev_only(split):
    with pytest.raises(data.ForbiddenSplitError):
        data.assert_threshold_split(split)
    assert data.assert_threshold_split("dev_2000") == "dev_2000"


def test_stratified_sampling_is_deterministic_and_exact():
    labels = [i % 7 for i in range(1000)] + [99] * 3
    a = data.stratified_indices(labels, 100, seed=1)
    assert a == data.stratified_indices(labels, 100, seed=1)
    assert len(a) == 100 and a == sorted(a) and len(set(a)) == 100


def test_hash_texts_is_order_sensitive_and_length_prefixed():
    assert data.hash_texts(["a", "b"]) != data.hash_texts(["b", "a"])
    assert data.hash_texts(["ab", "c"]) != data.hash_texts(["a", "bc"])


def test_dataset_revision_is_pinned():
    assert len(data.DATASET_REVISION) == 40


def test_frozen_manifests_match_the_pinned_dataset(ledgar):
    """Rebuilding every manifest from the pinned revision reproduces the committed files."""
    shas = data.check_all_manifests(ledgar)
    assert shas["test_3000"].startswith("e719c1109069")
    assert shas["dev_2000"].startswith("77d3341979f2")
    assert shas["train_holdout_3000"].startswith("97eebc04d0c7")


def test_zero_shot_prompt_bytes_match_the_stage1_batch():
    """sha256 recorded for the Stage 1 prompt: any byte change here would also change
    every cache key and the cached-prefix length."""
    assert data.render_zeroshot(data.load_labels()).sha256.startswith("29a4c26e4330")


def test_few_shot_prompt_bytes_match_the_fewshot_batch(ledgar):
    p = data.render_fewshot(data.load_labels(), ledgar["train"], n_exemplars=8)
    assert p.sha256.startswith("cb9498ce")


# ---------------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------------


def test_unmatched_outputs_count_as_wrong():
    r = ev.score(["A", "B", "A", "B"], ["A", None, "A", "B"])
    assert r.n == 4 and r.n_unmatched == 1 and r.accuracy == 0.75


def test_absent_classes_must_be_allowed_explicitly():
    with pytest.raises(ValueError):
        ev.score(["A", "A"], ["A", "A"], labels=["A", "B"])
    r = ev.score(["A", "A"], ["A", "A"], labels=["A", "B"], allow_absent_classes=True)
    assert r.macro_f1 == 0.5 and r.absent_classes == ["B"]


def test_published_macro_f1_is_the_mean_of_its_per_class_f1():
    m = load_json("results/fp32_local_onnx_ce10ep_seed1.json")["metrics"]
    per = list(m["per_class_f1"].values())
    assert len(per) == 100
    assert sum(per) / len(per) == m["macro_f1"] == 0.8090515439998669
    assert m["accuracy"] == pytest.approx(0.8733, abs=5e-5) and m["n"] == 3000


def test_fast_macro_f1_equals_the_reference_scorer():
    rng = np.random.default_rng(0)
    gold = rng.integers(0, 12, 500)
    pred = np.where(rng.random(500) < 0.7, gold, rng.integers(-1, 12, 500))
    names = [str(i) for i in range(12)]
    ref = ev.score([names[g] for g in gold], [names[p] if p >= 0 else None for p in pred], labels=names)
    assert abs(ev.fast_macro_f1(gold, pred, 12) - ref.macro_f1) < 1e-12


def test_paired_bootstrap_is_reproducible_from_its_seed():
    rng = np.random.default_rng(1)
    a, b = rng.random(300), rng.random(300) + 0.05
    run = lambda: ev.paired_bootstrap(300, lambda i: a[i].mean(), lambda i: b[i].mean(),  # noqa: E731
                                      n_resamples=500, seed=20260911)
    first, second = run(), run()
    assert first == second and first.lo < first.delta < first.hi


def test_escalation_bootstrap_golden_values_from_committed_json():
    e = load_json("results/served_config_escalation.json")
    bs = e["bootstrap"]
    assert e["delta"] == e["macro_f1"]["cascade"] - e["macro_f1"]["tier0"]
    assert round(e["delta"], 6) == 0.000822
    assert round(bs["lo"], 4) == -0.0060 and round(bs["hi"], 4) == 0.0072
    assert bs["n_resamples"] == 10_000 and bs["n_rows"] == 3000 and e["bootstrap_seed"] == 20260911
    assert e["n_escalated"] == 129


def test_mcnemar_golden_28_vs_21():
    p = ev.mcnemar_exact(28, 21)
    assert round(p, 3) == 0.392
    m = load_json("results/served_config_escalation.json")["mcnemar_escalated_rows"]
    assert (m["api_right_tier0_wrong"], m["tier0_right_api_wrong"]) == (28, 21)
    assert p == m["p_exact_two_sided"]


def test_mcnemar_edge_cases():
    assert ev.mcnemar_exact(0, 0) == 1.0
    assert ev.mcnemar_exact(5, 9) == ev.mcnemar_exact(9, 5)
    assert ev.mcnemar_exact(20, 0) < 1e-5


def test_margin_and_auroc():
    logits = np.array([[5.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    m = ev.margin(logits)
    assert m[0] > 0.9 and m[1] == pytest.approx(0.0)
    assert ev.auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert ev.auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 1, 0, 1])) == 0.5


def test_signal_comparison_refuses_the_test_split():
    with pytest.raises(data.ForbiddenSplitError):
        ev.compare_signals(np.zeros((4, 3)), np.zeros(4), split="test_3000")


def test_expected_calibration_error_hand_example():
    # Two bins used: confidence 0.9 (both right) and 0.6 (one of two right).
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    gold = np.array([0, 0, 0, 1])
    out = ev.expected_calibration_error(probs, gold, n_bins=15)
    assert out["ece"] == pytest.approx(0.5 * 0.1 + 0.5 * 0.1)
    assert sum(b["count"] for b in out["bins"]) == 4


def test_extra_metrics_on_perfect_predictions():
    names = ["A", "B", "C"]
    gold = np.array([0, 1, 2, 0, 1, 2])
    logits = np.eye(3)[gold] * 10.0
    m = ev.extra_metrics(logits, gold, names)
    assert m["macro_precision"] == m["macro_recall"] == m["weighted_recall"] == 1.0
    assert m["macro_pr_auc_ovr"] == 1.0 and m["macro_f1_check"] == 1.0
    assert len(m["best_5_classes_by_f1"]) == 3


def test_extra_metrics_file_agrees_with_published_macro_f1():
    path = RESULTS / "tier0_extra_metrics.json"
    if not path.exists():
        pytest.skip("results/tier0_extra_metrics.json not generated")
    m = json.loads(path.read_text())
    published = load_json("results/fp32_local_onnx_ce10ep_seed1.json")["metrics"]["macro_f1"]
    assert abs(m["macro_f1_check"] - published) < 1e-12
    assert m["n"] == 3000 and m["ece_n_bins"] == 15


def test_local_cost_reproduces_the_committed_figure():
    """$0.00088 per 1,000 comes from configs/costs.yaml with the assumed tariff."""
    local = ev.local_usd_per_request(precision="fp32")
    committed = load_json("results/cost_per_1k.json")["local_tier0_fp32"]
    assert local.usd * 1000 == committed["usd_per_1k"]
    assert local.basis == committed["basis"]
    assert local.tariff_is_assumed and local.is_estimate


def test_assumed_tariff_is_not_used_silently():
    with pytest.raises(ev.TariffUnavailableError):
        ev.local_usd_per_request(precision="fp32", allow_assumed_tariff=False)


# ---------------------------------------------------------------------------------
# LLM cost, usage, cache, batch join, ledger
# ---------------------------------------------------------------------------------


def test_anthropic_worked_example_with_prompt_caching():
    """Anthropic's published example: 10k uncached input $0.05, 40k cache reads $0.02,
    15k output $0.375, token subtotal $0.445."""
    parts = llm.cost_breakdown("claude-opus-5", input_tokens=10_000, output_tokens=15_000,
                               cache_read_tokens=40_000)
    assert parts["input"] == pytest.approx(0.05, abs=CENT)
    assert parts["cache_read"] == pytest.approx(0.02, abs=CENT)
    assert parts["output"] == pytest.approx(0.375, abs=CENT)
    assert parts["total"] == pytest.approx(0.445, abs=CENT)


def test_batch_discount_and_cache_read_multiply():
    assert llm.effective_rates("claude-sonnet-5", batch=True)["input"] * 1e6 == pytest.approx(1.0)
    assert llm.effective_rates("claude-sonnet-5", batch=True)["cache_read"] * 1e6 == pytest.approx(0.5 * 0.1 * 2.0)


@pytest.mark.parametrize("ttl, mult", [("5m", 1.25), ("1h", 2.0)])
def test_cache_write_multipliers(ttl, mult):
    rate = llm.effective_rates("claude-haiku-4-5-20251001", cache_ttl=ttl)["cache_write"] * 1e6
    assert rate == pytest.approx(mult * 1.0)


def test_stage1_ledger_rows_reproduce_the_committed_api_costs():
    ledger = llm.SpendLedger()
    committed = load_json("results/cost_per_1k.json")["api"]
    for model, c in committed.items():
        row = next(e for e in ledger.entries() if e.batch_id == c["batch_id"] and e.model == model)
        usage = llm.Usage(input_tokens=row.input_tokens, output_tokens=row.output_tokens,
                          cache_creation_input_tokens=row.cache_creation_input_tokens,
                          cache_read_input_tokens=row.cache_read_input_tokens, model=model)
        cost = llm.compute_cost(model, **usage.as_cost_kwargs(), batch=True, cache_ttl="1h")
        assert cost == pytest.approx(row.cost_usd, rel=1e-12)
        assert row.cost_usd / row.n_requests * 1000 == c["usd_per_1k"]


def test_total_recorded_spend_is_within_budget():
    ledger = llm.SpendLedger()
    assert ledger.cumulative_usd() == pytest.approx(3.5886898, abs=1e-6)
    assert ledger.cumulative_usd() < ledger.hard_stop_usd == 15.0


def test_missing_usage_field_raises_instead_of_defaulting_to_zero():
    with pytest.raises(llm.UsageFieldMissing):
        llm.parse_usage({"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 0})


def test_unreported_cache_fields_cannot_be_priced():
    u = llm.parse_usage({"input_tokens": 5, "output_tokens": 2}, cache_fields_reported=False)
    assert u.cache_read_input_tokens is None
    with pytest.raises(llm.UsageNotCostable):
        u.as_cost_kwargs()


def test_cache_key_includes_model_and_decoding_params():
    msg = [{"role": "user", "content": "x"}]
    a = llm.CacheKey.build("anthropic", "claude-sonnet-5", system="s", messages=msg, params={"max_tokens": 40})
    b = llm.CacheKey.build("anthropic", "claude-haiku-4-5-20251001", system="s", messages=msg, params={"max_tokens": 40})
    c = llm.CacheKey.build("anthropic", "claude-sonnet-5", system="s", messages=msg, params={"max_tokens": 41})
    assert len({a.digest, b.digest, c.digest}) == 3


def test_response_cache_round_trip_and_collision(tmp_path):
    cache = llm.ResponseCache(tmp_path)
    key = llm.CacheKey.build("anthropic", "m", system="s", messages=[])
    assert cache.get_or_none(key) is None
    cache.put(key, {"text": "a"})
    assert cache.get_or_none(key).response == {"text": "a"}
    cache.put(key, {"text": "a"})  # identical rewrite is fine
    with pytest.raises(llm.CacheCollisionError):
        cache.put(key, {"text": "b"})


def test_batch_results_are_joined_on_custom_id_not_position():
    fx = json.loads((ROOT / "tests" / "fixtures" / "batch_responses.json").read_text())
    ids = [llm.custom_id_for(fx["manifest"], i) for i in fx["submitted_row_indices"]]
    joined = llm.join_on_custom_id(ids, fx["results"])
    assert joined.n_succeeded + joined.n_failed == len(ids)
    for row, body in joined.row_indices().items():
        assert f"-{row:06d}" in next(r["custom_id"] for r in fx["results"]
                                     if r["result"].get("message") is body)


def test_batch_join_refuses_missing_or_unknown_ids():
    ok = {"custom_id": "m-000001", "result": {"type": "succeeded", "message": {}}}
    with pytest.raises(llm.BatchJoinError):
        llm.join_on_custom_id(["m-000001", "m-000002"], [ok])
    with pytest.raises(llm.BatchJoinError):
        llm.join_on_custom_id(["m-000002"], [ok])


def test_batch_requests_use_1h_cache_and_omit_temperature_when_none():
    reqs = llm.build_batch_requests("test_3000", [3, 1], ["a", "b"], model="claude-sonnet-5",
                                    system_prompt="SYS", max_tokens=40, temperature=None, prefix="s1s_")
    p = reqs[0].params
    assert p["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "temperature" not in p
    assert reqs[0].custom_id == "s1s_test_3000-000003"
    with pytest.raises(ValueError):
        llm.build_batch_requests("t", [1, 1], ["a", "b"], model="m", system_prompt="s", max_tokens=1)


def test_spending_needs_confirm_and_respects_the_hard_stop(tmp_path):
    ledger = llm.SpendLedger(tmp_path / "ledger.jsonl")
    est = llm.estimate_run_cost_bracket("r", provider="anthropic", model="claude-sonnet-5",
                                        n_requests=10, system_tokens=1000,
                                        per_request_input_tokens=[100] * 10,
                                        expected_output_tokens=20)
    assert est.gating_usd > est.optimistic_usd
    with pytest.raises(SystemExit):
        llm.require_confirmation(est, ledger, confirm=False, stream=open("/dev/null", "w"))
    with pytest.raises(llm.BudgetExceeded):
        ledger.assert_within_budget(ledger.hard_stop_usd + 1)
    with pytest.raises(llm.LedgerEstimateError):
        ledger.assert_within_budget(est.optimistic)


def test_token_counts_are_cached_per_model_and_never_estimated(tmp_path):
    class Client:
        calls = 0

        def count_tokens(self, *, model, system, messages):
            Client.calls += 1
            return {"a": 10, "b": 13}[model]

    tc = llm.TokenCounter(Client(), cache_root=tmp_path)
    msgs = [{"role": "user", "content": "x"}]
    assert tc.count_tokens("a", msgs) == 10 and tc.count_tokens("b", msgs) == 13
    assert tc.count_tokens("a", msgs) == 10 and Client.calls == 2

    class Broken:
        def count_tokens(self, **kw):
            raise ConnectionError("offline")

    with pytest.raises(llm.TokenCountUnavailable):
        llm.TokenCounter(Broken(), cache_root=tmp_path / "x").count_tokens("a", msgs)
