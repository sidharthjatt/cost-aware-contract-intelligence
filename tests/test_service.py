"""Service tests: config checks, the canary gate, the response shape and the HTTP layer.

A fake encoder stands in for the ONNX model so these run without models/. The last test
uses the real model and is skipped when models/onnx_ce10ep_1_fp32 is absent.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from src import service as svc

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "onnx_ce10ep_1_fp32"
GOVERNING_LAW = ("This Agreement shall be governed by and construed in accordance with the laws "
                 "of the State of New York, without regard to its conflict of laws principles.")


class FakeTier0:
    """Returns a fixed label with a chosen margin."""

    name = "tier0"

    def __init__(self, margin: float = 0.99, label: str = "Governing Laws"):
        self.margin, self.label = margin, label

    def classify(self, text: str) -> svc.TierResult:
        dist = tuple([0.0] * 99 + [1.0])
        return svc.TierResult(label=self.label, confidence=self.margin, tier="tier0",
                              top_k=((self.label, 0.99), ("Applicable Laws", 0.006), ("Construction", 0.001)),
                              distribution=dist)

    def describe(self) -> dict:
        return {"model_dir": "fake", "onnx": "fake.onnx", "max_length": 512, "n_labels": 100}


@pytest.fixture
def config():
    return svc.ServiceConfig.load()


@pytest.fixture
def client_factory(config):
    from fastapi.testclient import TestClient

    def make(margin=0.99, **kw):
        kw.setdefault("run_canary_on_start", False)
        return TestClient(svc.create_app(config, tier0=FakeTier0(margin), **kw))
    return make


# ---------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------


def test_config_serves_fp32_with_a_dev_calibrated_threshold(config):
    assert config.tier0_precision == "fp32"
    assert config.tier0_model_dir.name == "onnx_ce10ep_1_fp32"
    assert config.threshold.calibrated_on == "dev_2000"
    assert config.threshold.threshold == 0.5288638472557068


def _copy_config(tmp_path: Path, threshold_edit: dict) -> Path:
    (tmp_path / "configs").mkdir()
    shutil.copy(ROOT / "configs" / "serve.yaml", tmp_path / "configs" / "serve.yaml")
    shutil.copy(ROOT / "configs" / "canary_200.json", tmp_path / "configs" / "canary_200.json")
    t = json.loads((ROOT / "configs" / "router_threshold_fp32.json").read_text())
    t.update(threshold_edit)
    (tmp_path / "configs" / "router_threshold_fp32.json").write_text(json.dumps(t))
    return tmp_path / "configs" / "serve.yaml"


def test_threshold_calibrated_on_test_is_refused(tmp_path):
    path = _copy_config(tmp_path, {"calibrated_on": "test_3000"})
    with pytest.raises(ValueError):
        svc.ServiceConfig.load(path, root=tmp_path)


def test_threshold_from_other_weights_is_refused(tmp_path):
    path = _copy_config(tmp_path, {"artefact": "models/some_other_model"})
    with pytest.raises(svc.ThresholdArtefactMismatch):
        svc.ServiceConfig.load(path, root=tmp_path)


def test_threshold_from_other_precision_is_refused(tmp_path):
    path = _copy_config(tmp_path, {"precision": "int8"})
    with pytest.raises(svc.PrecisionMismatch):
        svc.ServiceConfig.load(path, root=tmp_path)


def test_model_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("TIER0_MODEL_DIR", "/models/onnx_ce10ep_1_fp32")
    cfg = svc.ServiceConfig.load()
    assert str(cfg.tier0_model_dir) == "/models/onnx_ce10ep_1_fp32" and cfg.tier0_model_dir_from_env


# ---------------------------------------------------------------------------------
# Canary gate
# ---------------------------------------------------------------------------------


def test_only_passed_and_skipped_serve():
    assert {s for s in svc.CanaryStatus if s.serves} == {svc.CanaryStatus.PASSED, svc.CanaryStatus.SKIPPED}


def test_gate_is_write_once_and_failure_is_permanent():
    g = svc.CanaryGate()
    with pytest.raises(svc.Tier0NotQualified):
        g.check_may_serve()
    g.mark_failed("accuracy 0.10 below floor")
    with pytest.raises(RuntimeError):
        g.mark_passed({})
    with pytest.raises(svc.Tier0NotQualified, match="permanent"):
        g.check_may_serve()


def test_gate_is_checked_inside_the_classifier(config):
    clf = svc.build_classifier(config, tier0=FakeTier0())
    with pytest.raises(svc.Tier0NotQualified):
        clf.classify("any clause")


def test_canary_refuses_a_tier_below_the_floor(config):
    from src.data import load_ledgar

    canary = svc.CanarySet.from_dict(json.loads(config.canary_row_set.read_text()))
    with pytest.raises(svc.CanaryFailure):
        svc.run_canary(FakeTier0(label="Notices"), load_ledgar(), canary, floor=0.80)


def test_cpu_flags_are_bool_or_none():
    flags = svc.cpu_isa_flags()
    assert set(flags) == {"avx512_vnni", "avx512f", "avx2"}
    assert all(v is None or isinstance(v, bool) for v in flags.values())


# ---------------------------------------------------------------------------------
# Classification and HTTP
# ---------------------------------------------------------------------------------


def test_low_margin_is_flagged_and_high_margin_is_not(config):
    for margin, flagged in ((0.10, True), (0.99, False)):
        clf = svc.build_classifier(config, tier0=FakeTier0(margin))
        clf.gate.mark_skipped("test")
        out = clf.classify("clause")
        assert out["needs_review"] is flagged and out["low_confidence"] is flagged


def test_response_has_the_fields_the_demo_page_reads_and_no_escalation_fields(client_factory):
    body = client_factory().post("/classify", json={"text": GOVERNING_LAW}).json()
    for key in ("label", "margin", "needs_review", "needs_review_meaning", "top_3", "distribution",
                "timing_ms", "router", "cost_comparison", "served_by", "estimated_cost_usd"):
        assert key in body
    assert body["tier_used"] == "tier0" and body["router"]["threshold"] == 0.5288638472557068
    assert not any("escalation" in k for k in body)
    assert body["cost_detail"]["tariff_is_assumed"] is True


def test_classify_returns_retryable_503_while_the_canary_runs(config):
    from fastapi.testclient import TestClient

    app = svc.create_app(config, tier0=FakeTier0(), run_canary_on_start=True, canary_background=True,
                         ds=_BlockingDataset())
    r = TestClient(app).post("/classify", json={"text": "clause"})
    assert r.status_code == 503
    assert r.json()["detail"]["retryable"] is True and r.json()["detail"]["canary_status"] == "pending"


class _BlockingDataset:
    """Makes the background canary wait, so the gate stays pending during the request."""

    def __getitem__(self, key):
        import time
        time.sleep(5)
        raise RuntimeError("test dataset")

    def __contains__(self, key):
        return True


@pytest.mark.parametrize("text", ["", "x" * (svc.MAX_INPUT_CHARS + 1)])
def test_bad_input_is_rejected_with_422(client_factory, text):
    assert client_factory().post("/classify", json={"text": text}).status_code == 422


def test_health_reports_architecture_canary_and_runtime(client_factory):
    h = client_factory().get("/health").json()
    assert h["architecture"].startswith("tier0_fp32")
    assert h["canary"]["status"] == "skipped"
    assert "cpu_isa_flags" in h["runtime"] and h["served_by"]["precision"] == "fp32"


def test_demo_page_facts_and_figures_are_served(client_factory):
    c = client_factory()
    assert "<html" in c.get("/").text.lower()
    assert c.get("/facts").json()["tier0"]["macro_f1"] == 0.8090515439998669
    assert c.get("/figures/accuracy_vs_cost.png").status_code == 200
    assert c.get("/figures/..%2Fconfigs%2Fserve.yaml").status_code == 404


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="models/onnx_ce10ep_1_fp32 not downloaded")
def test_real_model_reproduces_the_readme_margin():
    enc = svc.Tier0Encoder(MODEL_DIR, labels=json.loads((ROOT / "configs/labels.json").read_text())["labels"])
    r = enc.classify(GOVERNING_LAW)
    assert r.label == "Governing Laws"
    assert r.confidence == 0.9867302775382996
    assert np.isclose(sum(r.distribution), 1.0, atol=1e-4)
