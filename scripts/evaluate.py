"""Local evaluation on the Mac: no training, no API calls.

    python scripts/evaluate.py export --fp32-dir <trained fp32 weights> --out models/onnx_ce10ep_1_fp32
    python scripts/evaluate.py score --model-dir models/onnx_ce10ep_1_fp32 --precision fp32 --seed 1 \
        --out results/fp32_local_onnx_ce10ep_seed1.json --save-logits results/test_logits_fp32_local_ce10ep_seed1.npz
    python scripts/evaluate.py extra-metrics --logits results/test_logits_fp32_local_ce10ep_seed1.npz
    python scripts/evaluate.py dev-logits --model-dir models/onnx_ce10ep_1_fp32 --precision fp32 --seed 1 \
        --out results/dev_logits_fp32_local_ce10ep_seed1.npz
    python scripts/evaluate.py calibrate --precision fp32 --seed 1 --target-escalation 0.040556 \
        --logits results/dev_logits_fp32_local_ce10ep_seed1.npz
    python scripts/evaluate.py signals --npz <dev logits npz> --seed 1      (or --aggregate)
    python scripts/evaluate.py escalation        # needs results/stage1_results.json (not in git)
    python scripts/evaluate.py bench --onnx-dir models/onnx_ce10ep_1_fp32 --tier tier0_encoder_onnx_fp32
    python scripts/evaluate.py ood <base_url> [--write]
    python scripts/evaluate.py report [--inputs] [--figures] [--demo-facts]

Thresholds are calibrated on dev_2000 only. Raw logits (.npz) are gitignored; the small
JSON summaries in results/ are committed.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    DEFAULT_MANIFEST_DIR, ParseFailure, assert_threshold_split, get_split, label_names,
    load_ledgar, load_manifest, parse_response, verify_manifest,
)
from src.evaluation import (  # noqa: E402
    CLOSED_FORM, compare_signals, extra_metrics, fast_macro_f1, load_split,
    local_usd_per_request, mcnemar_exact, paired_bootstrap, score, sweep_thresholds,
)

R = Path("results")
FIG = Path("docs/figures")
SONNET, HAIKU = "claude-sonnet-5", "claude-haiku-4-5-20251001"


# ---------------------------------------------------------------------------------
# ONNX inference over a manifest
# ---------------------------------------------------------------------------------


def onnx_logits(model_dir: Path, texts: list[str], *, max_length: int, batch_size: int) -> np.ndarray:
    from src.service import import_onnxruntime
    from transformers import AutoTokenizer

    ort = import_onnxruntime()
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    sess = ort.InferenceSession(str(next(model_dir.glob("*.onnx"))), providers=["CPUExecutionProvider"])
    wanted = {i.name for i in sess.get_inputs()}
    chunks = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], truncation=True, max_length=max_length,
                  padding=True, return_tensors="np")
        chunks.append(sess.run(None, {k: v.astype(np.int64) for k, v in enc.items() if k in wanted})[0])
        if i % 500 == 0:
            print(f"  {i}/{len(texts)}", flush=True)
    return np.concatenate(chunks, 0)


def cmd_export(a) -> int:
    """Export trained torch FP32 weights to ONNX FP32 (the served artefact). Run with the
    pinned export toolchain listed in training/train_deberta.py. Refuses to overwrite."""
    if a.out.exists() and any(a.out.glob("*.onnx")):
        raise SystemExit(f"{a.out} already holds an ONNX export; a calibrated threshold and "
                         "a measured canary describe those bytes, so it is not overwritten")
    if not a.fp32_dir.exists():
        raise SystemExit(f"no such weights directory: {a.fp32_dir}")
    from optimum.onnxruntime import ORTModelForSequenceClassification
    from transformers import AutoTokenizer

    from src.service import import_onnxruntime

    import_onnxruntime()  # disable telemetry before optimum creates a session
    ORTModelForSequenceClassification.from_pretrained(str(a.fp32_dir), export=True).save_pretrained(str(a.out))
    AutoTokenizer.from_pretrained(str(a.fp32_dir)).save_pretrained(str(a.out))
    for f in sorted(a.out.glob("*.onnx")):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")
    return 0


def cmd_score(a) -> int:
    """Score an ONNX model on a reporting manifest (default test_3000) on this machine."""
    ds = load_ledgar()
    man = load_manifest(a.manifest, DEFAULT_MANIFEST_DIR)
    verify_manifest(man, ds, DEFAULT_MANIFEST_DIR)
    names = label_names(ds)
    split = get_split(ds, man.split)
    rows = split.select(man.indices)
    texts = list(rows["text"])
    gold_ids = np.array([int(x) for x in rows["label"]])
    gold = [names[int(x)] for x in gold_ids]
    print(f"manifest {man.name} sha={man.text_sha256[:16]} ({len(texts)} rows); "
          f"artefact {a.model_dir} [{a.precision}]")

    logits = onnx_logits(a.model_dir, texts, max_length=a.max_length, batch_size=a.batch_size)
    if len(logits) != man.n:
        raise SystemExit(f"scored {len(logits)} rows for a {man.n}-row manifest")
    pred = [names[i] for i in logits.argmax(-1)]
    rep = score(gold, pred, labels=sorted(set(gold)))
    print(rep.render())

    if a.save_logits:
        a.save_logits.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            a.save_logits,
            test_3000_logits=logits,
            test_3000_indices=np.array(man.indices),
            test_3000_labels=gold_ids,
            provenance=np.array(json.dumps({
                "precision": a.precision, "isa": "arm64_local", "artefact": str(a.model_dir),
                "seed": a.seed, "manifest": man.name, "manifest_sha256": man.text_sha256})))
        print(f"wrote logits -> {a.save_logits}")

    payload = {"seed": a.seed, "artefact": str(a.model_dir), "manifest": man.name,
               "manifest_sha256": man.text_sha256, "isa": "arm64_local", "metrics": rep.as_dict()}
    out = a.out or Path(f"results/{a.precision}_local_seed{a.seed}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {out}")
    return 0


def cmd_dev_logits(a) -> int:
    """Dev-split logits for threshold calibration. Prints no metrics: dev is not a
    reporting split."""
    assert_threshold_split(a.manifest)
    ds = load_ledgar()
    man = load_manifest(a.manifest, DEFAULT_MANIFEST_DIR)
    verify_manifest(man, ds, DEFAULT_MANIFEST_DIR)
    names = label_names(ds)
    split = get_split(ds, man.split)
    rows = split.select(man.indices)
    labels = np.array([int(x) for x in rows["label"]])
    absent = np.array(sorted(set(range(len(names))) - set(labels.tolist())), dtype=int)
    logits = onnx_logits(a.model_dir, list(rows["text"]), max_length=a.max_length, batch_size=a.batch_size)

    out = a.out or Path(f"results/dev_logits_{a.precision}_local_ce_seed{a.seed}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, dev_logits=logits, dev_labels=labels, dev_2000_indices=np.array(man.indices),
        dev_absent_classes=absent,
        provenance=np.array(json.dumps({
            "precision": a.precision, "isa": "arm64_local", "artefact": str(a.model_dir),
            "seed": a.seed, "manifest": man.name, "manifest_sha256": man.text_sha256,
            "max_length": a.max_length, "batch_size": a.batch_size})))
    print(f"wrote {out} ({len(logits)} rows)")
    return 0


# ---------------------------------------------------------------------------------
# Router threshold and routing-signal comparison (dev only)
# ---------------------------------------------------------------------------------


def cmd_calibrate(a) -> int:
    """Turn a target escalation rate (a percentile of the dev margin distribution) into
    the absolute threshold the service compares each request against."""
    if not 0.0 < a.target_escalation < 1.0:
        raise SystemExit(f"--target-escalation must be in (0, 1), got {a.target_escalation}")
    out = a.out or Path(f"configs/router_threshold_{a.precision}.json")
    npz_path = a.logits or Path(f"results/dev_logits_{a.precision}_local_ce_seed{a.seed}.npz")
    d = np.load(npz_path, allow_pickle=True)
    if "provenance" not in d.files:
        raise SystemExit(f"{npz_path} has no provenance block")
    prov = json.loads(str(d["provenance"]))
    split = prov["manifest"]
    assert_threshold_split(split)
    if prov["precision"] != a.precision or prov["isa"] != "arm64_local":
        raise SystemExit(f"logits are {prov['precision']}/{prov['isa']}, expected {a.precision}/arm64_local")
    if prov["seed"] != a.seed:
        raise SystemExit(f"npz is seed {prov['seed']}, --seed says {a.seed}")

    logits, labels = d["dev_logits"], d["dev_labels"]
    sig = CLOSED_FORM[a.signal](logits)
    threshold = float(np.quantile(sig, a.target_escalation))
    escalate = sig < threshold
    correct = np.asarray(labels) == np.asarray(logits).argmax(-1)
    payload = {
        "signal": a.signal, "calibration_mode": "percentile", "threshold": threshold,
        "rule": "escalate when signal < threshold", "percentile": a.target_escalation * 100.0,
        "target_escalation_rate": a.target_escalation,
        "achieved_escalation_rate_on_dev": float(escalate.mean()),
        "retained_tier0_accuracy_on_dev": float(correct[~escalate].mean()),
        "calibrated_on": split, "calibrated_on_manifest_sha256": prov["manifest_sha256"],
        "artefact": prov["artefact"], "seed": prov["seed"], "precision": prov["precision"],
        "isa": prov["isa"], "max_length": prov["max_length"], "n_dev_rows": int(len(labels)),
        "source_npz": str(npz_path),
    }
    print(json.dumps({k: payload[k] for k in ("threshold", "percentile", "achieved_escalation_rate_on_dev",
                                              "retained_tier0_accuracy_on_dev")}, indent=2))
    if a.write:
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {out}")
    else:
        print(f"(not written; pass --write to overwrite {out})")
    return 0


def cmd_signals(a) -> int:
    """E5: AUROC of each routing signal for predicting Tier 0 correctness on dev_2000,
    per seed, or the mean and sd over seeds 1-3 with --aggregate."""
    seeds = (1, 2, 3)
    if a.aggregate:
        per = {}
        for s in seeds:
            p = Path(f"results/{a.prefix}_seed{s}.json")
            if not p.exists():
                raise SystemExit(f"missing {p}; the aggregate needs all three seeds")
            per[s] = json.loads(p.read_text())
        signals = sorted(per[1]["aurocs"])
        ranks = {s: {sig: i + 1 for i, sig in enumerate(sorted(signals, key=lambda x: -per[s]["aurocs"][x]))}
                 for s in seeds}
        agg = {sig: {"mean": statistics.mean([per[s]["aurocs"][sig] for s in seeds]),
                     "sd": statistics.stdev([per[s]["aurocs"][sig] for s in seeds]),
                     "per_seed": [per[s]["aurocs"][sig] for s in seeds],
                     "per_seed_rank": [ranks[s][sig] for s in seeds]} for sig in signals}
        for sig in sorted(signals, key=lambda x: -agg[x]["mean"]):
            print(f"  {sig:20s} {agg[sig]['mean']:.4f} +/- {agg[sig]['sd']:.4f}  ranks {agg[sig]['per_seed_rank']}")
        out = a.out or Path(f"results/{a.prefix}_aggregate.json")
        out.write_text(json.dumps({"experiment": "E5 (exploratory, AGGREGATE)", "n_seeds": 3,
                                   "seeds": list(seeds), "aurocs": agg}, indent=2))
        print(f"wrote {out}")
        return 0

    d = load_split(a.npz, "dev_2000", for_calibration=True)
    cmp_ = compare_signals(d.logits, d.labels, split="dev_2000")
    for name, v in sorted(cmp_.aurocs.items(), key=lambda kv: -kv[1]):
        print(f"  {name:22s} AUROC {v:.4f}")
    sweeps = {}
    for sig in ("margin", "max_softmax", "neg_entropy"):
        sw = sweep_thresholds(d.logits, d.labels, signal=sig, split="dev_2000")
        pts = []
        for t in a.targets:
            th = sw.threshold_for_escalation(t)
            i = int(np.argmin(np.abs(sw.thresholds - th)))
            pts.append({"target_escalation": t, "threshold": float(th),
                        "escalation_rate": float(sw.escalation_rate[i]),
                        "retained_accuracy": float(sw.retained_accuracy[i])})
        sweeps[sig] = pts
    out = a.out or Path(f"results/{a.prefix}_seed{a.seed}.json")
    out.write_text(json.dumps({"experiment": "E5", "seed": a.seed, "npz": Path(a.npz).name,
                               "split": "dev_2000", "n": cmp_.n, "n_tier0_correct": cmp_.n_correct,
                               "aurocs": cmp_.aurocs, "random_null": cmp_.random_null,
                               "random_null_ci95": list(cmp_.random_null_ci95), "sweeps": sweeps}, indent=2))
    print(f"wrote {out}")
    return 0


# ---------------------------------------------------------------------------------
# Escalation analysis at the served operating point (bootstrap + McNemar)
# ---------------------------------------------------------------------------------


def cmd_escalation(a) -> int:
    """Does sending low-margin rows to Sonnet 5 beat Tier 0 alone on test_3000? Uses
    Sonnet's saved zero-shot answers, so no API call. n = 1 seed, and the escalation
    rate was chosen on test, so this is in-sample for the rate."""
    bootstrap_seed = 20260911
    thr_d = json.loads(a.threshold_file.read_text())
    thr = float(thr_d["threshold"])
    if thr_d["calibrated_on"] != "dev_2000":
        raise SystemExit("threshold must be calibrated on dev_2000")

    npz = np.load(a.logits, allow_pickle=True)
    prov = json.loads(str(npz["provenance"]))
    if prov["precision"] != thr_d["precision"] or prov["isa"] != thr_d["isa"]:
        raise SystemExit("logits and threshold are for different precisions")
    if Path(prov["artefact"]).name != Path(thr_d["artefact"]).name:
        raise SystemExit("logits and threshold come from different artefacts")
    logits = npz["test_3000_logits"]
    gold_i = npz["test_3000_labels"].astype(int)
    index = npz["test_3000_indices"]

    names: list[str] = json.loads(Path("configs/labels.json").read_text())["labels"]
    name_to_id = {n: i for i, n in enumerate(names)}
    rows = json.loads(a.stage1.read_text())["models"][SONNET]["rows"]
    api_pred: dict[int, str | None] = {}
    for k, body in rows.items():
        try:
            api_pred[int(k)] = parse_response(body.get("text", "")).label
        except ParseFailure:
            api_pred[int(k)] = None
    if any(int(i) not in api_pred for i in index):
        raise SystemExit("some test rows have no Sonnet 5 result; refusing a partial join")

    escalate = CLOSED_FORM["margin"](logits) < thr
    n_esc = int(escalate.sum())
    t0 = logits.argmax(-1).astype(int)
    api = np.array([name_to_id.get(api_pred[int(i)] or "", -1) for i in index])
    casc = np.where(escalate, api, t0)

    n_lab = len(names)
    gold_names = [names[int(g)] for g in gold_i]
    ref = {}
    for tag, arm in (("tier0", t0), ("cascade", casc)):
        r = score(gold_names, [names[int(j)] if j >= 0 else None for j in arm], labels=names)
        if abs(fast_macro_f1(gold_i, arm, n_lab) - r.macro_f1) > 1e-12:
            raise SystemExit(f"fast scorer disagrees on {tag}")
        ref[tag] = r.macro_f1
    delta = ref["cascade"] - ref["tier0"]
    bs = paired_bootstrap(len(gold_i), lambda i: fast_macro_f1(gold_i[i], t0[i], n_lab),
                          lambda i: fast_macro_f1(gold_i[i], casc[i], n_lab),
                          n_resamples=a.n_resamples, seed=bootstrap_seed)

    t0_ok, api_ok = (t0[escalate] == gold_i[escalate]), (api[escalate] == gold_i[escalate])
    b, c = int((api_ok & ~t0_ok).sum()), int((~api_ok & t0_ok).sum())
    p_mc = mcnemar_exact(b, c)
    print(f"escalated {n_esc}/{len(gold_i)}; tier0 {ref['tier0']:.6f}, cascade {ref['cascade']:.6f}")
    print(bs.render("cascade - Tier 0"))
    print(f"McNemar on escalated rows: {b}/{c}, p = {p_mc:.4f}")
    verdict = ("the cascade beats Tier 0 alone at the served operating point"
               if bs.excludes_zero and delta > 0 else
               "the cascade does NOT beat Tier 0 alone at the served operating point: "
               "the paired interval includes 0")
    a.out_json.write_text(json.dumps({
        "what": "served-config escalation check (§3bk artefact); DESCRIPTIVE, not E6",
        "cost_usd": 0.0, "is_e6_rebuild": False, "in_sample": True,
        "in_sample_reason": "§3bc: the 4.056% escalation RATE was selected on test_3000; "
                            "the threshold VALUE is dev_2000-calibrated (hard rule 1).",
        "seeds": 1, "artefact": prov["artefact"], "precision": prov["precision"], "isa": prov["isa"],
        "threshold": thr, "threshold_file": str(a.threshold_file), "escalation_rule": "margin < threshold",
        "n_rows": int(len(gold_i)), "n_escalated": n_esc, "escalation_rate": n_esc / len(gold_i),
        "macro_f1": ref, "delta": delta, "bootstrap_seed": bootstrap_seed, "bootstrap": bs.__dict__,
        "mcnemar_escalated_rows": {
            "api_right_tier0_wrong": b, "tier0_right_api_wrong": c, "net": b - c,
            "p_exact_two_sided": p_mc, "tier0_accuracy": float(t0_ok.mean()),
            "api_accuracy": float(api_ok.mean()), "metric": "accuracy on escalated rows, NOT macro-F1"},
        "verdict": verdict,
    }, indent=2) + "\n")
    print(f"wrote {a.out_json}")
    return 0


# ---------------------------------------------------------------------------------
# Extra metrics (precision, recall, PR-AUC, ECE) and the reliability diagram
# ---------------------------------------------------------------------------------


def cmd_extra_metrics(a) -> int:
    npz = np.load(a.logits, allow_pickle=True)
    prov = json.loads(str(npz["provenance"]))
    names: list[str] = json.loads(Path("configs/labels.json").read_text())["labels"]
    logits, gold = npz["test_3000_logits"], npz["test_3000_labels"].astype(int)
    if len(gold) != 3000:
        raise SystemExit(f"expected 3000 test rows, got {len(gold)}")
    m = extra_metrics(logits, gold, names, n_bins=15)
    m = {"what": ("Additional metrics for the published FP32 model on test_3000, computed "
                  f"{a.date} from the same scoring run as the published macro-F1. Single seed."),
         "artefact": prov["artefact"], "precision": prov["precision"], "isa": prov["isa"],
         "manifest": prov["manifest"], "manifest_sha256": prov["manifest_sha256"],
         "transformers_version": __import__("transformers").__version__,
         "averaging": "over the classes present in test_3000 gold (100), as macro-F1",
         "ece_definition": "15 equal-width bins on the top-1 softmax probability",
         "pr_auc_definition": "average precision per class, one-vs-rest on the softmax, then the mean",
         **m}
    a.out.write_text(json.dumps(m, indent=2) + "\n")
    print(f"macro P {m['macro_precision']:.4f} R {m['macro_recall']:.4f}; weighted P "
          f"{m['weighted_precision']:.4f} R {m['weighted_recall']:.4f}; PR-AUC {m['macro_pr_auc_ovr']:.4f}; "
          f"ECE {m['ece']:.4f}; macro-F1 check {m['macro_f1_check']:.10f}")
    print(f"wrote {a.out}")
    if a.figure:
        reliability_figure(m, a.figure)
    return 0


def reliability_figure(m: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = [b for b in m["reliability_bins"] if b["count"]]
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888", label="perfect calibration")
    ax.plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins],
            marker="o", color="#3d6b4f", label="FP32 encoder")
    for b in bins:
        ax.annotate(str(b["count"]), (b["mean_confidence"], b["accuracy"]),
                    textcoords="offset points", xytext=(4, -10), fontsize=7, color="#555555")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean top-1 probability in bin")
    ax.set_ylabel("accuracy in bin")
    ax.set_title(f"Reliability on test_3000 (ECE {m['ece']:.4f}, 15 bins)", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------------
# Throughput and power benchmark (Mac)
# ---------------------------------------------------------------------------------


def measure_power(seconds: int = 20) -> float:
    """Mean SoC package power (CPU+GPU+ANE) in watts from `powermetrics` (needs sudo).
    This is not wall power: RAM, SSD, PSU losses and fans are excluded."""
    if shutil.which("powermetrics") is None:
        raise RuntimeError("powermetrics not found; power is required for the cost model")
    proc = subprocess.run(["sudo", "-n", "powermetrics", "--samplers", "cpu_power",
                           "-i", "1000", "-n", str(seconds)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"powermetrics failed (it needs sudo): {proc.stderr[:300]}")
    watts = [float(line.split(":")[1].strip().split()[0]) / 1000.0
             for line in proc.stdout.splitlines() if "Combined Power" in line and "mW" in line]
    if not watts:
        raise RuntimeError("powermetrics produced no 'Combined Power' samples")
    return statistics.mean(watts)


def cmd_bench(a) -> int:
    from src.service import import_onnxruntime
    from transformers import AutoTokenizer

    out = a.out or Path(f"results/bench_{a.tier}_{a.onnx_dir.name}_run{a.run}.json")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}; use a new --run index")
    ds = load_ledgar()
    man = load_manifest("test_3000", DEFAULT_MANIFEST_DIR)
    verify_manifest(man, ds, DEFAULT_MANIFEST_DIR)
    texts = list(get_split(ds, man.split).select(man.indices[:a.n])["text"])

    ort = import_onnxruntime()
    tok = AutoTokenizer.from_pretrained(str(a.onnx_dir))
    sess = ort.InferenceSession(str(next(a.onnx_dir.glob("*.onnx"))), providers=["CPUExecutionProvider"])
    inputs = {i.name for i in sess.get_inputs()}

    def run(rows):
        lat, t0 = [], time.perf_counter()
        for i in range(0, len(rows), a.batch_size):
            chunk = rows[i:i + a.batch_size]
            enc = tok(chunk, truncation=True, max_length=a.max_length, padding=True, return_tensors="np")
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in inputs}
            t1 = time.perf_counter()
            sess.run(None, feed)
            lat.extend([(time.perf_counter() - t1) * 1000.0 / len(chunk)] * len(chunk))
        return lat, time.perf_counter() - t0

    run(texts[:a.warmup])
    idle = load_w = marginal = joules = None
    if not a.skip_power:
        idle = measure_power(20)
    lat, wall = run(texts)
    rps = len(texts) / wall
    if not a.skip_power:
        import threading
        stop = threading.Event()

        def spin():
            while not stop.is_set():
                run(texts[:64])

        threading.Thread(target=spin, daemon=True).start()
        load_w = measure_power(20)
        stop.set()
        marginal = load_w - idle
        joules = marginal / rps
    lat.sort()
    res = {"tier": a.tier, "artefact": str(a.onnx_dir), "n_requests": len(texts),
           "batch_size": a.batch_size, "wall_seconds": wall, "throughput_rps": rps,
           "p50_latency_ms": lat[len(lat) // 2], "p95_latency_ms": lat[int(0.95 * len(lat))],
           "p99_latency_ms": lat[int(0.99 * len(lat))], "idle_soc_watts": idle,
           "load_soc_watts": load_w, "marginal_soc_watts": marginal, "joules_per_request": joules,
           "power_scope": "soc_package_cpu_gpu_ane_excludes_ram_ssd_psu_fans", "run_index": a.run,
           "complete_for_e6": joules is not None}
    out.write_text(json.dumps(res, indent=2))
    print(f"{rps:.2f} req/s, p50 {res['p50_latency_ms']:.1f} ms; wrote {out}")
    return 0


# ---------------------------------------------------------------------------------
# Out-of-domain probe against a running service
# ---------------------------------------------------------------------------------

OOD_PROBES = {
    "credit-risk model card": "This model estimates credit risk for retail borrowers. Inputs include income, utilisation and delinquency history. Performance is monitored quarterly and the model is recalibrated when the population stability index exceeds the agreed tolerance.",
    "credit-risk methodology": "Expected loss is decomposed into probability of default, loss given default and exposure at default. Each component is estimated separately and the resulting provision is reviewed by the model risk function.",
    "credit-risk governance": "The methodology is documented, independently validated and subject to annual review. Material changes require approval before deployment into the production scoring environment.",
    "software architecture": "The service is deployed as a stateless container behind a load balancer. Requests are authenticated at the edge and routed to the nearest healthy replica, with retries handled by the client library.",
    "ML abstract": "We propose a transformer architecture that attends over spectral features, achieving a 3.2 point improvement on the benchmark while reducing inference latency by forty percent.",
    "data policy prose": "Access to production data is restricted to named individuals and reviewed on a quarterly basis. All access is logged and retained for eighteen months.",
    "weather report": "Scattered thunderstorms are expected across the region this afternoon, with rainfall totals of 20 to 40 millimetres and gusts reaching 60 kilometres per hour.",
    "medical note": "The patient reports intermittent chest discomfort on exertion, relieved by rest. ECG shows no acute ST changes. Troponin is within normal limits.",
    "restaurant review": "The pasta was overcooked and the sauce lacked seasoning, though the service was attentive and the room pleasant enough for a weekday lunch.",
    "cake recipe": "Please preheat the oven to 180 degrees Celsius and bake the cake for 35 minutes until golden brown.",
    "football report": "United equalised in the 78th minute through a deflected free kick, and the visitors held on for a point despite finishing with ten men.",
    "poem": "I wandered lonely as a cloud that floats on high o'er vales and hills, when all at once I saw a crowd, a host of golden daffodils.",
    "news lede": "The central bank raised its benchmark rate by twenty-five basis points on Thursday, citing persistent inflation in services and a tight labour market.",
    "python docstring": "Returns a list of integers parsed from the input string, raising ValueError if any token cannot be converted.",
    "travel blurb": "The old town is best explored on foot in the early morning, before the cruise passengers arrive and the narrow lanes fill up.",
    "job ad": "We are looking for a backend engineer with strong Python and distributed systems experience to join a small team building data infrastructure.",
    "cooking method": "Dice the onions finely and sweat them in olive oil over a low heat for about ten minutes until translucent but not coloured.",
    "physics": "The observed redshift implies a recession velocity proportional to distance, consistent with uniform expansion at the measured Hubble parameter.",
    "history": "The treaty was signed in the spring of that year, ending three decades of intermittent conflict and redrawing the frontier along the river.",
    "product copy": "Lightweight, water resistant and packs down to the size of a paperback. Ideal for commuting or weekend trips.",
}
OOD_CONTROL = ("governing-law clause (in-domain control)",
               "This Agreement shall be governed by and construed in accordance with the laws "
               "of the State of New York.")


def cmd_ood(a) -> int:
    """Send 20 hand-written non-contract paragraphs to a running service and count how
    many come back without the needs_review flag. Probes, not a sample."""
    def classify(text):
        body = json.dumps({"text": text}).encode()
        for _ in range(8):
            req = urllib.request.Request(a.base_url + "/classify", data=body,
                                         headers={"Content-Type": "application/json"})
            try:
                return json.loads(urllib.request.urlopen(req, timeout=120).read())
            except urllib.error.HTTPError as e:
                if e.code != 503:
                    raise
                urllib.request.urlopen(a.base_url + "/health?wait_for_canary=20", timeout=60).read()
        raise SystemExit("service still warming after 8 attempts")

    rows = []
    for name, text in OOD_PROBES.items():
        d = classify(text)
        rows.append({"input": name, "label": d["label"], "top1": d["top_3"][0]["score"],
                     "margin": d["margin"], "flagged": d["needs_review"]})
    rows.sort(key=lambda r: -r["margin"])
    un = [r for r in rows if not r["flagged"]]
    cd = classify(OOD_CONTROL[1])
    control = {"input": OOD_CONTROL[0], "label": cd["label"], "top1": cd["top_3"][0]["score"],
               "margin": cd["margin"], "flagged": cd["needs_review"]}
    for r in rows:
        print(f"{r['input']:<24}{r['label']:<22}{r['top1'] * 100:>6.1f}%{r['margin']:>9.4f}  "
              f"{'' if r['flagged'] else 'not flagged'}")
    print(f"{len(un)}/{len(rows)} answered without a flag; control margin {control['margin']:.4f}")
    if a.write:
        (R / "ood_probe.json").write_text(json.dumps({
            "_what": ("PREREGISTRATION 3bs. Twenty hand-written non-contract paragraphs sent "
                      "to the served artefact. PROBES, NOT A SAMPLE: these rates characterise "
                      "these twenty inputs and nothing wider."),
            "_regenerate": "python scripts/evaluate.py ood <base_url> --write",
            "base_url": a.base_url, "n_probes": len(rows), "n_unflagged": len(un),
            "labels_when_unflagged": dict(collections.Counter(r["label"] for r in un)),
            "worst_case": rows[0], "in_domain_reference": control, "rows": rows,
        }, indent=2) + "\n")
    return 0


# ---------------------------------------------------------------------------------
# Report inputs, figures and demo facts
# ---------------------------------------------------------------------------------


def report_inputs() -> None:
    """Write stage1_scored_test3000.json, cost_per_1k.json and isa_matrix.json. The first
    needs results/stage1_results.json and the FP32 test logits, which are not in git."""
    names = json.loads(Path("configs/labels.json").read_text())["labels"]
    npz = np.load(R / "test_logits_fp32_local_ce10ep_seed1.npz", allow_pickle=True)
    idx, gold_i = npz["test_3000_indices"], npz["test_3000_labels"].astype(int)
    gold = [names[int(g)] for g in gold_i]
    raw = json.loads((R / "stage1_results.json").read_text())["models"]
    out = {}
    for m, blob in raw.items():
        rows, preds, fails = blob["rows"], [], 0
        for i in idx:
            body = rows.get(str(int(i)))
            try:
                preds.append(parse_response(body.get("text", "")).label)
            except (ParseFailure, AttributeError):
                preds.append(None)
                fails += 1
        r = score(gold, preds, labels=names)
        out[m] = {"macro_f1": r.macro_f1, "accuracy": r.accuracy, "n": len(preds), "parse_failures": fails}
    (R / "stage1_scored_test3000.json").write_text(json.dumps({
        "what": "Stage 1 zero-shot API answers scored on ALL 3000 test_3000 rows",
        "source": "results/stage1_results.json + results/test_logits_fp32_local_ce10ep_seed1.npz",
        "scorer": "src.eval.metrics.score", "classes_averaged": 100,
        "note": ("NOT the same scope as §4's E8 entry, which scores the FIRST 1000 rows "
                 "over the 97 classes present there. The two must not be compared."),
        "models": out}, indent=2) + "\n")

    ledger = [json.loads(x) for x in (R / "spend_ledger.jsonl").read_text().splitlines() if x.strip()]
    api = {}
    for row in ledger:
        # The cancelled stage1 batch is a $0 row with a comma-joined model; skip it.
        if (row["run_id"].startswith("stage1_") and row["kind"] == "actual" and row["n_requests"]
                and row["cost_usd"] > 0 and "," not in row["model"]):
            api[row["model"]] = {
                "usd_per_1k": row["cost_usd"] / row["n_requests"] * 1000,
                "cost_usd": row["cost_usd"], "n_requests": row["n_requests"],
                "cache_read_input_tokens": row["cache_read_input_tokens"],
                "cache_creation_input_tokens": row["cache_creation_input_tokens"],
                "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
                "batch_id": row["batch_id"]}
    local = local_usd_per_request(precision="fp32")
    (R / "cost_per_1k.json").write_text(json.dumps({
        "what": "USD per 1,000 clauses",
        "source": ("API: results/spend_ledger.jsonl, stage1_* rows, kind=actual. "
                   "Local: configs/costs.yaml via src.serve.pricing (§3bl)."),
        "api_is_batch_with_caching": True,
        "local_tier0_fp32": {"usd_per_1k": local.usd * 1000, "basis": local.basis,
                             "tariff_is_assumed": local.tariff_is_assumed, "is_estimate": local.is_estimate},
        "api": api}, indent=2) + "\n")
    # isa_matrix.json mixes measured files with figures recorded during deployment
    # (Kaggle and Cloud Run canaries). It is committed and not regenerated here.
    print("wrote stage1_scored_test3000.json and cost_per_1k.json")


def report_figures() -> None:
    """Redraw the five figures in REPORT.md from the committed results JSON."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    local_c, api_a, api_b, bad, muted = "#3d6b4f", "#8c6d3f", "#b4642c", "#a33b26", "#6b6b6b"
    load = lambda name: json.loads((R / name).read_text())  # noqa: E731
    cost, isa = load("cost_per_1k.json"), load("isa_matrix.json")
    api_scores = load("stage1_scored_test3000.json")["models"]
    t0 = load("fp32_local_onnx_ce10ep_seed1.json")["metrics"]
    esc = load("served_config_escalation.json")

    items = [("Tier 0 local\nFP32 encoder", cost["local_tier0_fp32"]["usd_per_1k"], local_c),
             ("Sonnet 5\nbatch + caching", cost["api"][SONNET]["usd_per_1k"], api_b),
             ("Haiku 4.5\nbatch, cannot cache", cost["api"][HAIKU]["usd_per_1k"], api_a)]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.barh(range(3), [v for _, v, _ in items], color=[c for *_, c in items], height=.52)
    ax.set_yticks(range(3), [n for n, *_ in items])
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_xlabel("USD per 1,000 clauses (log scale)")
    fig.savefig(FIG / "cost_per_1k.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    mf = isa["test_3000_macro_f1"]["rows"]
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    w = .34
    ax.bar([i - w / 2 for i in range(len(mf))], [r["fp32"] for r in mf], w, color=local_c, label="FP32")
    ax.bar([i + w / 2 for i in range(len(mf))], [r["int8"] for r in mf], w, color=bad, label="INT8")
    ax.set_xticks(range(len(mf)), ["macOS arm64", "Linux x86 Xeon\nno AVX-512 VNNI"])
    ax.set_ylabel("macro-F1, test_3000")
    ax.legend(frameon=False)
    fig.savefig(FIG / "int8_vs_fp32_by_isa.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    pts = [("Tier 0 encoder (FP32)", cost["local_tier0_fp32"]["usd_per_1k"], t0["macro_f1"], local_c),
           ("Sonnet 5 zero-shot", cost["api"][SONNET]["usd_per_1k"], api_scores[SONNET]["macro_f1"], api_b),
           ("Haiku 4.5 zero-shot", cost["api"][HAIKU]["usd_per_1k"], api_scores[HAIKU]["macro_f1"], api_a)]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for name, c, f, col in pts:
        ax.scatter([c], [f], s=95, color=col)
        ax.annotate(f"{name}\n{f:.4f}", (c, f), textcoords="offset points", xytext=(10, 0), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("USD per 1,000 clauses (log scale)")
    ax.set_ylabel("macro-F1, test_3000")
    fig.savefig(FIG / "accuracy_vs_cost.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    bs = esc["bootstrap"]
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    ax.axvline(0, color=muted, lw=1, ls="--")
    ax.plot([bs["lo"], bs["hi"]], [0, 0], color=local_c, lw=3)
    ax.scatter([esc["delta"]], [0], s=85, color=local_c)
    ax.set_yticks([])
    ax.set_xlabel("cascade minus Tier 0 alone, macro-F1 (95% CI, paired bootstrap)")
    fig.savefig(FIG / "escalation_effect.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    m = esc["mcnemar_escalated_rows"]
    bars = [("Tier 0, all rows", t0["accuracy"]), ("Tier 0, flagged rows", m["tier0_accuracy"]),
            ("Sonnet 5, flagged rows", m["api_accuracy"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.bar(range(3), [v for _, v in bars], .5, color=["#b8c4bc", local_c, api_b])
    ax.set_xticks(range(3), [n for n, _ in bars])
    ax.set_ylabel("accuracy")
    fig.savefig(FIG / "escalated_rows.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote docs/figures/*.png")


def cmd_report(a) -> int:
    if a.inputs:
        report_inputs()
    if a.figures:
        report_figures()
    if not (a.inputs or a.figures):
        print("nothing to do: pass --inputs and/or --figures")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("export")
    p.add_argument("--fp32-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    for name in ("score", "dev-logits"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", type=Path, required=True)
        p.add_argument("--precision", required=True, choices=("int8", "fp32"))
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--manifest", default="test_3000" if name == "score" else "dev_2000")
        p.add_argument("--max-length", type=int, default=512)
        p.add_argument("--batch-size", type=int, default=1)
        p.add_argument("--out", type=Path, default=None)
        if name == "score":
            p.add_argument("--save-logits", type=Path, default=None)

    p = sub.add_parser("calibrate")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--precision", required=True, choices=("fp32", "int8"))
    p.add_argument("--signal", default="margin")
    p.add_argument("--target-escalation", type=float, required=True)
    p.add_argument("--logits", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--write", action="store_true", help="overwrite the threshold file")

    p = sub.add_parser("signals")
    p.add_argument("--npz", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--prefix", default="e5_sweep_fp32")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--targets", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])

    p = sub.add_parser("escalation")
    p.add_argument("--logits", type=Path, default=R / "test_logits_fp32_local_ce10ep_seed1.npz")
    p.add_argument("--threshold-file", type=Path, default=Path("configs/router_threshold_fp32.json"))
    p.add_argument("--stage1", type=Path, default=R / "stage1_results.json")
    p.add_argument("--out-json", type=Path, default=R / "served_config_escalation.json")
    p.add_argument("--n-resamples", type=int, default=10_000)

    p = sub.add_parser("extra-metrics")
    p.add_argument("--logits", type=Path, default=R / "test_logits_fp32_local_ce10ep_seed1.npz")
    p.add_argument("--out", type=Path, default=R / "tier0_extra_metrics.json")
    p.add_argument("--figure", type=Path, default=FIG / "reliability_fp32.png")
    p.add_argument("--date", default=time.strftime("%Y-%m-%d"))

    p = sub.add_parser("bench")
    p.add_argument("--onnx-dir", type=Path, required=True)
    p.add_argument("--tier", default="tier0_encoder_onnx_fp32")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--skip-power", action="store_true")
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--out", type=Path, default=None)

    p = sub.add_parser("ood")
    p.add_argument("base_url", nargs="?", default="http://127.0.0.1:8000")
    p.add_argument("--write", action="store_true")

    p = sub.add_parser("report")
    p.add_argument("--inputs", action="store_true")
    p.add_argument("--figures", action="store_true")

    a = ap.parse_args(argv)
    return {"export": cmd_export, "score": cmd_score, "dev-logits": cmd_dev_logits, "calibrate": cmd_calibrate,
            "signals": cmd_signals, "escalation": cmd_escalation, "extra-metrics": cmd_extra_metrics,
            "bench": cmd_bench, "ood": cmd_ood, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
