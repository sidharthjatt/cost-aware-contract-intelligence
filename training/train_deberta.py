"""Tier 0 training on Kaggle: fine-tune microsoft/deberta-v3-base on LEDGAR (100 classes),
then export to ONNX FP32 and quantise to INT8 (arm64 config).

This produced the published Tier 0 results: E1 (3 epochs, 3 seeds) and E1b (10 epochs,
3 seeds). The served model is E1b seed 1, exported to ONNX FP32.

How to run on Kaggle
--------------------
Notebook settings: Accelerator = GPU T4 x2 (the script pins one GPU), Internet = on.

1. In a first cell, install the pinned toolchain, then restart the kernel. pip cannot
   replace a package the running kernel has already imported, so the restart matters.

     !pip install "transformers==4.57.6" "optimum[onnxruntime]==2.1.0" "optimum-onnx==0.1.0" \
         "onnx==1.22.0" "onnxruntime==1.29.0" "datasets>=2.19" sentencepiece protobuf scikit-learn

2. Optional smoke check (about 90 seconds): set SMOKE_TEST=1 in the environment, or set
   SMOKE = True below, and run this file. It exports an untrained model to ONNX,
   quantises it and runs one forward pass, then stops.

3. Set RUN_ARM below to one of the ARMS keys and run this file in a second cell. A
   10-epoch seed takes longer than one Kaggle session, so each seed runs as two commits
   (budget then resume); attach the previous commit's output as a notebook input.

Outputs in /kaggle/working: tier0_<tag>_seed<N>.json, logits .npz files, fp32_* weights
and int8_* ONNX directories.

Exporting the served FP32 ONNX on the Mac
-----------------------------------------
The FP32 ONNX is not kept by this script. It was exported locally from the fp32_* weights
with `scripts/evaluate.py export`, using these pins installed as an overlay
(pip install --no-deps --target <dir> ...) so the repo environment is not changed:

    transformers==4.57.6  optimum==2.1.0  optimum-onnx==0.1.0  onnx==1.22.0  onnxruntime==1.29.0
    huggingface-hub==0.36.2  tokenizers==0.22.2

Re-exporting E1's weights with these pins reproduced the earlier served file byte for byte
(sha256 4363c460...f301).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # pin one GPU before torch is imported

SMOKE = os.environ.get("SMOKE_TEST") == "1"


def smoke_test() -> bool:
    """Untrained DeBERTa -> ONNX export -> INT8 quantisation -> one forward pass."""
    import pathlib
    import shutil
    import tempfile
    import traceback

    import numpy as np
    import onnxruntime as ort
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    work = pathlib.Path(tempfile.mkdtemp(prefix="t0smoke_"))
    try:
        name = "microsoft/deberta-v3-base"
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=100)
        fp32, onnx_dir, int8_dir = work / "fp32", work / "onnx", work / "int8"
        model.save_pretrained(str(fp32)); tok.save_pretrained(str(fp32))
        ORTModelForSequenceClassification.from_pretrained(str(fp32), export=True).save_pretrained(str(onnx_dir))
        ORTQuantizer.from_pretrained(str(onnx_dir)).quantize(
            save_dir=str(int8_dir),
            quantization_config=AutoQuantizationConfig.arm64(is_static=False, per_channel=True))
        q = sorted(int8_dir.glob("*.onnx"))
        fp32_mb = sum(g.stat().st_size for g in onnx_dir.glob("*.onnx")) / 1e6
        int8_mb = sum(g.stat().st_size for g in q) / 1e6
        assert q and int8_mb < 0.6 * fp32_mb, "quantiser did not produce a smaller INT8 graph"
        sess = ort.InferenceSession(str(q[0]), providers=["CPUExecutionProvider"])
        wanted = {i.name for i in sess.get_inputs()}
        enc = tok(["This Agreement shall be governed by the laws of New York."] * 4,
                  truncation=True, max_length=512, padding=True, return_tensors="np")
        logits = sess.run(None, {k: v.astype(np.int64) for k, v in enc.items() if k in wanted})[0]
        assert logits.shape == (4, 100) and np.isfinite(logits).all() and logits.std() > 1e-6
        print(f"smoke test passed: fp32 {fp32_mb:.0f} MB, int8 {int8_mb:.0f} MB, logits {logits.shape}")
        return True
    except Exception:
        traceback.print_exc()
        print("smoke test failed: do not start training")
        return False
    finally:
        shutil.rmtree(work, ignore_errors=True)


if SMOKE:
    raise SystemExit(0 if smoke_test() else 1)

import inspect

def _params(o):
    t = o.__init__ if inspect.isclass(o) else o
    return set(inspect.signature(t).parameters) | set(getattr(o, "__dataclass_fields__", {}))

def _accepts_var_kwargs(o):
    t = o.__init__ if inspect.isclass(o) else o
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in inspect.signature(t).parameters.values())

def _require(cls, kwargs, label):
    if _accepts_var_kwargs(cls):
        print(f"  Preflight: {label} takes **kwargs, so its arguments cannot be checked ({len(kwargs)} unchecked)")
        return
    missing = [k for k in kwargs if k not in _params(cls)]
    if missing:
        raise RuntimeError(f"{label} does not accept {missing}. Available: "
                           f"{sorted(n for n in _params(cls) if not n.startswith('_'))}")
    print(f"  Preflight: {label} accepts all {len(kwargs)} kwargs")

import os, json, gc, hashlib, random, shutil, threading, time
from pathlib import Path
from collections import Counter
import numpy as np, torch
from torch import nn
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, TrainerCallback,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

import transformers as _tf
print(f"versions: transformers {_tf.__version__}")
_v = tuple(int(x) for x in _tf.__version__.split(".")[:2] if x.isdigit())
if not ((4, 36) <= _v < (4, 58)):
    raise RuntimeError(
        f"transformers {_tf.__version__} is outside optimum-onnx's supported range "
        f"(>=4.36,<4.58). Run cell 1 and restart the kernel. The preflight once "
        f"passed with versions that were never checked; this check stops that "
        f"from happening again.")
print("  Preflight: transformers version is inside optimum-onnx's supported range")

RUN_ARM = None

ARMS = {
    "e1b_commit1": {
        "mode": "e1b", "seeds": [1], "budget": 17815, "resume": 0,
        "desc": "E1b seed 1, steps 1-17,815 (epochs 1-5). Ran 2026-09-10."},
    "e1b_commit2": {
        "mode": "e1b", "seeds": [1], "budget": None, "resume": 17815,
        "desc": "E1b seed 1, steps 17,815-35,630 (epochs 6-10). Ran 2026-09-11 on "
                "pre-pin code under onnxruntime 1.30.0. Fully confirmed by the log."},

    "e1b_s2_c1": {
        "mode": "e1b", "seeds": [2], "budget": 17815, "resume": 0,
        "desc": "E1b seed 2, steps 1-17,815 (epochs 1-5). Attach no notebook input."},
    "e1b_s2_c2": {
        "mode": "e1b", "seeds": [2], "budget": None, "resume": 17815,
        "desc": "E1b seed 2, steps 17,815-35,630 (epochs 6-10). Attach only seed 2's "
                "commit-1 output."},
    "e1b_s3_c1": {
        "mode": "e1b", "seeds": [3], "budget": 17815, "resume": 0,
        "desc": "E1b seed 3, steps 1-17,815 (epochs 1-5). Attach no notebook input."},
    "e1b_s3_c2": {
        "mode": "e1b", "seeds": [3], "budget": None, "resume": 17815,
        "desc": "E1b seed 3, steps 17,815-35,630 (epochs 6-10). Attach only seed 3's "
                "commit-1 output."},

    "host_baseline": {
        "mode": "host_baseline", "seeds": [1], "budget": None, "resume": 0,
        "desc": "E1's own 3-epoch config on this host (3ak step 1). Ran 2026-09-10 "
                "under onnxruntime 1.29.0."},
}

_PINNED_TOOLCHAIN = {
    "onnxruntime": "1.29.0",
    "optimum": "2.1.0",
    "optimum-onnx": "0.1.0",
    "onnx": "1.22.0",
    "transformers": "4.57.6",
}
import importlib.metadata as _md_pf
_drift = {}
for _pkg, _want in _PINNED_TOOLCHAIN.items():
    try:
        _got = _md_pf.version(_pkg)
    except Exception:
        _got = None
    if _got != _want:
        _drift[_pkg] = (_want, _got)
if _drift:
    raise RuntimeError(
        "The quantiser toolchain does not match the pins, so the run will not start.\n"
        + "\n".join(f"    {p}: expected {w}, found {g}" for p, (w, g) in _drift.items())
        + "\n\nThe pins did not take, almost always because the kernel was not "
          "restarted after cell 1.\nINT8 artefacts produced by different toolchains are "
          "not comparable, and the E1b gate is exactly such a comparison (3ar/3as). "
          "Re-run cell 1 and restart the kernel.")
print("  Preflight: quantiser toolchain matches the host baseline: "
      + ", ".join(f"{p} {v}" for p, v in _PINNED_TOOLCHAIN.items()))

if RUN_ARM is None:
    raise RuntimeError(
        "RUN_ARM is None, so no arm is selected.\n"
        "The script stops here rather than running whichever budget/resume pair happens "
        "to be in the file. A stale arm does not look like an error: it looks like a "
        "healthy run that retrains work already done (E1b commit 1's values were left "
        "here after commit 2 was armed elsewhere, and a blind re-upload would have "
        "silently repeated epochs 1-5 for ~4h).\n"
        f"Set RUN_ARM to one of: {sorted(ARMS)}\n"
        + "\n".join(f"    {k}: seeds={v['seeds']} budget={v['budget']} "
                     f"resume_at_least={v['resume']}: {v['desc']}"
                     for k, v in sorted(ARMS.items())))
if RUN_ARM not in ARMS:
    raise RuntimeError(f"RUN_ARM={RUN_ARM!r} is not a known arm; expected one of "
                       f"{sorted(ARMS)}")
_ARM = ARMS[RUN_ARM]
print(f"  Preflight: RUN_ARM={RUN_ARM!r} seeds={_ARM['seeds']} "
      f"budget={_ARM['budget']} resume_at_least={_ARM['resume']}: {_ARM['desc']}")
print("Preflight: checking signatures before anything expensive")
_require(TrainingArguments, ["output_dir","seed","num_train_epochs","learning_rate",
    "per_device_train_batch_size","per_device_eval_batch_size","eval_strategy",
    "save_strategy","load_best_model_at_end","metric_for_best_model","greater_is_better",
    "save_total_limit","fp16","report_to","logging_steps","dataloader_num_workers"],
    "TrainingArguments")
_require(Trainer, ["model","args","train_dataset","eval_dataset","data_collator",
                   "compute_metrics"], "Trainer")
_require(DataCollatorWithPadding, ["tokenizer"], "DataCollatorWithPadding")
from optimum.onnxruntime.configuration import AutoQuantizationConfig as _AQC
from optimum.onnxruntime import ORTQuantizer as _ORTQ
assert hasattr(_AQC, "arm64"), "AutoQuantizationConfig.arm64 missing in this optimum"
_require(_AQC.arm64, ["is_static","per_channel"], "AutoQuantizationConfig.arm64")
_require(_ORTQ.quantize, ["save_dir","quantization_config"], "ORTQuantizer.quantize")
import torch as _torch
N_VISIBLE_GPUS = _torch.cuda.device_count()
print(f"  Preflight: visible GPUs={N_VISIBLE_GPUS} "
      f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
assert _torch.cuda.is_available(), "no GPU found; set Accelerator to GPU"
assert N_VISIBLE_GPUS == 1, (
    f"{N_VISIBLE_GPUS} GPUs visible. CUDA_VISIBLE_DEVICES must pin exactly one before "
    f"torch is imported. E1/E2/E3 are registered at 1 visible GPU (PREREGISTRATION 3t); "
    f"with {N_VISIBLE_GPUS} the effective batch is multiplied by {N_VISIBLE_GPUS} and "
    f"Trainer wraps the model in DataParallel, both silently.")
print("Preflight passed\n")
TRAIN_ENV = None

WORK = Path("/kaggle/working"); WORK.mkdir(exist_ok=True)
MODEL = "microsoft/deberta-v3-base"
SEEDS = [1, 2, 3]
LOSS_ARM = "ce"
MAX_LENGTH = 512
EPOCHS, LR, BS = 3, 2e-5, 16

E1B = True

HOST_BASELINE = False

assert not (E1B and HOST_BASELINE), (
    "E1B and HOST_BASELINE are different experiments and must not run in the same commit: "
    "they would share a RUN_TAG namespace decision and the second would overwrite the first")

_want_mode = ARMS[RUN_ARM]["mode"]
_have_mode = ("e1b" if E1B else "host_baseline" if HOST_BASELINE else "plain")
if _have_mode != _want_mode:
    raise RuntimeError(
        f"RUN_ARM={RUN_ARM!r} declares mode {_want_mode!r}, but the flags say "
        f"{_have_mode!r} (E1B={E1B}, HOST_BASELINE={HOST_BASELINE}). Stopping: the arm "
        f"and the flags select different experiments, and whichever ran would be named "
        f"by the other.")

RUN_TAG = LOSS_ARM
if E1B:
    EPOCHS, RUN_TAG, SEEDS = 10, f"{LOSS_ARM}10ep", list(ARMS[RUN_ARM]["seeds"])
    print(f"E1b mode: EPOCHS={EPOCHS}, RUN_TAG={RUN_TAG!r}, SEEDS={SEEDS}. "
          f"Seed 1 is a gate, not a result (results need at least 3 seeds)")
    print("The gate is on INT8 (PREREGISTRATION 3ar), and this host cannot compute it: "
          "E1 seed 1 read INT8 macro-F1 0.0037 here against FP32 0.7636 on a non-VNNI "
          "Xeon. The INT8 figure below is only E3's diagnostic. Download fp32_"
          f"{RUN_TAG}_1/ and score it on arm64 (3as steps 3-6) before the gate is read.")
if HOST_BASELINE:
    EPOCHS, RUN_TAG, SEEDS = 3, f"{LOSS_ARM}_hostB", list(ARMS[RUN_ARM]["seeds"])
    print(f"Host baseline mode: EPOCHS={EPOCHS}, RUN_TAG={RUN_TAG!r}, SEEDS={SEEDS}. "
          f"E1's config on this host. n=1 (one seed), no variance estimate; it is a host-effect "
          f"measurement (3ak step 1), not a replacement for E1.")
assert (RUN_TAG == LOSS_ARM) or E1B or HOST_BASELINE, (
    "RUN_TAG may only diverge from LOSS_ARM under E1B or HOST_BASELINE")
REGISTERED_EFFECTIVE_BATCH = 16
GA = 1
assert BS * GA * N_VISIBLE_GPUS == REGISTERED_EFFECTIVE_BATCH, (
    f"effective batch is BS {BS} x GA {GA} x n_gpu {N_VISIBLE_GPUS} = "
    f"{BS * GA * N_VISIBLE_GPUS}, but E1/E2/E3 are registered at "
    f"{REGISTERED_EFFECTIVE_BATCH} in PREREGISTRATION 3t. Changing it is an amendment, "
    f"not a tuning decision.")
print(f"  effective train batch = BS {BS} x GA {GA} x n_gpu {N_VISIBLE_GPUS} = "
      f"{BS * GA * N_VISIBLE_GPUS}, matching the registered {REGISTERED_EFFECTIVE_BATCH}")
HOLDOUT_SHA12 = "97eebc04d0c7"
TEST3000_SHA12 = "e719c1109069"
DEV2000_SHA12 = "77d3341979f2"

SELECTION_SPLITS = {"train_holdout_3000", "train"}
THRESHOLD_SPLITS = {"dev_2000", "validation", "dev"}
REPORTING_SPLITS = {"test_3000", "test_stratified_764", "test"}
def assert_threshold_split(name):
    """Thresholds are calibrated on the dev split only; src/data.py enforces the same rule."""
    if name in REPORTING_SPLITS: raise RuntimeError(f"{name!r} is a reporting split; it cannot be used here")
    if name in SELECTION_SPLITS: raise RuntimeError(f"{name!r} is a selection split; it cannot be used here")
    if name not in THRESHOLD_SPLITS: raise RuntimeError(f"unknown threshold split {name!r}")
    return name

def assert_selection_split(name):
    if name in REPORTING_SPLITS: raise RuntimeError(f"{name!r} is a reporting split; it cannot be used here")
    if name in THRESHOLD_SPLITS: raise RuntimeError(f"{name!r} is for threshold calibration only")
    if name not in SELECTION_SPLITS: raise RuntimeError(f"unknown selection split {name!r}")
    return name
assert_selection_split("train_holdout_3000")

def hash_texts(ts):
    h = hashlib.sha256()
    for t in ts:
        b = t.encode(); h.update(f"{len(b)}\n".encode()); h.update(b)
    return h.hexdigest()

def stratified(labels, n, seed):
    by = {}
    for i, l in enumerate(labels): by.setdefault(int(l), []).append(i)
    q = {c: len(r) * n / len(labels) for c, r in by.items()}
    a = {c: int(v) for c, v in q.items()}
    for c in sorted(q, key=lambda c: (-(q[c] - a[c]), c))[: n - sum(a.values())]: a[c] += 1
    rng = np.random.default_rng(seed); out = []
    for c in sorted(by):
        if a[c]: out += [by[c][i] for i in rng.choice(len(by[c]), a[c], replace=False)]
    return sorted(out)

ds = load_dataset("coastalcph/lex_glue", "ledgar")
assert len(ds["train"]) == 60000 and len(ds["validation"]) == 10000 and len(ds["test"]) == 10000, \
    "split sizes changed; the chronological 60k/10k/10k split must stay as it is"
NAMES = list(ds["train"].features["label"].names); assert len(NAMES) == 100
hold = stratified(list(ds["train"]["label"]), 3000, 20260907)
sha = hash_texts(list(ds["train"].select(hold)["text"]))
assert sha.startswith(HOLDOUT_SHA12), f"holdout sha {sha[:12]} != {HOLDOUT_SHA12}"
print(f"train_holdout_3000 verified {sha[:16]}…")

holdset = set(hold)
fit_idx = [i for i in range(len(ds["train"])) if i not in holdset]
tok = AutoTokenizer.from_pretrained(MODEL)

def prep(split, idx):
    sub = ds[split].select(idx)
    enc = tok(list(sub["text"]), truncation=True, max_length=MAX_LENGTH)
    enc["labels"] = [int(x) for x in sub["label"]]
    return [dict(zip(enc, v)) for v in zip(*enc.values())]

TEST_IDX = stratified(list(ds["test"]["label"]), 3000, 20260907)
_tsha = hash_texts(list(ds["test"].select(TEST_IDX)["text"]))
assert _tsha.startswith(TEST3000_SHA12), f"test_3000 sha {_tsha[:12]} != {TEST3000_SHA12}"
print(f"test_3000 verified {_tsha[:16]}… ({len(TEST_IDX)} rows, "
      f"range {min(TEST_IDX)}..{max(TEST_IDX)})")

assert_threshold_split("dev_2000")
DEV_IDX = stratified(list(ds["validation"]["label"]), 2000, 20260907)
_dsha = hash_texts(list(ds["validation"].select(DEV_IDX)["text"]))
assert _dsha.startswith(DEV2000_SHA12), (
    f"dev_2000 sha {_dsha[:12]} != {DEV2000_SHA12}. The calibration set does not match "
    f"the committed manifest, so any threshold calibrated on it would be uncomparable "
    f"to everything else in the report. Stop here; do not work around this.")
print(f"dev_2000 verified {_dsha[:16]}… ({len(DEV_IDX)} rows, "
      f"range {min(DEV_IDX)}..{max(DEV_IDX)})")
_dev_labels = np.array([int(ds["validation"][i]["label"]) for i in DEV_IDX])
DEV_ABSENT = sorted(set(range(100)) - set(_dev_labels.tolist()))
print(f"  dev_2000 covers {100 - len(DEV_ABSENT)}/100 classes; absent: "
      f"{[NAMES[c] for c in DEV_ABSENT]}. Any macro-F1 on dev is an average over "
      f"{100 - len(DEV_ABSENT)} classes, not 100. State this wherever it appears.")

train_ds, sel_ds = prep("train", fit_idx), prep("train", hold)
dev_ds = prep("validation", DEV_IDX)
test_ds = prep("test", list(range(len(ds["test"]))))
print(f"fit {len(train_ds):,} | select {len(sel_ds):,} | dev {len(dev_ds):,} | "
      f"test {len(test_ds):,}")

def weights(arm):
    if arm == "ce": return None
    cnt = Counter(int(ds["train"][i]["label"]) for i in fit_idx)
    f = np.array([max(1, cnt.get(c, 0)) for c in range(100)], float)
    w = {"inv_freq": 1/f, "sqrt_inv_freq": 1/np.sqrt(f),
         "effective_number": (1-0.999)/(1-np.power(0.999, f))}[arm]
    return w / w.mean()

def _macro_report(y, pred, labels=None, allow_absent=False):
    """Macro-F1 over an explicit label set; raises rather than silently deflating the score."""
    y = list(y); pred = list(pred)
    average_over = sorted(set(y)) if labels is None else list(labels)
    gold_set = set(y)
    absent = [c for c in average_over if c not in gold_set]
    if absent and not allow_absent:
        raise ValueError(
            f"{len(absent)} of {len(average_over)} classes to average over have no gold "
            f"examples ({absent[:5]}). Each scores 0.0 and deflates macro-F1. Pass "
            "allow_absent=True deliberately, or labels=None to average over gold's classes.")
    per = f1_score(y, pred, labels=average_over, average=None, zero_division=0)
    return {"macro_f1": float(sum(per) / len(per)),
            "accuracy": float(np.mean(np.asarray(pred) == np.asarray(y))),
            "n": len(y),
            "classes_in_gold": len(gold_set),
            "classes_predicted": len(set(pred)),
            "classes_averaged": len(average_over),
            "absent_classes": absent,
            "per_class_f1": {str(c): float(f) for c, f in zip(average_over, per)}}

def metrics(p):
    y, pr = p.label_ids, p.predictions.argmax(-1)
    return _macro_report(y, pr)

def macro_full(y, pred): return _macro_report(y, pred)

def macro(y, pred): return _macro_report(y, pred)["macro_f1"]

def onnx_predict(model_dir, texts, max_length, batch=1):
    """Run an ONNX graph. E1's accept rule attaches to the INT8 one, not to FP32."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(next(Path(model_dir).glob("*.onnx"))),
                                providers=["CPUExecutionProvider"])
    names_in = {i.name for i in sess.get_inputs()}
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i+batch], truncation=True, max_length=max_length,
                  padding=True, return_tensors="np")
        feed = {k: v.astype(np.int64) for k, v in enc.items() if k in names_in}
        out.append(sess.run(None, feed)[0])
        if i % 500 == 0: print(f"    onnx {i}/{len(texts)}", flush=True)
    return np.concatenate(out, 0)

def train_env():
    """Record the training host. E1 recorded none of this, which was a gap."""
    import platform
    e = {"python": platform.python_version(), "platform": platform.platform(),
         "torch": _torch.__version__,
         "cuda_runtime": _torch.version.cuda,
         "cudnn": _torch.backends.cudnn.version(),
         "gpu_name": None, "gpu_capability": None, "gpu_count": _torch.cuda.device_count(),
         "driver": None,
         "tf32_matmul": bool(_torch.backends.cuda.matmul.allow_tf32),
         "tf32_cudnn": bool(_torch.backends.cudnn.allow_tf32),
         "cudnn_benchmark": bool(_torch.backends.cudnn.benchmark),
         "cudnn_deterministic": bool(_torch.backends.cudnn.deterministic),
         "bf16_supported": bool(_torch.cuda.is_bf16_supported())
                           if _torch.cuda.is_available() else None,
         "transformers": _tf.__version__}
    if _torch.cuda.is_available():
        e["gpu_name"] = _torch.cuda.get_device_name(0)
        e["gpu_capability"] = ".".join(str(x) for x in _torch.cuda.get_device_capability(0))
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=15)
        if r.returncode == 0:
            e["driver"] = r.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    import importlib
    import importlib.metadata as _md

    def _version_of(name):
        try:
            return _md.version(name)
        except Exception:
            pass
        try:
            mod = importlib.import_module(name)
        except Exception:
            return None
        v = getattr(mod, "__version__", None)
        if v is not None:
            return v
        try:
            return importlib.import_module(f"{name}.version").__version__
        except Exception:
            return None

    for k in ("numpy", "datasets", "tokenizers", "optimum", "optimum-onnx",
              "onnxruntime", "onnx"):
        e[k] = _version_of(k)
    e["quantiser_versions_complete"] = all(
        e[k] is not None for k in ("onnxruntime", "optimum", "optimum-onnx", "onnx"))
    print("  Train env: " + " | ".join(
        f"{k}={e[k]}" for k in ("gpu_name", "gpu_capability", "torch", "cuda_runtime",
                                "cudnn", "driver", "tf32_matmul")))
    return e

def onnx_env():
    """Record the environment the INT8 kernel runs in, not just its config."""
    import onnxruntime as ort
    flags = ""
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError as e:
        flags = f"__unreadable__ {e}"
    if flags.startswith("__unreadable__"):
        fset, model = None, None
    else:
        fline = next((l for l in flags.splitlines() if l.startswith("flags")), "")
        fset = set(fline.split(":", 1)[-1].split())
        model = next((l.split(":", 1)[1].strip() for l in flags.splitlines()
                      if l.startswith("model name")), None)
    def has(f):
        return None if fset is None else (f in fset)
    env = {"onnxruntime_version": ort.__version__,
           "available_providers": ort.get_available_providers(),
           "avx512_vnni": has("avx512_vnni"), "avx512f": has("avx512f"),
           "avx2": has("avx2"), "cpuinfo_readable": fset is not None,
           "model_name": model}
    print(f"  ONNX env: ort {env['onnxruntime_version']} providers={env['available_providers']}")
    print(f"  ONNX env: cpu={env['model_name']!r} avx512_vnni={env['avx512_vnni']} "
          f"avx512f={env['avx512f']} avx2={env['avx2']}")
    return env

_HB = {"phase": "cell-2 start", "step": None, "total": None,
       "t0": time.time(), "t_train": None}

def _heartbeat_loop(interval_s=120):
    while True:
        time.sleep(interval_s)
        el = (time.time() - _HB["t0"]) / 60
        st, tot, t_tr = _HB["step"], _HB["total"], _HB["t_train"]
        line = f"[heartbeat {el:7.1f} min] phase={_HB['phase']} step={st}/{tot}"
        if st and t_tr and st > 0:
            rate = st / (time.time() - t_tr)
            line += f" | {rate:.3f} it/s"
            if tot:
                line += f" | {(tot - st) / rate / 60:.0f} min to step {tot}"
        print(line, flush=True)

threading.Thread(target=_heartbeat_loop, daemon=True, name="heartbeat").start()
print("[heartbeat] thread started; prints every 2 min regardless of Trainer state",
      flush=True)

class FlushingLog(TrainerCallback):
    """Trainer's own log path writes through tqdm to stderr; this repeats it on stdout."""
    def on_train_begin(self, args, state, control, **kw):
        _HB["phase"] = "training"; _HB["total"] = int(state.max_steps)
        _HB["t_train"] = time.time(); _HB["step"] = int(state.global_step)
        print(f"[train] begin at step {state.global_step} of {state.max_steps}", flush=True)
    def on_step_end(self, args, state, control, **kw):
        _HB["step"] = int(state.global_step)
    def on_log(self, args, state, control, logs=None, **kw):
        print(f"[log step {state.global_step}] {logs}", flush=True)
    def on_evaluate(self, args, state, control, metrics=None, **kw):
        print(f"[eval step {state.global_step}] {metrics}", flush=True)
    def on_save(self, args, state, control, **kw):
        print(f"[save] checkpoint at step {state.global_step}", flush=True)

RUN_STEP_BUDGET = ARMS[RUN_ARM]["budget"]
RESUME_FROM_STEP_AT_LEAST = ARMS[RUN_ARM]["resume"]
print(f"Arm {RUN_ARM!r}: RUN_STEP_BUDGET={RUN_STEP_BUDGET} "
      f"RESUME_FROM_STEP_AT_LEAST={RESUME_FROM_STEP_AT_LEAST}")
_IN_NB = Path("/kaggle/input/notebooks")
class CommitStepBudget(TrainerCallback):
    """Stop after RUN_STEP_BUDGET steps in this commit, saving at the stop point."""
    used = 0

    def on_step_end(self, args, state, control, **kw):
        CommitStepBudget.used += 1
        if CommitStepBudget.used >= RUN_STEP_BUDGET:
            control.should_save = True
            control.should_training_stop = True
        return control

    @classmethod
    def exhausted(cls): return cls.used >= RUN_STEP_BUDGET

_RESTORE_GLOBS = ["ck_*", "fp32_*", "int8_*", "onnx_*",
                  "tier0_*_seed*.json", "logits_*_seed*.npz", "int8_logits_*_seed*.npz"]
_attached = sorted(d for d in _IN_NB.glob("*/*") if d.is_dir()) if _IN_NB.exists() else []
print("\nRestore")
print(f"attached notebook inputs: {[str(d) for d in _attached] or 'none'}")
_sources = [d for d in _attached if any(any(d.glob(g)) for g in _RESTORE_GLOBS)]
if len(_sources) > 1:
    raise RuntimeError(
        f"{len(_sources)} attached notebook inputs contain Tier 0 artefacts: "
        f"{[str(d) for d in _sources]}. Which is current is ambiguous, and guessing "
        f"could resurrect a superseded result. Detach all but the newest.")
if _sources:
    src = _sources[0]; print(f"restoring from {src}")
    _restored = []
    for g in _RESTORE_GLOBS:
        for item in sorted(src.glob(g)):
            dst = WORK / item.name
            if dst.exists():
                print(f"    {item.name}: already present, not overwritten"); continue
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, dst)
            _restored.append(item.name)
    print(f"restored {len(_restored)}: {_restored}")
elif _attached:
    raise RuntimeError(
        f"A notebook input is attached but contains no Tier 0 artefacts "
        f"{_RESTORE_GLOBS}. Not starting fresh: that would look the same as a "
        f"working carry-forward until every seed has been recomputed.\n"
        f"Attached: {[str(d) for d in _attached]}\n"
        f"Contents: { {str(d): sorted(x.name for x in d.iterdir())[:20] for d in _attached} }")
else:
    print("no notebook input attached -> first commit for this arm, starting fresh.")
print(f"completion markers present: "
      f"{sorted(f.name for f in WORK.glob('tier0_*_seed*.json')) or 'none'}")
print("Restore done\n")

TRAIN_ENV = train_env()
_T_START = time.time()
_BUDGET_STOPPED: dict = {}
for seed in SEEDS:
    _t_seed = time.time()
    done = WORK / f"tier0_{RUN_TAG}_seed{seed}.json"
    if done.exists():
        if "e3_discriminator" in json.loads(done.read_text()):
            print(f"seed {seed}: complete with discriminator, skipping"); continue
        print(f"seed {seed}: complete but from before the discriminator; re-entering to score the "
              f"three E3 arms. Training is skipped (fp32 exists); nothing is retrained.")
        done.unlink()
    ckpt_dir = WORK / f"ck_{RUN_TAG}_{seed}"
    fp32 = WORK / f"fp32_{RUN_TAG}_{seed}"
    skip_training = fp32.exists()
    resume = (not skip_training) and ckpt_dir.exists() and any(ckpt_dir.glob("checkpoint-*"))
    print(f"\nSeed {seed} ("
          f"{'fp32 exists, skipping training' if skip_training else ('resuming' if resume else 'fresh')})")
    if RESUME_FROM_STEP_AT_LEAST and not (resume or skip_training):
        raise RuntimeError(
            f"seed {seed}: this arm ({RUN_ARM}) resumes from step "
            f"{RESUME_FROM_STEP_AT_LEAST}, but no checkpoint was found in {ckpt_dir}. "
            f"The restore did not carry the previous commit's checkpoint. Check that "
            f"the right notebook input is attached (this seed's commit-1 output, and only "
            f"that one). Stopping rather than silently retraining from scratch.")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    w = weights(LOSS_ARM)
    wt = None if w is None else torch.tensor(w, dtype=torch.float32)
    if w is not None:
        print(f"  class weights: min {w.min():.3f} max {w.max():.3f} ratio {w.max()/w.min():.1f}x")

    class WT(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            lb = inputs.pop("labels"); out = model(**inputs)
            loss = nn.CrossEntropyLoss(
                weight=None if wt is None else wt.to(out.logits.device))(out.logits, lb)
            return (loss, out) if return_outputs else loss

    src_model = str(fp32) if skip_training else MODEL
    model = AutoModelForSequenceClassification.from_pretrained(
        src_model, num_labels=100, id2label=dict(enumerate(NAMES)),
        label2id={n: i for i, n in enumerate(NAMES)})

    tr = WT(model=model,
        args=TrainingArguments(output_dir=str(ckpt_dir), seed=seed,
            num_train_epochs=EPOCHS, learning_rate=LR,
            per_device_train_batch_size=BS, per_device_eval_batch_size=BS*2,
            eval_strategy="epoch", save_strategy="epoch",
            load_best_model_at_end=True, metric_for_best_model="macro_f1",
            greater_is_better=True, save_total_limit=2, fp16=True,
            report_to=[], logging_steps=200, dataloader_num_workers=2),
        train_dataset=train_ds, eval_dataset=sel_ds,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    tr.add_callback(FlushingLog())

    if RUN_STEP_BUDGET is not None:
        tr.add_callback(CommitStepBudget())

    if not skip_training:
        _HB["phase"] = f"seed {seed}: trainer.train() entered"
        tr.train(resume_from_checkpoint=resume)
        _reached = tr.state.global_step
        if RESUME_FROM_STEP_AT_LEAST and _reached <= RESUME_FROM_STEP_AT_LEAST:
            raise RuntimeError(
                f"seed {seed}: resumed at or below the previous commit's reported step "
                f"({_reached} <= {RESUME_FROM_STEP_AT_LEAST}). The chain is not advancing, "
                f"which looks the same as a healthy resume in the logs. Stopping "
                f"rather than writing an artefact that looks trained.")
        if RUN_STEP_BUDGET is not None and CommitStepBudget.exhausted():
            _BUDGET_STOPPED.update(seed=seed, step=_reached)
            print(f"\nCommit step budget used up at global_step {_reached}")
            print(f"  checkpoint written at this step (should_save is set alongside")
            print(f"  should_training_stop, and transformers 4.57.6 runs")
            print(f"  _maybe_log_save_evaluate after on_step_end and before the break).")
            print(f"  Next commit: RESUME_FROM_STEP_AT_LEAST = {_reached}, "
                  f"RUN_STEP_BUDGET = None,")
            print(f"  attach this commit's output as a notebook input, and re-run.")
            print(f"  EPOCHS stays {EPOCHS}; it drives the LR schedule and must not change.")
            _HB["phase"] = f"seed {seed}: budget exhausted at {_reached}, stopping cleanly"
            break
        tr.save_model(str(fp32)); tok.save_pretrained(str(fp32))
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    sel = tr.predict(sel_ds); tst = tr.predict(test_ds); dev = tr.predict(dev_ds)
    np.savez_compressed(WORK / f"logits_{RUN_TAG}_seed{seed}.npz",
                        train_env=json.dumps(TRAIN_ENV),
                        sel_logits=sel.predictions, sel_labels=sel.label_ids,
                        test_logits=tst.predictions, test_labels=tst.label_ids,
                        test_3000_indices=np.array(TEST_IDX),
                        dev_logits=dev.predictions, dev_labels=dev.label_ids,
                        dev_2000_indices=np.array(DEV_IDX),
                        dev_absent_classes=np.array(DEV_ABSENT))
    del tr, model; gc.collect(); torch.cuda.empty_cache()

    onnx_dir, int8_dir = WORK / f"onnx_{RUN_TAG}_{seed}", WORK / f"int8_{RUN_TAG}_{seed}"
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    if not onnx_dir.exists():
        print("  exporting ONNX FP32…")
        ORTModelForSequenceClassification.from_pretrained(str(fp32), export=True
            ).save_pretrained(str(onnx_dir))
        tok.save_pretrained(str(onnx_dir))
    if not int8_dir.exists():
        print("  quantising INT8…")
        ORTQuantizer.from_pretrained(str(onnx_dir)).quantize(save_dir=str(int8_dir),
            quantization_config=AutoQuantizationConfig.arm64(is_static=False, per_channel=True))
        tok.save_pretrained(str(int8_dir))

    y3 = np.array([int(ds["test"][i]["label"]) for i in TEST_IDX])
    fp32_test3000 = tst.predictions[TEST_IDX].argmax(-1)

    env = onnx_env()
    print("  evaluating ONNX-FP32 on test_3000 (discriminator arm 2 of 3)…")
    onnx_fp32_logits = onnx_predict(onnx_dir, [ds["test"][i]["text"] for i in TEST_IDX],
                                    MAX_LENGTH)
    onnx_fp32_test3000 = onnx_fp32_logits.argmax(-1)
    print("  evaluating INT8 on test_3000…")
    int8_logits = onnx_predict(int8_dir, [ds["test"][i]["text"] for i in TEST_IDX], MAX_LENGTH)
    dev_int8_logits = onnx_predict(int8_dir,
                                   [ds["validation"][i]["text"] for i in DEV_IDX], MAX_LENGTH)
    int8_test3000 = int8_logits.argmax(-1)
    shutil.rmtree(onnx_dir, ignore_errors=True)
    np.savez_compressed(WORK / f"int8_logits_{RUN_TAG}_seed{seed}.npz",
                        train_env=json.dumps(TRAIN_ENV),
                        test_3000_logits=int8_logits, test_3000_indices=np.array(TEST_IDX),
                        onnx_fp32_test_3000_logits=onnx_fp32_logits,
                        dev_2000_logits=dev_int8_logits,
                        dev_2000_indices=np.array(DEV_IDX),
                        dev_absent_classes=np.array(DEV_ABSENT))

    out = {"model": MODEL, "loss_arm": LOSS_ARM, "run_tag": RUN_TAG, "experiment": "E1b" if E1B else "E1",
           "seed_wall_clock_s": round(time.time() - _t_seed, 1),
           "run_wall_clock_s": round(time.time() - _T_START, 1),
           "seed": seed, "max_length": MAX_LENGTH,
           "epochs": EPOCHS, "lr": LR, "selection_split": "train_holdout_3000",
           "test_manifest": "test_3000", "test_manifest_sha256": _tsha,
           "selection": metrics(sel),
           "scorer": ("_macro_report, a port of src.evaluation.score (PREREGISTRATION 3ay); "
                      "averages over gold's classes and refuses absent-class deflation"),
           "test_3000_fp32": macro_full(y3, fp32_test3000),
           "test_3000_int8": macro_full(y3, int8_test3000),
           "test_3000_onnx_fp32": macro_full(y3, onnx_fp32_test3000),
           "train_env": TRAIN_ENV,
           "e3_discriminator": {
               "torch_fp32_vs_onnx_fp32_argmax_agree":
                   float((fp32_test3000 == onnx_fp32_test3000).mean()),
               "onnx_fp32_vs_int8_argmax_agree":
                   float((onnx_fp32_test3000 == int8_test3000).mean()),
               "onnx_env": env},
           "test_full10k_fp32": metrics(tst),
           "int8_dir": int8_dir.name}
    out["e3_int8_minus_fp32_macro_f1"] = (out["test_3000_int8"]["macro_f1"]
                                          - out["test_3000_fp32"]["macro_f1"])
    done.write_text(json.dumps(out, indent=2))
    _seed_h = (time.time() - _t_seed) / 3600
    _expect = "~8.1-8.6h (E1b, 10 epochs)" if E1B else "~2.4h (3 epochs, measured 3ba)"
    print(f"  seed {seed} wall clock: {_seed_h:.2f}h  (expected {_expect}; a seed that "
          f"approaches the 9h cap must be split with RUN_STEP_BUDGET, not left to time out)")
    print(json.dumps({k: out[k] for k in
          ("selection", "test_3000_fp32", "test_3000_int8", "e3_int8_minus_fp32_macro_f1")},
          indent=2))
    gc.collect(); torch.cuda.empty_cache()

if _BUDGET_STOPPED:
    print(f"\nCommit complete (bounded): seed {_BUDGET_STOPPED['seed']} stopped at "
          f"step {_BUDGET_STOPPED['step']} of {EPOCHS * 3563}")
    print("  This is not a finished seed. No fp32 model was saved and no completion")
    print("  marker was written, so the next commit resumes rather than skipping.")
    print(f"  Next commit: RESUME_FROM_STEP_AT_LEAST = {_BUDGET_STOPPED['step']}, "
          f"RUN_STEP_BUDGET = None, attach this commit's output.")
    print("  Save & Run All (Commit) so this version's output is attachable.")
else:
    print("\nAll seeds done. Download /kaggle/working/*.json, *.npz and int8_* dirs")
