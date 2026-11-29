"""Tier 1 training on Kaggle: QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on LEDGAR.

The model is trained to generate the label string (not a classification head), and is
evaluated on test_3000 with exact label matching. This produced results/tier1_seed1.json
(experiment E4, macro-F1 0.7254, one seed). It missed its pre-registered bar of 0.7923,
so Tier 1 is not part of the served system. Seeds 2 and 3 were not run.

QLoRA here means: base weights loaded in 4-bit NF4 with bitsandbytes (CUDA only), LoRA
adapters (r=16, alpha=32) trained with TRL's SFTTrainer in fp16 on a T4.

How to run on Kaggle
--------------------
Notebook settings: Accelerator = GPU T4 x2 (the script pins one GPU), Internet = on.

1. In a first cell, install, then restart the kernel before running anything else. A
   mixed peft install (old module in memory, new files on disk) crashed an earlier run.

     !pip install --upgrade --force-reinstall --no-deps "peft==0.20.0"
     !pip install "trl==1.12.0" "datasets>=2.19" accelerate bitsandbytes sentencepiece scikit-learn

   transformers stays at Kaggle's preinstalled version (5.0.0 at the time of the run).

2. Optional smoke check (about 2 minutes): set RD_SMOKE=1 in the environment, or set
   SMOKE = True below. It loads the model in 4-bit, wraps it with LoRA, runs one training
   step on 10 rows and generates once, then stops.

3. Run this file in a second cell. It resumes: finished seeds are skipped and an
   interrupted seed restarts from its last checkpoint.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # pin one GPU before torch is imported

SMOKE = os.environ.get("RD_SMOKE") == "1"


def smoke_test() -> bool:
    """4-bit load -> LoRA wrap -> one training step -> generation."""
    import traceback

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer

        assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "need exactly one visible GPU"
        name = "Qwen/Qwen2.5-1.5B-Instruct"
        tok = AutoTokenizer.from_pretrained(name)
        tok.pad_token = tok.pad_token or tok.eos_token
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(name, device_map={"": 0}, quantization_config=quant,
                                                    dtype=torch.float16)
        base = prepare_model_for_kbit_training(base)
        lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                          "gate_proj", "up_proj", "down_proj"])
        rows = [{"text": tok.apply_chat_template(
                    [{"role": "system", "content": "Classify the clause."},
                     {"role": "user", "content": f"Provision number {i} concerning notices."}],
                    tokenize=False, add_generation_prompt=True) + "Notices" + tok.eos_token}
                for i in range(10)]
        seq = "max_length" if "max_length" in SFTConfig.__dataclass_fields__ else "max_seq_length"
        cfg = SFTConfig(output_dir="/kaggle/working/_smoke", seed=1, max_steps=1,
                        per_device_train_batch_size=2, learning_rate=2e-4, report_to=[],
                        save_strategy="no", gradient_checkpointing=True, fp16=True, bf16=False,
                        **{seq: 512})
        tok.padding_side = "right"
        tr = SFTTrainer(model=base, train_dataset=Dataset.from_list(rows), peft_config=lcfg, args=cfg)
        for p in tr.model.parameters():  # trainable params must be fp32 for the GradScaler
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
        out = tr.train()
        assert out.training_loss == out.training_loss, "loss is NaN"
        m = tr.model
        m.config.use_cache = True
        m.eval()
        tok.padding_side = "left"
        enc = tok([rows[0]["text"]], return_tensors="pt", padding=True).to(m.device)
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
        print(f"smoke test passed: loss {out.training_loss:.4f}, generated "
              f"{tok.decode(g[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)!r}")
        return True
    except Exception:
        traceback.print_exc()
        print("smoke test failed: do not start training")
        return False


if SMOKE:
    raise SystemExit(0 if smoke_test() else 1)

import inspect

def _params(obj):
    """Accepted parameter names, covering dataclasses and **kwargs-style classes."""
    target = obj.__init__ if inspect.isclass(obj) else obj
    names = set(inspect.signature(target).parameters)
    names |= set(getattr(obj, "__dataclass_fields__", {}))
    return names

def _resolve(cls, candidates, what):
    """Pick whichever alias this version actually accepts. Raise if none do."""
    have = _params(cls)
    for c in candidates:
        if c in have:
            print(f"  PREFLIGHT: {cls.__name__}.{what} -> {c!r}")
            return c
    raise RuntimeError(
        f"{cls.__name__} accepts none of {candidates} for {what}. Available "
        f"parameters: {sorted(n for n in have if not n.startswith('_'))}")

def _accepts_var_kwargs(obj):
    target = obj.__init__ if inspect.isclass(obj) else obj
    return any(p.kind is inspect.Parameter.VAR_KEYWORD
               for p in inspect.signature(target).parameters.values())

def _require(cls, kwargs, label):
    """Fail if a kwarg is not accepted. If the callable takes **kwargs, say so —"""
    if _accepts_var_kwargs(cls):
        print(f"  PREFLIGHT: {label} takes **kwargs — NOT VERIFIABLE by introspection "
              f"({len(kwargs)} kwargs unchecked)")
        return
    missing = [k for k in kwargs if k not in _params(cls)]
    if missing:
        raise RuntimeError(
            f"{label} does not accept {missing}. Available: "
            f"{sorted(n for n in _params(cls) if not n.startswith('_'))}")
    print(f"  PREFLIGHT: {label} accepts all {len(kwargs)} kwargs")

import os, json, gc, hashlib, random, re, shutil, threading, time, unicodedata
from pathlib import Path
import numpy as np, torch
from datasets import load_dataset, Dataset
from sklearn.metrics import f1_score
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer
from transformers import TrainerCallback
from trl import SFTConfig

WORK = Path("/kaggle/working"); WORK.mkdir(exist_ok=True)
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE_MAP = {"": 0}
SEEDS = [1, 2, 3]
MODEL_DTYPE = torch.float16
COMPUTE_DTYPE = torch.float16
USE_FP16, USE_BF16 = True, False

MAX_LEN, EPOCHS, LR, BS, GA = 2560, 1, 2e-4, 4, 4
RUN_STEP_BUDGET = 2000
RESUME_TOTAL_STEPS_AT_LEAST = 0

REGISTERED_EFFECTIVE_BATCH = 16
assert BS * GA == REGISTERED_EFFECTIVE_BATCH, (
    f"effective batch is {BS * GA}, but E4 is registered at "
    f"{REGISTERED_EFFECTIVE_BATCH} in PREREGISTRATION 3t. The documented OOM fallback is "
    f"BS 2 / GA 8, which preserves it; changing the product is an amendment.")
EVAL_BS = 8
MAX_NEW_TOKENS = 16
EVAL_N = 3000
HOLDOUT_SHA12, TEST3000_SHA12 = "97eebc04d0c7", "e719c1109069"
import transformers as _tf, trl as _trl, peft as _peft
_ACTUAL = {"transformers": _tf.__version__, "trl": _trl.__version__, "peft": _peft.__version__}
_EXACT = {"trl": "1.12.0", "peft": "0.20.0"}
_MIN = {"transformers": (4, 56, 2)}
print(f"versions: transformers {_ACTUAL['transformers']} | trl {_ACTUAL['trl']} | "
      f"peft {_ACTUAL['peft']}")
_bad = [f"{k}: expected {v}, running {_ACTUAL[k]}" for k, v in _EXACT.items()
        if _ACTUAL[k] != v]
for k, floor in _MIN.items():
    got = tuple(int(x) for x in _ACTUAL[k].split(".")[:3] if x.isdigit())
    if got < floor:
        _bad.append(f"{k}: need >= {'.'.join(map(str, floor))}, running {_ACTUAL[k]}")
if _bad:
    raise RuntimeError(
        "VERSION MISMATCH — the pins did not take. " + "; ".join(_bad) +
        ". Did you run CELL 1 and then RESTART THE KERNEL? pip cannot replace a "
        "package the kernel has already imported, and a half-replaced package is how "
        "the 'velora_config' crash happened. PREFLIGHT previously passed while running "
        "versions that were never introspected — this check exists so that cannot recur.")
print("  PREFLIGHT: versions match the pins")

import importlib.metadata as _md, pathlib as _pl

for _k, _mod in (("transformers", _tf), ("trl", _trl), ("peft", _peft)):
    _meta = _md.version(_k)
    if _meta != _mod.__version__:
        raise RuntimeError(
            f"MIXED INSTALL — {_k}: dist-info says {_meta}, imported module says "
            f"{_mod.__version__}. One of pip's writes did not complete, or the kernel "
            f"holds an older module than the metadata on disk. Restart the kernel; if "
            f"it persists, start a fresh session. Module file: {_mod.__file__}")
print(f"  PREFLIGHT: dist-info == __version__ for transformers, trl, peft")

_bnb_path = _pl.Path(_peft.__file__).parent / "tuners" / "lora" / "bnb.py"
if not _bnb_path.exists():
    raise RuntimeError(f"peft layout unexpected: {_bnb_path} missing — cannot verify "
                       "the mixed-install crash site. Do not proceed blind.")
_uses = "velora_config" in _bnb_path.read_text()
_has = "velora_config" in LoraConfig.__dataclass_fields__
if _uses != _has:
    raise RuntimeError(
        f"MIXED PEFT INSTALL — bnb.py references velora_config: {_uses}, but "
        f"LoraConfig defines it: {_has}. These come from different peft versions. This "
        f"is the exact AttributeError that killed two Kaggle sessions. Re-run CELL 1 "
        f"and RESTART THE KERNEL.")
print(f"  PREFLIGHT: peft crash site consistent (bnb.py uses velora_config={_uses}, "
      f"LoraConfig defines it={_has})")

print(f"  PREFLIGHT: peft.__file__ = {_peft.__file__}")
print("PREFLIGHT — validating every third-party signature before anything expensive")

SEQ_LEN_KW = _resolve(SFTConfig, ["max_length", "max_seq_length"], "sequence length")

_SFTCONFIG_KWARGS = ["output_dir","seed","num_train_epochs","learning_rate",
    "per_device_train_batch_size","gradient_accumulation_steps","fp16","bf16",
    "logging_steps","save_strategy","save_steps","save_total_limit","report_to",
    "gradient_checkpointing","disable_tqdm"]
_require(SFTConfig, _SFTCONFIG_KWARGS, "SFTConfig")
_require(SFTTrainer, ["model","train_dataset","peft_config","args"], "SFTTrainer")
_require(LoraConfig, ["r","lora_alpha","lora_dropout","bias","task_type",
    "target_modules"], "LoraConfig")
_require(BitsAndBytesConfig, ["load_in_4bit","bnb_4bit_quant_type",
    "bnb_4bit_compute_dtype","bnb_4bit_use_double_quant"], "BitsAndBytesConfig")
_require(AutoModelForCausalLM.from_pretrained, ["device_map","quantization_config"],
         "AutoModelForCausalLM.from_pretrained")

_f = SFTConfig.__dataclass_fields__
assert _f["packing"].default is False, (
    "SFTConfig.packing defaults True in this version — packing concatenates examples "
    "into fixed blocks, so the LABEL would no longer sit at the end of its own prompt.")
assert _f["dataset_text_field"].default == "text", (
    f"dataset_text_field default is {_f['dataset_text_field'].default!r}, not 'text'")
print(f"  PREFLIGHT: packing={_f['packing'].default}, "
      f"dataset_text_field={_f['dataset_text_field'].default!r}, "
      f"{SEQ_LEN_KW} default={_f[SEQ_LEN_KW].default} (we override it)")
_cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
_bf16_ok = torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False
_cfg_dtype = AutoConfig.from_pretrained(MODEL).dtype
print(f"  PREFLIGHT: devices visible={torch.cuda.device_count()} "
      f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})")
print(f"  PREFLIGHT: gpu={torch.cuda.get_device_name(0) if _cap else 'NONE'} "
      f"sm_{_cap[0]}{_cap[1]}" if _cap else "  PREFLIGHT: NO GPU")
print(f"  PREFLIGHT: model config dtype={_cfg_dtype} -> OVERRIDDEN with "
      f"MODEL_DTYPE={MODEL_DTYPE} | COMPUTE_DTYPE={COMPUTE_DTYPE} | "
      f"fp16={USE_FP16} bf16={USE_BF16} | bf16 supported here={_bf16_ok}")
assert torch.cuda.is_available(), "no GPU — set Accelerator to GPU"
assert torch.cuda.device_count() == 1, (
    f"{torch.cuda.device_count()} GPUs visible. CUDA_VISIBLE_DEVICES must pin exactly "
    f"one BEFORE torch is imported, or Trainer wraps the 4-bit model in DataParallel "
    f"(its guard only tests is_loaded_in_8bit) and doubles the effective batch to 32.")
assert MODEL_DTYPE == COMPUTE_DTYPE, (
    f"MODEL_DTYPE {MODEL_DTYPE} != COMPUTE_DTYPE {COMPUTE_DTYPE}; bnb dequantises into "
    f"the compute dtype and the mismatch shows up as silent numerical drift, not an error")
assert not USE_BF16, "bf16 is selected but T4 is sm_75 and has no bf16 support"
assert USE_FP16 != USE_BF16, "exactly one of fp16/bf16 must be set"
if USE_BF16 and not _bf16_ok:
    raise RuntimeError("bf16 requested on hardware that does not support it")
if MODEL_DTYPE is torch.bfloat16 and not _bf16_ok:
    raise RuntimeError(f"MODEL_DTYPE is bf16 but this GPU (sm_{_cap[0]}{_cap[1]}) "
                       f"cannot do bf16 — this is the dtype='auto' trap")
print("  PREFLIGHT: precision and device agree")
print("PREFLIGHT PASSED\n")

REPORTING = {"test_3000", "test_stratified_764", "test"}
THRESHOLD = {"dev_2000", "validation", "dev"}
def assert_selection_split(n):
    if n in REPORTING: raise RuntimeError(f"REFUSING: {n!r} is a REPORTING split")
    if n in THRESHOLD: raise RuntimeError(f"REFUSING: {n!r} is THRESHOLD-only")
    return n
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
assert len(ds["train"]) == 60000 and len(ds["test"]) == 10000, "split sizes drifted"
NAMES = list(ds["train"].features["label"].names); assert len(NAMES) == 100

hold = stratified(list(ds["train"]["label"]), 3000, 20260907)
assert hash_texts(list(ds["train"].select(hold)["text"])).startswith(HOLDOUT_SHA12)
print("train_holdout_3000 verified")
fit_idx = [i for i in range(60000) if i not in set(hold)]

EVAL_IDX = stratified(list(ds["test"]["label"]), EVAL_N, 20260907)
_sha = hash_texts(list(ds["test"].select(EVAL_IDX)["text"]))
assert _sha.startswith(TEST3000_SHA12), f"test_3000 sha {_sha[:12]} != {TEST3000_SHA12}"
print(f"test_3000 verified {_sha[:16]}… ({len(EVAL_IDX)} rows, "
      f"range {min(EVAL_IDX)}..{max(EVAL_IDX)})")

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = "right"

LABEL_BLOCK = "\n".join(f"- {n}" for n in NAMES)
SYS = ("You are a legal contract analyst. Classify the contract provision into exactly "
       f"one of these 100 clause types:\n\n{LABEL_BLOCK}\n\n"
       "Reply with the label only, copied character-for-character.")

def to_text(text, label=None):
    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": text}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return s + (label + tok.eos_token if label is not None else "")

train_txt = Dataset.from_dict({"text": [
    to_text(ds["train"][i]["text"], NAMES[int(ds["train"][i]["label"])]) for i in fit_idx]})
print(f"fit rows: {len(train_txt):,} | checking all of them against MAX_LEN={MAX_LEN}…")
_lens = []
for _s in range(0, len(train_txt), 2000):
    _lens += [len(x) for x in
              tok(train_txt["text"][_s:_s+2000], add_special_tokens=False)["input_ids"]]
_lens = np.array(_lens)
print(f"  train token length: mean {_lens.mean():.0f} p99 {np.percentile(_lens,99):.0f} "
      f"MAX {_lens.max()}  |  over MAX_LEN: {(_lens > MAX_LEN).sum()}")
assert (_lens > MAX_LEN).sum() == 0, (
    f"{(_lens > MAX_LEN).sum()} training examples exceed MAX_LEN={MAX_LEN}. The LABEL is "
    f"at the end of every example, so these would train on a prompt with no answer. "
    f"Raise MAX_LEN to at least {int(_lens.max())}.")

EDGE = " \t\r\n\"'`“”‘’*_.,;:!?()[]{}<>"
def _key(s): return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s).strip(EDGE)).casefold()
LOOKUP = {_key(n): n for n in NAMES}
def normalize(s): return LOOKUP.get(_key(s))

_IN_NB = Path("/kaggle/input/notebooks")
_RESTORE_GLOBS = ["t1_ck_*", "t1_adapter_*", "tier1_seed*.json",
                  "tier1_preds_seed*.json", "t1_progress_*.json"]
_attached = sorted(d for d in _IN_NB.glob("*/*") if d.is_dir()) if _IN_NB.exists() else []
print("\n=== RESTORE ===")
print(f"attached notebook inputs: {[str(d) for d in _attached] or 'NONE'}")

_sources = [d for d in _attached if any(any(d.glob(g)) for g in _RESTORE_GLOBS)]
if len(_sources) > 1:
    raise RuntimeError(
        f"{len(_sources)} attached notebook inputs contain Tier 1 artefacts: "
        f"{[str(d) for d in _sources]}. Which one is current is ambiguous, and guessing "
        f"could resume from an older checkpoint. Detach all but the newest.")

_restored = []
if _sources:
    src = _sources[0]
    print(f"restoring from {src}")
    for g in _RESTORE_GLOBS:
        for item in sorted(src.glob(g)):
            dst = WORK / item.name
            if dst.exists():
                print(f"    {item.name}: already in /kaggle/working, not overwritten")
                continue
            (shutil.copytree if item.is_dir() else shutil.copy2)(item, dst)
            _restored.append(item.name)
    print(f"restored {len(_restored)}: {_restored}")
elif _attached:
    raise RuntimeError(
        f"A notebook input is attached but contains no Tier 1 artefacts "
        f"{_RESTORE_GLOBS}. Refusing to start fresh, because that is indistinguishable "
        f"from a working resume until 13.4h have been spent.\n"
        f"Attached: {[str(d) for d in _attached]}\n"
        f"Contents: { {str(d): sorted(x.name for x in d.iterdir())[:20] for d in _attached} }")
else:
    if RESUME_TOTAL_STEPS_AT_LEAST > 0:
        raise RuntimeError(
            f"RESUME_TOTAL_STEPS_AT_LEAST is {RESUME_TOTAL_STEPS_AT_LEAST}, so this is "
            f"not the first commit — but NO notebook input is attached and there is "
            f"nothing to resume from. Attach this notebook's latest version: "
            f"File -> Add input -> Your Work -> Notebook.")
    print("no notebook input attached and RESUME_TOTAL_STEPS_AT_LEAST=0 -> first "
          "commit, starting fresh. Correct ONLY for the very first commit.")

def _progress():
    """Per-seed {seed: global_step} from the progress files, and their total."""
    out = {}
    for f in sorted(WORK.glob("t1_progress_*.json")):
        try:
            d = json.loads(f.read_text()); out[int(d["seed"])] = int(d["global_step"])
        except Exception as e:
            raise RuntimeError(f"progress file {f} is unreadable ({e!r}). It is the "
                               f"record the resume guard depends on; refusing to "
                               f"continue and treat a missing number as zero.")
    return out, sum(out.values())

_prog, _restored_total = _progress()
_ck = [int(c.name.split("-")[-1]) for d in WORK.glob("t1_ck_*")
       for c in d.glob("checkpoint-*") if c.name.split("-")[-1].isdigit()]
print(f"restored per-seed progress: {_prog or '{}'} | total {_restored_total} | "
      f"checkpoints present at steps {sorted(_ck) or 'none'}")
print(f"RESUME_TOTAL_STEPS_AT_LEAST: {RESUME_TOTAL_STEPS_AT_LEAST}")
if _restored_total < RESUME_TOTAL_STEPS_AT_LEAST:
    raise RuntimeError(
        f"Restored total is {_restored_total} steps, but the previous commit reported "
        f"{RESUME_TOTAL_STEPS_AT_LEAST}. The attached notebook input is STALE. Attach "
        f"this notebook's newest version. Without this check the run would resume from "
        f"{_restored_total} every commit and never finish, looking normal throughout.")
print("=== RESTORE OK ===\n")

_HB = {"phase": "cell-2 start", "step": None, "total": None,
       "t0": time.time(), "t_train": None}

def _heartbeat_loop(interval_s=120):
    """Print liveness from a DAEMON THREAD, not a Trainer callback."""
    while True:
        time.sleep(interval_s)
        el = (time.time() - _HB["t0"]) / 60
        st, tot, t_tr = _HB["step"], _HB["total"], _HB["t_train"]
        line = f"[heartbeat {el:7.1f} min] phase={_HB['phase']} step={st}/{tot}"
        if st and t_tr and st > 0:
            rate = st / (time.time() - t_tr)
            line += f" | {rate:.4f} it/s"
            if tot:
                line += f" | {(tot - st) / rate / 3600:.1f}h to step {tot}"
        print(line, flush=True)

threading.Thread(target=_heartbeat_loop, daemon=True, name="heartbeat").start()
print("[heartbeat] thread started; prints every 2 min regardless of Trainer state",
      flush=True)

class FlushingLog(TrainerCallback):
    """Re-emit Trainer's log dict on stdout WITH flush."""
    def on_train_begin(self, args, state, control, **kw):
        _HB["phase"] = "training"; _HB["total"] = int(state.max_steps)
        _HB["t_train"] = time.time(); _HB["step"] = int(state.global_step)
        print(f"[train] begin at step {state.global_step} of {state.max_steps}", flush=True)
    def on_step_end(self, args, state, control, **kw):
        _HB["step"] = int(state.global_step)
    def on_log(self, args, state, control, logs=None, **kw):
        print(f"[log step {state.global_step}] {logs}", flush=True)
    def on_save(self, args, state, control, **kw):
        print(f"[save] checkpoint at step {state.global_step}", flush=True)

class CommitStepBudget(TrainerCallback):
    """Stop after RUN_STEP_BUDGET steps IN THIS COMMIT, saving at the stop point."""
    used = 0

    def on_step_end(self, args, state, control, **kw):
        CommitStepBudget.used += 1
        if CommitStepBudget.used >= RUN_STEP_BUDGET:
            control.should_save = True
            control.should_training_stop = True
        return control

    @classmethod
    def exhausted(cls): return cls.used >= RUN_STEP_BUDGET

for seed in SEEDS:
    done = WORK / f"tier1_seed{seed}.json"
    if done.exists():
        print(f"seed {seed}: complete, skipping"); continue
    if CommitStepBudget.exhausted():
        print(f"seed {seed}: not started — this commit's step budget is spent")
        break
    ck = WORK / f"t1_ck_{seed}"; adapter = WORK / f"t1_adapter_{seed}"
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE, bnb_4bit_use_double_quant=True)

    if adapter.exists():
        print(f"\n=== seed {seed}: adapter exists, SKIPPING TRAINING, going to eval ===")
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(MODEL, device_map=DEVICE_MAP,
                                                    quantization_config=quant,
                                                    dtype=MODEL_DTYPE)
        model = PeftModel.from_pretrained(base, str(adapter))
    else:
        resume = ck.exists() and any(ck.glob("checkpoint-*"))
        print(f"\n=== seed {seed} ({'RESUMING' if resume else 'fresh'}) ===")
        _HB["phase"] = f"seed {seed}: 4-bit load"
        base = prepare_model_for_kbit_training(
            AutoModelForCausalLM.from_pretrained(MODEL, device_map=DEVICE_MAP,
                                                 quantization_config=quant,
                                                 dtype=MODEL_DTYPE))
        tok.padding_side = "right"
        assert tok.padding_side == "right", (
            "training requires RIGHT padding; left padding corrupts the loss on the "
            "first real token of every padded sequence")
        cfg_kw = dict(output_dir=str(ck), seed=seed, num_train_epochs=EPOCHS,
            learning_rate=LR, per_device_train_batch_size=BS,
            gradient_accumulation_steps=GA, logging_steps=20,
            disable_tqdm=True,
            save_strategy="steps", save_steps=200, save_total_limit=2,
            report_to=[], gradient_checkpointing=True,
            fp16=USE_FP16, bf16=USE_BF16)
        cfg_kw[SEQ_LEN_KW] = MAX_LEN
        _HB["phase"] = f"seed {seed}: SFTTrainer construction (tokenises {len(train_txt):,} rows)"
        trainer = SFTTrainer(model=base, train_dataset=train_txt,
            peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj","k_proj","v_proj","o_proj",
                                "gate_proj","up_proj","down_proj"]),
            args=SFTConfig(**cfg_kw))

        _recast = 0
        for _p in trainer.model.parameters():
            if _p.requires_grad and _p.dtype != torch.float32:
                _p.data = _p.data.to(torch.float32); _recast += 1
        _tdt = {str(_p.dtype) for _p in trainer.model.parameters() if _p.requires_grad}
        print(f"  trainable param dtypes after re-cast: {_tdt} ({_recast} tensors changed)")
        assert _tdt == {"torch.float32"}, (
            f"trainable params are {_tdt}, not fp32. fp16 AMP's GradScaler cannot unscale "
            f"anything but fp32; if this fires, TRL changed the cast at SFTTrainer "
            f"__init__ line ~1154 and the fix above no longer reaches it.")

        _start_step = 0
        if resume:
            _start_step = max(int(c.name.split("-")[-1]) for c in ck.glob("checkpoint-*")
                              if c.name.split("-")[-1].isdigit())
        trainer.add_callback(CommitStepBudget())
        trainer.add_callback(FlushingLog())
        _HB["phase"] = f"seed {seed}: trainer.train() entered"
        trainer.train(resume_from_checkpoint=resume)
        _end_step = trainer.state.global_step
        _total = int(trainer.state.max_steps)
        print(f"\n  seed {seed}: step {_start_step} -> {_end_step} of {_total}")

        _prev_for_seed = _prog.get(seed, 0)
        if not (_end_step > _start_step and _end_step > _prev_for_seed):
            raise RuntimeError(
                f"seed {seed} made NO PROGRESS: started {_start_step}, ended {_end_step}, "
                f"previous commit recorded {_prev_for_seed}. The chain has stalled. Do "
                f"not chain another commit onto this output — it would repeat this "
                f"commit forever while looking like a normal resume.")

        (WORK / f"t1_progress_{seed}.json").write_text(json.dumps(
            {"seed": seed, "global_step": _end_step, "total_steps": _total,
             "complete": _end_step >= _total}))

        if _end_step < _total:
            print("\n" + "=" * 70)
            print(f"STEP BUDGET REACHED — seed {seed} is at {_end_step}/{_total}, "
                  f"{_total - _end_step} steps remain (~{(_total-_end_step)/0.07/3600:.1f}h)")
            _, _new_total = _progress()
            print("This commit is FINISHED and its output is complete. To continue:")
            print(f"  1. set RESUME_TOTAL_STEPS_AT_LEAST = {_new_total}")
            print(f"  2. Save Version -> Save & Run All (Commit)")
            print(f"     Step 1 is also the real edit Kaggle needs: a +0 -0 diff is")
            print(f"     skipped with 'Ran in 0 seconds'.")
            print(f"     The attached notebook input tracks the LATEST version")
            print(f"     (measured 2026-09-08), so it does NOT need re-attaching —")
            print(f"     attach it once, on the second commit.")
            print("=" * 70)
            del trainer
            break

        trainer.model.save_pretrained(str(adapter)); tok.save_pretrained(str(adapter))
        shutil.rmtree(ck, ignore_errors=True)
        model = trainer.model
        del trainer

    model.config.use_cache = True
    if hasattr(model, "generation_config"): model.generation_config.use_cache = True
    model.eval()

    tok.padding_side = "left"
    assert tok.padding_side == "left", "batched generation requires left padding"
    preds, raws, trunc = [], [], 0

    def generate_chunk(texts):
        """Generate for one chunk. Returns list of decoded strings."""
        enc = tok([to_text(t) for t in texts], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_LEN).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        res = []
        for j in range(len(texts)):
            gen = out[j][enc["input_ids"].shape[1]:]
            res.append((gen, tok.decode(gen, skip_special_tokens=True).strip()))
        return res

    eval_bs = EVAL_BS
    s0 = 0
    while s0 < len(EVAL_IDX):
        texts = [ds["test"][i]["text"] for i in EVAL_IDX[s0:s0 + eval_bs]]
        try:
            got = generate_chunk(texts)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); gc.collect()
            if eval_bs == 1:
                raise RuntimeError("OOM at eval batch size 1 — cannot proceed")
            eval_bs = max(1, eval_bs // 2)
            print(f"  OOM -> halving eval batch to {eval_bs} and retrying", flush=True)
            continue
        for gen, txt in got:
            if len(gen) >= MAX_NEW_TOKENS and tok.eos_token_id not in gen.tolist():
                trunc += 1
            raws.append(txt); preds.append(normalize(txt))
        s0 += len(texts)
        if s0 % 480 < eval_bs: print(f"  eval {s0}/{len(EVAL_IDX)} (bs={eval_bs})", flush=True)

    gold = [NAMES[int(ds["test"][i]["label"])] for i in EVAL_IDX]
    SENT = "\x00UNMATCHED"
    p = [x if x is not None else SENT for x in preds]
    res = {"model": MODEL, "seed": seed, "n": len(EVAL_IDX),
           "eval_manifest": "test_3000", "eval_manifest_sha256": _sha,
           "max_seq_length": MAX_LEN, "max_new_tokens": MAX_NEW_TOKENS,
           "padding_side_train": "right", "padding_side_eval": "left",
           "macro_f1": f1_score(gold, p, labels=sorted(set(gold)), average="macro",
                                zero_division=0),
           "accuracy": float(np.mean([g == q for g, q in zip(gold, p)])),
           "format_failure_rate": float(np.mean([x is None for x in preds])),
           "generation_truncated": trunc, "final_eval_batch_size": eval_bs}
    json.dump({"row_indices": EVAL_IDX, "predictions": preds, "raw": raws},
              open(WORK / f"tier1_preds_seed{seed}.json", "w"))
    done.write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
    del model, base; gc.collect(); torch.cuda.empty_cache()

print("\nDONE — download /kaggle/working/tier1_*.json and t1_adapter_* dirs")
