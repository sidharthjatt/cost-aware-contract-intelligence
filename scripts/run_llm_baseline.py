"""Claude zero-shot and few-shot baseline on test_3000, through the Batch API.

    python scripts/run_llm_baseline.py submit --run stage1            # prints estimate, sends nothing
    python scripts/run_llm_baseline.py submit --run stage1 --confirm  # spends money
    python scripts/run_llm_baseline.py poll   --run stage1 [--once]
    python scripts/run_llm_baseline.py fewshot   # E8: few-shot vs zero-shot, from files on disk, $0
    python scripts/run_llm_baseline.py c2c4      # confidence-anchoring probes, from files on disk, $0

`submit` refuses to run if recorded spend plus the pessimistic estimate would pass
`budget.hard_stop_usd` in configs/costs.yaml, and sends nothing without --confirm.
`poll` joins results on custom_id, records actual cost in results/spend_ledger.jsonl
(once per batch), and writes results/<run>_results.json. That raw file is gitignored;
only scored summaries are committed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (  # noqa: E402
    DEFAULT_MANIFEST_DIR, ParseFailure, get_split, label_names, load_ledgar, load_manifest,
    parse_response, render_fewshot, render_zeroshot, verify_manifest,
)
from src.evaluation import fast_macro_f1, paired_bootstrap, score  # noqa: E402
from src.llm import (  # noqa: E402
    CACHE_TTL, BatchClient, BatchState, SpendLedger, build_batch_requests, compute_cost,
    estimate_run_cost_bracket, join_on_custom_id, load_env, load_rate_card, parse_custom_id,
    parse_usage, require_confirmation,
)

STATE_DIR = Path("results/batches")
H, S = "claude-haiku-4-5-20251001", "claude-sonnet-5"
# Measured with count_tokens on a 600-row sample, per model (token counts are per model).
MEAN_TOK = {(H, "zs"): 938.6, (S, "zs"): 1303.2, (S, "fs"): 2925.2}
SD_TOK = {(H, "zs"): 137.0, (S, "zs"): 204.2, (S, "fs"): 204.2}
SAMPLE_N = 600

# `tag` keeps custom_ids distinct when two models run over the same rows.
RUNS = {
    "rung2":   [{"model": H, "prompt": "zs", "n": 10, "tag": "r2h"},
                {"model": S, "prompt": "zs", "n": 10, "tag": "r2s"}],
    "stage1":  [{"model": H, "prompt": "zs", "n": 3000, "tag": "s1h"},
                {"model": S, "prompt": "zs", "n": 3000, "tag": "s1s"}],
    "fewshot": [{"model": S, "prompt": "fs", "n": 1000, "tag": "fss"}],
}


class SDKBatch:
    """Adapter from the anthropic SDK to BatchClient's interface."""

    def __init__(self, client, *, allow_create: bool = True):
        self.c, self.allow_create = client, allow_create

    def create_batch(self, requests):
        if not self.allow_create:
            raise RuntimeError("poll must never create a batch")
        return self.c.messages.batches.create(requests=requests)

    def retrieve_batch(self, bid):
        return self.c.messages.batches.retrieve(bid)

    def batch_results(self, bid):
        return [json.loads(x.model_dump_json()) for x in self.c.messages.batches.results(bid)]


def upper_bound(model, prompt, n, pop=3000):
    """One-sided mean + 2 SE bound on tokens per request, with finite-population correction."""
    sd, mean = SD_TOK[(model, prompt)], MEAN_TOK[(model, prompt)]
    se = sd / math.sqrt(SAMPLE_N) * math.sqrt((pop - SAMPLE_N) / (pop - 1))
    return mean + 2 * se


# ---------------------------------------------------------------------------------
# submit / poll (these spend money)
# ---------------------------------------------------------------------------------


def cmd_submit(a) -> int:
    load_env()
    import anthropic

    card = load_rate_card()
    out_budget_by_model = card["budget"]["stages"]["stage_1"]["max_output_tokens"]
    ds = load_ledgar()
    man = load_manifest(a.manifest, DEFAULT_MANIFEST_DIR)
    verify_manifest(man, ds, DEFAULT_MANIFEST_DIR)
    names = label_names(ds)
    split = get_split(ds, man.split)
    prompts = {"zs": render_zeroshot(names),
               "fs": render_fewshot(names, ds["train"], n_exemplars=8)}

    ledger = SpendLedger()
    legs, all_reqs, gate_total, opt_total = [], [], 0.0, 0.0
    print(f"Batch submission: {a.run}; manifest {man.name} sha={man.text_sha256[:16]} verified")

    for leg in RUNS[a.run]:
        model, ptag, n = leg["model"], leg["prompt"], leg["n"]
        rows = man.indices[:n]
        texts = list(split.select(rows)["text"])
        p = prompts[ptag]
        out_budget = out_budget_by_model[model]
        # temperature is omitted for both models: Sonnet 5 rejects it, and the two legs
        # must not differ by an uncontrolled parameter.
        reqs = build_batch_requests(
            man.name, rows, texts, model=model, system_prompt=p.text,
            max_tokens=out_budget, temperature=None, cache_ttl=CACHE_TTL,
            prefix=f"{leg['tag']}_", extra_params={"thinking": {"type": "disabled"}},
        )
        ub = upper_bound(model, ptag, n)
        est = estimate_run_cost_bracket(
            f"{a.run}_{model}", provider="anthropic", model=model, n_requests=n,
            system_tokens=0, per_request_input_tokens=[ub] * n,
            expected_output_tokens=out_budget, batch=True, cache_ttl=CACHE_TTL,
            token_source=f"count_tokens, {SAMPLE_N}-row sample, mean+2SE bound",
        )
        gate_total += est.gating_usd
        opt_total += est.optimistic_usd
        legs.append((model, ptag, n, out_budget, est, p, leg["tag"]))
        all_reqs.extend(reqs)
        print(f"  {model:<28} {ptag}  n={n:<5} out={out_budget:<4} "
              f"prompt={p.sha256[:12]}  gating ${est.gating_usd:.4f}")

    print(f"\n  requests in batch: {len(all_reqs):,} (API max 10,000); cache ttl={CACHE_TTL}")
    combined = legs[0][4]
    combined.pessimistic.estimated_usd = gate_total
    combined.optimistic.estimated_usd = opt_total
    combined.pessimistic.run_id = combined.optimistic.run_id = a.run
    combined.pessimistic.n_requests = combined.optimistic.n_requests = len(all_reqs)
    require_confirmation(combined, ledger, confirm=a.confirm)

    client = BatchClient(SDKBatch(anthropic.Anthropic()), state_dir=STATE_DIR)
    state = client.submit(a.run, all_reqs, model=",".join(l[0] for l in legs),
                          manifest_name=man.name, cache_ttl=CACHE_TTL)
    print(f"  submitted batch_id={state.batch_id}; state saved to {state.path(STATE_DIR)}")

    ledger.record_estimate(combined.pessimistic)
    (STATE_DIR / f"{a.run}_meta.json").write_text(json.dumps({
        "run": a.run, "batch_id": state.batch_id, "manifest": man.name,
        "manifest_sha256": man.text_sha256, "n_requests": len(all_reqs),
        "cache_ttl": CACHE_TTL,
        "legs": [{"model": m, "prompt": t, "n": n, "max_output_tokens": o,
                  "custom_id_tag": tg, "prompt_sha256": p.sha256, "gating_usd": e.gating_usd}
                 for m, t, n, o, e, p, tg in legs],
        "gating_usd_total": gate_total, "optimistic_usd_total": opt_total,
    }, indent=2))
    return 0


def cmd_poll(a) -> int:
    load_env()
    import anthropic

    state = BatchState.load(a.run, STATE_DIR)
    if state is None:
        print(f"no saved state for run {a.run!r}", file=sys.stderr)
        return 1
    client = BatchClient(SDKBatch(anthropic.Anthropic(), allow_create=False), state_dir=STATE_DIR)

    if a.once:
        b = client.client.retrieve_batch(state.batch_id)
        st = b.processing_status if hasattr(b, "processing_status") else b["processing_status"]
        print(f"{a.run}: {st}")
        if st != "ended":
            return 2
    else:
        client.poll(state)

    ledger = SpendLedger()
    joined = join_on_custom_id(state.custom_ids, client.client.batch_results(state.batch_id))
    print(f"joined: {joined.n_succeeded} succeeded, {joined.n_failed} failed")

    # Re-polling must not bill the same batch twice.
    already = {e.run_id for e in ledger.entries() if e.kind == "actual" and e.batch_id == state.batch_id}
    record = not already
    if already:
        print(f"already recorded for batch {state.batch_id}: {sorted(already)}; not recording again")

    meta = json.loads((STATE_DIR / f"{a.run}_meta.json").read_text())
    by_tag: dict[str, list] = {}
    for cid, body in joined.succeeded.items():
        by_tag.setdefault(cid.split("_", 1)[0], []).append((cid, body))

    out = {}
    for leg in meta["legs"]:
        tag, model = leg["custom_id_tag"], leg["model"]
        items = by_tag.get(tag, [])
        if not items:
            print(f"  {model}: no results for tag {tag!r}")
            continue
        total, rows = None, {}
        for cid, body in items:
            u = parse_usage(body["usage"], model=model)
            total = u if total is None else total + u
            text = "".join(b.get("text", "") for b in body.get("content", []) if b.get("type") == "text")
            rows[parse_custom_id(cid)[1]] = {"text": text, "stop_reason": body.get("stop_reason"),
                                             "usage": u.as_dict()}
        if record:
            cost = ledger.record_actual(
                f"{a.run}_{model}", total, provider="anthropic", model=model,
                batch_id=state.batch_id, batch=True, cache_ttl=state.cache_ttl,
                estimated_usd=leg["gating_usd"], n_requests=len(items),
                notes=f"{a.run} batch; tag {tag}").cost_usd
        else:
            cost = compute_cost(model, **total.as_cost_kwargs(), cache_ttl=state.cache_ttl, batch=True)
        cr, cw = total.cache_read_input_tokens, total.cache_creation_input_tokens
        billed = total.input_tokens + (cr or 0) + (cw or 0)
        out[model] = {"n": len(items), "usage": total.as_dict(), "estimated_usd": leg["gating_usd"],
                      "actual_usd": cost, "cache_hit_rate": (cr / billed) if billed else 0.0, "rows": rows}
        print(f"  {model}: estimate ${leg['gating_usd']:.4f} -> actual ${cost:.4f}; "
              f"input {total.input_tokens:,} | cache write {cw:,} | cache read {cr:,} | "
              f"output {total.output_tokens:,}")

    res = Path(f"results/{a.run}_results.json")
    res.write_text(json.dumps({"run": a.run, "batch_id": state.batch_id,
                               "failed": {k: str(v) for k, v in joined.failed.items()},
                               "models": out}, indent=2))
    print(f"wrote {res}; cumulative spend ${ledger.cumulative_usd():.4f}")
    return 0


# ---------------------------------------------------------------------------------
# Offline analyses of saved batch results ($0)
# ---------------------------------------------------------------------------------


def load_leg(path: Path, model: str) -> dict[int, str | None]:
    """Prediction per dataset row index. A parse failure counts as None (wrong)."""
    rows = json.loads(path.read_text())["models"][model]["rows"]
    out: dict[int, str | None] = {}
    n_fail = 0
    for key, body in rows.items():
        if not key.isdigit():
            raise ValueError(f"cannot parse a row index from key {key!r}")
        try:
            out[int(key)] = parse_response(body.get("text", "")).label
        except ParseFailure:
            out[int(key)] = None
            n_fail += 1
    print(f"  {path.name:<24} {model}: {len(rows)} rows, {n_fail} format failures, counted wrong")
    return out


def cmd_fewshot(a) -> int:
    """E8: few-shot vs zero-shot Sonnet 5, paired on the same 1,000 rows. Needs
    results/fewshot_results.json, results/stage1_results.json and the E1 INT8 test
    logits (results/test_logits_int8_local_ce_seed{1,2,3}.npz), none of which are in git."""
    seeds, model, bootstrap_seed = (1, 2, 3), S, 20260909
    names: list[str] = json.loads(Path("configs/labels.json").read_text())["labels"]
    name_to_id = {n: i for i, n in enumerate(names)}

    fs_pred = load_leg(a.results_dir / "fewshot_results.json", model)
    zs_pred = load_leg(a.results_dir / "stage1_results.json", model)
    test_idx = set(json.loads(Path("configs/manifests/test_3000.json").read_text())["indices"])
    ids = sorted(fs_pred)
    if not set(ids) <= set(zs_pred) or not set(ids) <= test_idx:
        raise SystemExit("few-shot rows are not a subset of stage1 and test_3000; refusing an unpaired comparison")

    per_seed_logits, gold_ids = {}, None
    for s in seeds:
        npz = np.load(a.results_dir / f"test_logits_int8_local_ce_seed{s}.npz")
        row_of = {int(i): k for k, i in enumerate(npz["test_3000_indices"])}
        take = np.array([row_of[i] for i in ids])
        g = npz["test_3000_labels"][take].astype(int)
        if gold_ids is None:
            gold_ids = g
        elif not np.array_equal(gold_ids, g):
            raise SystemExit(f"seed {s} disagrees on the gold labels of the same rows")
        per_seed_logits[s] = npz["test_3000_logits"][take]

    present = sorted(set(int(g) for g in gold_ids))
    label_set = [names[i] for i in present]
    compact = {lab: k for k, lab in enumerate(present)}
    gold_c = np.array([compact[int(g)] for g in gold_ids])
    n_lab = len(present)

    def to_compact(preds):
        return np.array([compact.get(name_to_id.get(p, -1), -1) if p is not None else -1 for p in preds])

    gold_names = [names[int(g)] for g in gold_ids]
    fs_names, zs_names = [fs_pred[i] for i in ids], [zs_pred[i] for i in ids]
    fs_c, zs_c = to_compact(fs_names), to_compact(zs_names)

    rep = {}
    for tag, preds in (("fewshot", fs_names), ("zeroshot", zs_names)):
        rep[tag] = score(gold_names, preds, labels=label_set).as_dict()
    t0_c, t0_f1 = {}, {}
    for s in seeds:
        p = per_seed_logits[s].argmax(-1).astype(int)
        t0_c[s] = np.array([compact.get(int(j), -1) for j in p])
        r = score(gold_names, [names[int(j)] for j in p], labels=label_set)
        t0_f1[s] = r.macro_f1
        rep[f"tier0_seed{s}"] = r.as_dict()
    t0_mean = float(np.mean(list(t0_f1.values())))
    t0_sd = float(np.std(list(t0_f1.values()), ddof=1))

    for tag, c in (("fewshot", fs_c), ("zeroshot", zs_c), *[(f"tier0_seed{s}", t0_c[s]) for s in seeds]):
        if abs(fast_macro_f1(gold_c, c, n_lab) - rep[tag]["macro_f1"]) > 1e-12:
            raise SystemExit(f"fast_macro_f1 disagrees with score on {tag}")

    delta_fs = rep["fewshot"]["macro_f1"] - rep["zeroshot"]["macro_f1"]
    gap = t0_mean - rep["zeroshot"]["macro_f1"]
    fraction = delta_fs / gap if gap != 0 else float("nan")
    bs = paired_bootstrap(len(ids), lambda i: fast_macro_f1(gold_c[i], zs_c[i], n_lab),
                          lambda i: fast_macro_f1(gold_c[i], fs_c[i], n_lab),
                          n_resamples=a.n_resamples, seed=bootstrap_seed)
    bs_t0 = paired_bootstrap(len(ids), lambda i: fast_macro_f1(gold_c[i], zs_c[i], n_lab),
                             lambda i: float(np.mean([fast_macro_f1(gold_c[i], t0_c[s][i], n_lab) for s in seeds])),
                             n_resamples=a.n_resamples, seed=bootstrap_seed)
    print(bs.render("few-shot - zero-shot"))
    print(bs_t0.render("Tier 0 - zero-shot"))
    if not bs.excludes_zero:
        disposition = "no measurable effect: the CI includes 0"
    elif fraction >= 0.50:
        disposition = "prompting closes at least half the gap"
    elif fraction <= 0.20:
        disposition = "prompting closes at most a fifth of the gap"
    else:
        disposition = "indeterminate"
    print(f"  gap {gap:+.4f}, delta_fs {delta_fs:+.4f}, fraction closed {fraction:+.4f}: {disposition}")

    a.out_json.write_text(json.dumps({
        "experiment": "E8", "cost_usd": 0.0, "paired": True, "n_rows": len(ids),
        "classes_averaged": n_lab, "model": model, "reports": rep,
        "tier0_macro_f1_mean": t0_mean, "tier0_macro_f1_sd": t0_sd,
        "tier0_macro_f1_per_seed": t0_f1, "delta_fs": delta_fs, "gap": gap,
        "fraction_closed": fraction, "bootstrap_seed": bootstrap_seed,
        "bootstrap_fewshot_vs_zeroshot": bs.__dict__, "bootstrap_tier0_vs_zeroshot": bs_t0.__dict__,
        "disposition": disposition,
        "bound": "exemplars_8 covers 6 of 100 classes; this tests only the 8-exemplar prompt that was run.",
    }, indent=2))
    print(f"wrote {a.out_json}")
    return 0


def cmd_c2c4(a) -> int:
    """C2: does a fixed 0.9 in the exemplars anchor Sonnet 5's stated confidence?
    C4: does a class repeated 3x in the exemplars get predicted more often?
    Reads results/stage1_results.json and results/fewshot_results.json (not in git)."""
    model, three_x = S, "Governing Laws"
    one_x = ["Compliance With Laws", "Organizations", "Remedies", "Solvency", "Waivers"]
    ratio_bar, sd_ratio_bar, mode_target, mode_tol = 2.0, 0.5, 0.9, 0.02

    def leg(path: Path, ids):
        rows = json.loads(path.read_text())["models"][model]["rows"]
        labs, confs = [], []
        for i in ids:
            try:
                r = parse_response(rows[i].get("text", ""))
                labs.append(r.label)
                confs.append(float(r.confidence) if r.confidence is not None else None)
            except ParseFailure:
                labs.append(None)
                confs.append(None)
        return labs, confs

    man = json.loads(Path("configs/manifests/test_3000.json").read_text())
    ids = [str(i) for i in man["indices"][:1000]]
    zs_lab, zs_conf = leg(a.results_dir / "stage1_results.json", ids)
    fs_lab, fs_conf = leg(a.results_dir / "fewshot_results.json", ids)
    n = len(ids)

    zc = np.array([c for c in zs_conf if c is not None])
    fc = np.array([c for c in fs_conf if c is not None])
    zsd, fsd = float(zc.std(ddof=1)), float(fc.std(ddof=1))
    ratio = fsd / zsd
    zmode = float(Counter(zc.tolist()).most_common(1)[0][0])
    fmode = float(Counter(fc.tolist()).most_common(1)[0][0])
    c2_sd_ok, c2_mode_ok = ratio <= sd_ratio_bar, abs(fmode - mode_target) <= mode_tol

    zr, fr = zs_lab.count(three_x) / n, fs_lab.count(three_x) / n
    obs = fr / zr if zr else float("nan")
    shift_3x = fr - zr
    one = {}
    for c in one_x:
        z, f = zs_lab.count(c) / n, fs_lab.count(c) / n
        one[c] = {"zero_shot": z, "few_shot": f, "shift": f - z}
    max_1x = max(v["shift"] for v in one.values())
    c4_ratio_ok, c4_exceeds_ok = obs >= ratio_bar, shift_3x > max_1x
    print(f"C2: sd ratio {ratio:.4f} (bar <= {sd_ratio_bar}), few-shot mode {fmode:.2f}: "
          f"{'pass' if c2_sd_ok and c2_mode_ok else 'fail'}")
    print(f"C4: {three_x} {zr:.2%} -> {fr:.2%} ({obs:.2f}x, bar {ratio_bar}x): "
          f"{'pass' if c4_ratio_ok and c4_exceeds_ok else 'fail'}")

    a.out_json.write_text(json.dumps({
        "cost_usd": 0.0, "model": model, "n_rows": n,
        "rows": "test_3000 manifest.indices[:1000] — POSITIONAL",
        "C2": {"registered": "sd ratio <= 0.5 AND mode within 0.02 of 0.9",
               "zero_shot_sd": zsd, "few_shot_sd": fsd, "sd_ratio": ratio,
               "zero_shot_mean": float(zc.mean()), "few_shot_mean": float(fc.mean()),
               "zero_shot_mode": zmode, "few_shot_mode": fmode,
               "zero_shot_distinct": len(set(zc.tolist())), "few_shot_distinct": len(set(fc.tolist())),
               "sd_clause_pass": c2_sd_ok, "mode_clause_pass": c2_mode_ok, "pass": c2_sd_ok and c2_mode_ok},
        "C4": {"form": "ratio", "form_fixed_in": "§3am, before few-shot was read",
               "three_x_class": three_x, "zero_shot_rate": zr, "few_shot_rate": fr,
               "ratio": obs, "shift": shift_3x, "one_x": one, "max_one_x_shift": max_1x,
               "ratio_clause_pass": c4_ratio_ok, "exceeds_clause_pass": c4_exceeds_ok,
               "pass": c4_ratio_ok and c4_exceeds_ok},
    }, indent=2))
    print(f"wrote {a.out_json}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("submit")
    p.add_argument("--run", choices=sorted(RUNS), required=True)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--manifest", default="test_3000")
    p = sub.add_parser("poll")
    p.add_argument("--run", required=True)
    p.add_argument("--once", action="store_true")
    p = sub.add_parser("fewshot")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--out-json", type=Path, default=Path("results/e8_fewshot.json"))
    p.add_argument("--n-resamples", type=int, default=10_000)
    p = sub.add_parser("c2c4")
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--out-json", type=Path, default=Path("results/c2_c4.json"))
    a = ap.parse_args(argv)
    return {"submit": cmd_submit, "poll": cmd_poll, "fewshot": cmd_fewshot, "c2c4": cmd_c2c4}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
