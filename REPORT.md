# Cost-Aware Contract Intelligence: report

## 1. Summary

The plan was a three-tier cost cascade for LEDGAR clause classification: a local encoder,
a QLoRA fine-tuned small LLM for harder clauses, and the Claude API for the hardest. Each
tier was measured against accept rules written before the run. Both upper tiers failed
their tests, so the system that runs today is the encoder alone, with a flag on
low-confidence answers.

All figures are on `test_3000`, a fixed stratified sample of 3,000 clauses from the 2019
test split, unless stated otherwise. Macro-F1 is the primary metric because the 100 classes
are heavily imbalanced.

## 2. What is served

| | |
|---|---|
| Model | DeBERTa-v3-base, E1b seed 1 (10 epochs), ONNX FP32, CPU |
| macro-F1 / accuracy | 0.8091 / 0.8733 (one seed; transformers 5.0.0 tokenizer, see section 6) |
| Escalation to Claude | off |
| Low-confidence clauses | returned with `needs_review: true` |

Seed 1 was chosen on the selection split (`train_holdout_3000`: 0.8193, against 0.8151 and
0.8153 for seeds 2 and 3), not on test. On Kaggle's FP32 test scores seed 3 was higher
(0.8139 against 0.8111); picking it would have used the test set for selection.

The service is a FastAPI app (`src/service.py`). On start, uvicorn opens the port at once
and a 200-row check (the canary, section 6) runs in a background thread. Until it passes,
`/classify` returns 503 and says the service is warming up; if it fails, predictions are
refused for the life of the process. On Cloud Run, which scales to zero, the first request
gets that 503 after about 21 seconds and a prediction about 2 minutes later. Warm requests
take 0.2 to 0.3 seconds. The service needs 4 GiB of memory; a 2 GiB revision ran out
during the canary.

## 3. Results

| Model | macro-F1 | accuracy | USD per 1,000 clauses |
|---|---|---|---|
| Encoder, ONNX FP32 (served, 1 seed) | 0.8091 | 0.8733 | 0.00088 (estimate) |
| Encoder, ONNX INT8, 3 seeds (E1b) | 0.7987 ± 0.0070 | | |
| Qwen2.5-1.5B QLoRA, 1 seed (E4) | 0.7254 | | |
| Claude Sonnet 5, zero-shot | 0.6148 | 0.7487 | 0.43610 |
| Claude Haiku 4.5, zero-shot | 0.5728 | 0.7210 | 0.52642 |

![Accuracy versus cost](docs/figures/accuracy_vs_cost.png)

**API cost** is measured: Batch API with prompt caching, cost computed from the separate
usage fields of each response and recorded in `results/spend_ledger.jsonl`. **Local cost**
is an estimate: the Mac's price spread over its projected lifetime requests, plus measured
chip power at an assumed electricity price. On that basis Sonnet 5 costs about 496 times
the encoder per clause.

**Haiku cost more than Sonnet** despite half the list price (1.21 times per clause).
Haiku 4.5's minimum cacheable prompt is 4,096 tokens and this prompt's fixed prefix is 793
tokens, so nothing was cached. Sonnet 5's minimum is 1,024 and its prefix is 1,084 tokens,
so its prefix was cached (3,240,000 cached tokens across the batch). The API returns no
error for an uncacheable prompt; the only way to see this is the `cache_read_input_tokens`
field. Sonnet's margin is 60 tokens, so a shorter label list would silently disable caching.

![Cost per 1,000 clauses](docs/figures/cost_per_1k.png)

**Tier 1 (QLoRA).** Qwen2.5-1.5B-Instruct, 4-bit NF4 base with LoRA adapters, trained to
generate the label string. It reached 0.7254 against a pre-registered bar of 0.7923 (the
3-epoch encoder's 0.7523 plus 0.04). Seeds 2 and 3 were not run once seed 1 missed by this
much.

## 4. Does escalation to Claude help?

At the served threshold, 129 of 3,000 clauses (4.3%) fall below the margin cut-off. Using
Sonnet 5's answer for those clauses and the encoder's for the rest gives macro-F1 0.8099
against 0.8091 for the encoder alone: +0.0008, 95% paired-bootstrap interval
[-0.0060, +0.0072] (10,000 resamples). On the 129 flagged clauses the encoder is right
35% of the time (against 87% overall) and Sonnet 5 is right 40%. McNemar's exact test:
Sonnet right and encoder wrong on 28, the reverse on 21, p = 0.392.

![Escalation effect](docs/figures/escalation_effect.png)

The router finds hard clauses, but the API model does not do better on them, so
escalation was turned off. This is one seed, and the 4% rate was chosen on test (section 8).

## 5. Additional metrics (computed 2026-11-29)

Computed from the published FP32 model in the same `test_3000` scoring run that
reproduces the macro-F1 above (`results/tier0_extra_metrics.json`). One seed.

| | macro | weighted |
|---|---|---|
| precision | 0.8251 | 0.8738 |
| recall | 0.8060 | 0.8733 |

Macro one-vs-rest PR-AUC is 0.8377. Expected calibration error (15 equal-width bins on the
top-1 probability) is 0.0928. The model is overconfident: 2,675 of the 3,000 clauses get a
top-1 probability above 0.93, with mean probability 0.995 and accuracy 0.923 in that bin.

![Reliability diagram](docs/figures/reliability_fp32.png)

Six classes have F1 1.0 (two of them, *Books* and *Qualifications*, have one test
example; the file lists the first five alphabetically). The weakest are *Assigns* (0.0,
one example), *Applicable Laws* (0.14, 16 examples, 11 of them predicted as *Governing
Laws*), *Powers* (0.22), *Venues* (0.44) and
*Agreements* (0.46).

## 6. Deployment findings

**INT8 can fail silently on some CPUs.** On Kaggle's Intel Xeon, which has AVX-512 but not
AVX-512 VNNI, the INT8 build of the served weights scored macro-F1 0.000166 (chance) with
no error. The FP32 build scored 0.8115 in the same process. In a Linux aarch64 container
on the Mac, INT8 scored 0.64 on the 200 canary rows against 0.90 on macOS. This is why the
service runs FP32 and why it runs a canary.

![INT8 vs FP32 by platform](docs/figures/int8_vs_fp32_by_isa.png)

**The canary** classifies 200 fixed training rows at startup and refuses to serve below
0.80 accuracy. The rows come from train because dev and test have other jobs, so canary
accuracy is higher than test accuracy and only checks that this host reproduces the
reference. FP32 passes at 191/200 on macOS, in the Linux aarch64 container, and on Cloud
Run. Cloud Run's CPU varies by instance: 12 of 13 instances seen had AVX-512 VNNI, one did
not, and FP32 passed on that one too. That is canary evidence, not a test score.

**The tokenizer version changes the score.** The published 0.8091 was measured locally
with transformers 5.0.0, which loads DeBERTa's slow SentencePiece tokenizer. Kaggle
training, the Dockerfile and the live service use transformers 4.57.6 and its fast
tokenizer. On `test_3000`, 435 of 3,000 clauses tokenize differently, and with 4.57.6 the
same ONNX file scores 0.8115 / 0.8740 on this Mac. The earlier report called the
0.8115-versus-0.8091 difference a gap between CPU types; it is better explained by the
tokenizer. The same applies to the canary: 48 of its 200 rows tokenize differently, so the
earlier statement that host and container produced identical token IDs could not be
reproduced, and part of the host-versus-container difference may come from this. The repo
now pins 5.0.0 for evaluation (so published numbers reproduce exactly) and 4.57.6 in
Docker (the version the service has always used).

**Floating point across platforms.** The README's example clause gives margin
0.9867302775382996 on macOS and 0.9867303371429443 in the Linux container, a difference of
6e-8.

## 7. Routing signal

The router uses the encoder's top-two softmax margin. Its AUROC for predicting whether the
encoder is correct is 0.8622 ± 0.0035 over 3 seeds on `dev_2000`, measured on the 3-epoch
E1 models. Max-softmax and entropy were within 0.005 of it, so the choice of signal made
little difference. The threshold is the 4.06th percentile of the served model's margins on
`dev_2000` (0.5289). Margins are bunched near 1: the median on test is 0.998, so the flag
means "in the least confident few percent", not "unsure" in an absolute sense.

Claude's self-reported confidence was not usable for routing: over 1,000 Sonnet 5 answers
it had mean 0.85, standard deviation 0.16 and only 31 distinct values. Putting a fixed 0.9
in the few-shot examples narrowed the spread by 12%, against a registered bar of 50% (C2).
A direct AUROC comparison with the margin was not run.

## 8. Limitations

- **One seed for the served model.** 0.8091 is a single training run. The 3-seed mean
  exists for INT8 only (0.7987 ± 0.0070) and missed the registered 0.80 bar by 0.0013.
- **The escalation rate was chosen on test.** The threshold value is calibrated on dev,
  but the 4% target rate was picked after looking at test, so every escalation figure is
  in-sample for the rate.
- **Tier 1 is one seed against a bar set from the weaker 3-epoch encoder.**
- **The local cost is an estimate.** It uses an assumed electricity price (never read off a
  bill), chip power rather than wall power, and a projected device lifetime. Throughput
  measured in different sessions differed by about 20%, so the FP32-versus-INT8 speed
  difference on this Mac is not settled.
- **The canary uses training rows,** so it detects broken numerics, not small accuracy
  changes.
- **The flag does not detect out-of-domain text.** Of 20 hand-written non-contract
  paragraphs, 10 were answered without a flag; a data-access policy paragraph was labelled
  *Records* with margin 0.998, higher than the governing-law example. Twenty probes are
  not a sample, but the pattern is clear: text that reads like contract prose is assigned
  confidently.
- **Flagged clauses have no review path.** The flag is returned; nothing acts on it.
- **Chronological scope.** Trained on 2016-2017 SEC filings, tested on 2019 filings.
  Other contract types and jurisdictions are untested.

## 9. What went wrong along the way

Each of these produced a plausible but wrong number before it was caught.

1. `temperature` was checked on Haiku 4.5 and assumed valid for Sonnet 5, which rejects it.
2. The service's $1 escalation spending cap read the whole ledger ($3.58 of experiment
   spend), so it refused every escalation while looking healthy. It is now per run.
3. Two scoring scripts wrote `precision: "int8"` into FP32 results. `--precision` is now
   required.
4. A 10,000-row logits array was scored and labelled as the 3,000-row `test_3000`
   (0.7667 instead of 0.7636). Only tests used that path; the scorer now checks row counts.
5. The service reported an INT8-based cost while serving FP32 (9.2% too high).

The tokenizer-version difference in section 6, found during this clean-up, belongs to the
same family.

## 10. Pre-registration summary

Accept rules were written before each run (full record:
[PREREGISTRATION.md at tag `pre-simplify`](https://github.com/sidharthjatt/cost-aware-contract-intelligence/blob/pre-simplify/PREREGISTRATION.md)).

| ID | Rule | Result | Verdict |
|---|---|---|---|
| E1 | Encoder INT8 macro-F1 ≥ 0.80, 3-seed mean | 0.7523 ± 0.0056 (3 epochs) | not accepted |
| E1b | Same bar at 10 epochs | 0.7987 ± 0.0070; FP32 0.8064 | not accepted (short by 0.0013) |
| E3 | INT8 within 0.01 of FP32 | E1b seed 1 differs by 0.0137, 3-seed mean by 0.0077 | no verdict: rule did not say per seed or mean |
| E4 | QLoRA macro-F1 ≥ 0.7923 | 0.7254, 1 seed | not accepted |
| E4b | Two-tier fallback, registered before E4 | became the measured architecture | superseded |
| E5 | Best routing AUROC ≥ 0.75 and ≥ 0.05 above worst | 0.86, spread 0.005 | AUROC met; signal choice does not matter |
| E6 | Cascade within 0.04 of Sonnet 5, cheaper at volume | encoder alone already beats Sonnet 5; cascade gain +0.0063, CI [-0.0004, +0.0103] (3-epoch models) | premise false; restated |
| E8 | Few-shot closes ≥ 50% of the gap to the encoder | run on 1,000 rows; result file not in this repository | not reported here |
| C2 | Few-shot 0.9 anchors confidence (spread ≤ 0.5×) | spread 0.88× | not accepted |
| C4 | Repeated exemplar class predicted ≥ 2× as often | 1.02× | not accepted |
| C3 | Measure seed noise (no rule) | seed sd 0.0032 on the selection split | measured |

E2 (class-weighted loss), E7 (shorter max length) and C1 (calibration-set robustness) were
never run. The E6 frontier code is available at the `pre-simplify` tag.

## 11. Reproduction

- **Re-runnable from this repository:** downloading the model and
  `scripts/evaluate.py score` (reproduces 0.8091 exactly with the pinned transformers
  5.0.0), `extra-metrics`, `dev-logits` and `calibrate`, the service and its tests, and the
  figures from committed JSON (`report --figures`, a simplified redraw of the published
  charts).
- **Not re-runnable from this repository alone:** anything that needs Claude's raw batch
  output (`results/stage1_results.json`, `results/fewshot_results.json`) or the E1-era
  logits, which were never committed. That covers the API scores, the escalation analysis,
  E5, E6, E8 and C2/C4. Their committed summaries in `results/` are what this report cites.
- **Training** needs a Kaggle GPU (`training/`).

Total Claude API spend: $3.59 of a $15 budget, itemised in `results/spend_ledger.jsonl`.
