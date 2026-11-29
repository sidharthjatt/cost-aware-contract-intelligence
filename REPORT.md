# Cost-Aware Contract Intelligence: report

## 1. Summary

I set out to build a three-tier cost cascade for LEDGAR clause classification: a local
encoder for most clauses, a QLoRA fine-tuned small LLM for harder ones, and the Claude API
for the hardest. Each tier was measured against accept rules written before the run. Both
upper tiers failed their tests, so the system that runs today is the encoder alone, with a
flag on low-confidence answers.

Unless stated otherwise, all figures are on `test_3000`, a fixed stratified sample of 3,000
clauses from the 2019 test split. Macro-F1 is the primary metric because the 100 classes are
heavily imbalanced.

## 2. What is served

The served model is DeBERTa-v3-base, E1b seed 1 (E1b is the 10-epoch encoder run, see
section 10), exported to ONNX FP32 and run
on CPU. It scores macro-F1 0.8091 and accuracy 0.8733 on `test_3000`. That is one seed,
measured with the transformers 5.0.0 tokenizer (section 6). Escalation to Claude is off, and
low-confidence clauses are returned with `needs_review: true`.

Seed 1 was chosen on the selection split (`train_holdout_3000`: 0.8193, against 0.8151 and
0.8153 for seeds 2 and 3), not on test. On Kaggle's FP32 test scores seed 3 was higher
(0.8139 against 0.8111), but picking it would have used the test set for selection.

The service is a FastAPI app (`src/service.py`). When it starts, uvicorn opens the port at
once and a 200-row check (the canary, section 6) runs in a background thread. Until the
check passes, `/classify` returns 503 and says the service is warming up. If the check
fails, predictions are refused for the life of the process. On Cloud Run, which scales to
zero, the first request gets that 503 after about 21 seconds and a prediction about 2
minutes later. Warm requests take 0.2 to 0.3 seconds. The service needs 4 GiB of memory; a
2 GiB revision ran out during the canary.

## 3. Results

| Model | macro-F1 | accuracy | USD per 1,000 clauses |
|---|---|---|---|
| Encoder, ONNX FP32 (served, 1 seed) | 0.8091 | 0.8733 | 0.00088 (estimate) |
| Encoder, ONNX INT8, 3 seeds (E1b) | 0.7987 ± 0.0070 | 0.8718 ± 0.0013 | not recorded |
| Qwen2.5-1.5B QLoRA, 1 seed (E4) | 0.7254 | 0.8313 | not measured |
| Claude Sonnet 5, zero-shot | 0.6148 | 0.7487 | 0.43610 |
| Claude Haiku 4.5, zero-shot | 0.5728 | 0.7210 | 0.52642 |

![Accuracy versus cost](docs/figures/accuracy_vs_cost.png)

The API cost is measured. The runs used the Batch API with prompt caching, and cost was
computed from the separate usage fields of each response and recorded in
`results/spend_ledger.jsonl`. The local cost is an estimate: the Mac's price spread over its
expected lifetime of requests, plus measured chip power at an assumed electricity price. On
that basis Sonnet 5 costs about 496 times as much as the encoder per clause.

Haiku cost more than Sonnet per clause (1.21 times), even though its list price is half.
Haiku 4.5 can only cache a prompt of at least 4,096 tokens, and this prompt's fixed prefix is
793 tokens, so nothing was cached. Sonnet 5's minimum is 1,024 tokens and its prefix is
1,084, so its prefix was cached (3,240,000 cached tokens across the batch). The API returns
no error for a prompt that is too short to cache; the only way to see it is the
`cache_read_input_tokens` field. Sonnet's margin is 60 tokens, so a shorter label list would
quietly turn caching off.

![Cost per 1,000 clauses](docs/figures/cost_per_1k.png)

The middle tier was Qwen2.5-1.5B-Instruct with a 4-bit NF4 base and LoRA adapters, trained
to generate the label string. It reached 0.7254 against a pre-registered bar of 0.7923 (the
3-epoch encoder's 0.7523 plus 0.04). After seed 1 missed by that much, seeds 2 and 3 were not
run.

## 4. Does escalation to Claude help?

At the served threshold, 129 of 3,000 clauses (4.3%) fall below the margin cut-off. Using
Sonnet 5's answer for those clauses and the encoder's for the rest gives macro-F1 0.8099,
against 0.8091 for the encoder alone. The difference is +0.0008 with a 95% paired-bootstrap
interval of [-0.0060, +0.0072] (10,000 resamples). On the 129 flagged clauses the encoder is
right 35% of the time (against 87% overall) and Sonnet 5 is right 40%. McNemar's exact test
counts 28 clauses where Sonnet was right and the encoder wrong, and 21 the other way round,
giving p = 0.392.

![Escalation effect](docs/figures/escalation_effect.png)

The router does find hard clauses, but the API model is not better on them, so I turned
escalation off. This is one seed, and the 4% rate was chosen on test (section 8).

## 5. Additional metrics (computed 2026-11-29)

These come from the published FP32 model, in the same `test_3000` scoring run that
reproduces the macro-F1 above (`results/tier0_extra_metrics.json`). One seed.

| | macro | weighted |
|---|---|---|
| precision | 0.8251 | 0.8738 |
| recall | 0.8060 | 0.8733 |

Macro one-vs-rest PR-AUC is 0.8377. Expected calibration error, using 15 equal-width bins on
the top-1 probability, is 0.0928. The model is overconfident: 2,675 of the 3,000 clauses get
a top-1 probability above 0.93, and in that bin the mean probability is 0.995 while accuracy
is 0.923.

![Reliability diagram](docs/figures/reliability_fp32.png)

Six classes reach F1 1.0, two of them (*Books* and *Qualifications*) with only one test
example each. The results file lists the first five of the six alphabetically. The weakest classes are
*Assigns* (0.0, one example), *Applicable Laws* (0.14, 16 examples, 11 of them predicted as
*Governing Laws*), *Powers* (0.22), *Venues* (0.44) and *Agreements* (0.46).

## 6. Deployment findings

INT8 can fail without any error on some CPUs. On Kaggle's Intel Xeon, which has AVX-512 but
not AVX-512 VNNI, the INT8 build of the served weights scored macro-F1 0.000166, which is
effectively zero. The FP32 build scored 0.8115 in the same process. In a Linux aarch64 container on the
Mac, INT8 scored 0.64 on the 200 canary rows against 0.90 on macOS. This is why the service
runs FP32 and why it checks itself at startup.

![INT8 vs FP32 by platform](docs/figures/int8_vs_fp32_by_isa.png)

The canary classifies 200 fixed training rows at startup and refuses to serve below 0.80
accuracy. The rows come from train because dev and test already have other jobs, so canary
accuracy is higher than test accuracy; it only checks that this host reproduces the
reference. FP32 passes at 191/200 on macOS, in the Linux aarch64 container and on Cloud Run.
Cloud Run's CPU varies between instances: 12 of the 13 instances seen had AVX-512 VNNI and
one did not, and FP32 passed on that one too. That is canary evidence, not a test score.

The tokenizer version changes the score. The published 0.8091 was measured locally with
transformers 5.0.0, which loads DeBERTa's slow SentencePiece tokenizer. Kaggle training, the
Dockerfile and the live service use transformers 4.57.6 and its fast tokenizer. On
`test_3000`, 435 of 3,000 clauses tokenize differently, and with 4.57.6 the same ONNX file
scores 0.8115 / 0.8740 on this Mac. An earlier version of this report called the 0.8115
versus 0.8091 difference a gap between CPU types; the tokenizer explains it better. The same
applies to the canary: 48 of its 200 rows tokenize differently, so the earlier statement
that host and container produced identical token IDs could not be reproduced, and part of
the host-versus-container difference may come from this. The repository now pins 5.0.0 for
evaluation, so the published numbers reproduce exactly, and 4.57.6 in Docker, which is the
version the service has always used.

Floating point also differs slightly across platforms. The README's example clause gives
margin 0.9867302775382996 on macOS and 0.9867303371429443 in the Linux container, a
difference of 6e-8.

## 7. Routing signal

The router uses the encoder's top-two softmax margin. Its AUROC for predicting whether the
encoder is correct is 0.8622 ± 0.0035 over 3 seeds on `dev_2000`, measured on the 3-epoch E1
models. Max-softmax and entropy were within 0.005 of it, so the choice of signal made little
difference. The threshold is the 4.06th percentile of the served model's margins on
`dev_2000` (0.5289). Margins are bunched near 1, with a median of 0.998 on test, so the flag
means "among the least confident few percent", not "unsure" in an absolute sense.

Claude's self-reported confidence was not usable for routing. Over 1,000 Sonnet 5 answers it
had mean 0.85, standard deviation 0.16 and only 31 distinct values. Putting a fixed 0.9 in
the few-shot examples narrowed the spread by 12%, against a registered bar of 50% (C2). I did
not run a direct AUROC comparison with the margin.

## 8. Limitations

The served model is a single training run. A 3-seed mean exists only for INT8
(0.7987 ± 0.0070), and it missed the registered 0.80 bar by 0.0013.

The escalation rate was chosen on test. The threshold value is calibrated on dev, but the 4%
target rate was picked after looking at test, so every escalation figure is in-sample for
the rate. Tier 1 is also one seed, judged against a bar set from the weaker 3-epoch encoder.

The local cost is an estimate. It uses an assumed electricity price that was never checked
against a bill, chip power rather than wall power, and a projected device lifetime.
Throughput measured in different sessions differed by about 20%, so the FP32-versus-INT8
speed difference on this Mac is not settled.

The canary uses training rows, so it catches broken numerics rather than small changes in
accuracy.

The flag does not detect out-of-domain text. Of 20 hand-written paragraphs that are not
contract clauses, 10 were answered without a flag. A paragraph about data-access policy was
labelled *Records* with margin 0.998, higher than the governing-law example. Twenty probes
are not a sample, but the pattern is consistent: text that reads like contract prose is
assigned confidently. Flagged clauses also have no review path yet; the flag is returned and
nothing acts on it.

Finally, the model was trained on 2016-2017 SEC filings and tested on 2019 filings. Other
contract types and jurisdictions are untested.

## 9. What went wrong along the way

Each of these produced a plausible but wrong number before I caught it.

1. `temperature` was checked on Haiku 4.5 and assumed valid for Sonnet 5, which rejects it.
2. The service's $1 escalation spending cap read the whole ledger ($3.58 of experiment
   spend), so it refused every escalation while looking healthy. It is now per run.
3. Two scoring scripts wrote `precision: "int8"` into FP32 results. `--precision` is now
   required.
4. A 10,000-row logits array was scored and labelled as the 3,000-row `test_3000` (0.7667
   instead of 0.7636). Only tests used that path, and the scorer now checks row counts.
5. The service reported an INT8-based cost while serving FP32 (9.2% too high).

The tokenizer-version difference in section 6, found while cleaning up the repository, is the
same kind of problem.

## 10. Pre-registration summary

Accept rules were written before each run. The full record is
[PREREGISTRATION.md at tag `pre-simplify`](https://github.com/sidharthjatt/cost-aware-contract-intelligence/blob/pre-simplify/PREREGISTRATION.md).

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

Three planned experiments were never run: E2 (class-weighted loss), E7 (shorter maximum
length) and C1 (whether thresholds hold across different calibration sets). The E6 frontier
code is available at the `pre-simplify` tag.

### Project rules

A few files in `results/` and `configs/manifests/` refer to the project's working rules by
number. They mean:

- Rule 1: router thresholds are calibrated on the dev split (`dev_2000`) only, never on test.
- Rule 12: `results/spend_ledger.jsonl` is tracked in git and append-only. Rows are never
  rewritten or deleted; a mistake is corrected by adding a reversing row.

References such as "PREREGISTRATION 3t" or "§3bl" point to sections of PREREGISTRATION.md at
the `pre-simplify` tag.

## 11. Reproduction

From this repository alone you can download the model and run `scripts/evaluate.py score`,
which reproduces 0.8091 exactly with the pinned transformers 5.0.0. You can also run
`extra-metrics`, `dev-logits` and `calibrate`, the service and its tests, and redraw the
figures from the committed JSON with `report --figures` (a simplified version of the
published charts).

Anything that needs Claude's raw batch output (`results/stage1_results.json`,
`results/fewshot_results.json`) or the E1-era logits cannot be re-run, because those files
were never committed. That covers the API scores, the escalation analysis, E5, E6, E8 and
C2/C4; this report cites their committed summaries in `results/`. Training needs a Kaggle
GPU (`training/`).

Total Claude API spend was $3.59 of a $15 budget, itemised in `results/spend_ledger.jsonl`.
