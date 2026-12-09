> **2026-12-09 update:** The official registered target is **Table 3 (LFW, ARFP vs Chameleon/Fawkes after BINN/CycleGAN/DiffPure)**, not merely a generic cosine-similarity proxy. See [the reconstructed claim-exact protocol and independent reference implementation](ARFP_REPRODUCTION_V2.md) and [the correct PSR scorer](../tasks/arfp_table3.py). The original author's TensorFlow checkpoint/code is not yet verified publicly; the independent PyTorch reconstruction is explicitly **not** the author model.

# ARFP (2605.01217): falsification-to-workflow research track

**Evidence status (2026-12-09): BLOCKED for a genuine reproduction.** Existing PRISM is an educational simulation, not an execution of the original ARFP model. No independently checked real ARFP outputs/checkpoint are yet in this repository. Do not equate any synthetic cloak or illustrative diagram with authors' results.

## Sources and scientific scope

- Paper: https://arxiv.org/abs/2605.01217 — Zhang, Yang, Teoh, Zhang, *Asymmetric Invertible Threat: Learning Reversible Privacy Defense for Face Recognition*.
- NeurIPS discussion: https://openreview.net/forum?id=P0mFHNVW04 (author response also examines benign JPEG/resize and white-box key optimization).
- Official hackathon and requirements: https://huggingface.co/Neurips-2026-MLIntern-Repro .
- **Important:** Fetch and freeze the exact **registered claim**, **reported number**, **metric definition**, and **falsification criterion** from the official claim list before declaring *verified* or *falsified*. The review and third-party summaries are not substitutes.
- Core components: **KMB** (key-conditioned manifold binding), **ARAT** (adversarial restoration-aware training), **ARR** (authorized restoration and nonce tamper indication). The authors explicitly call white-box key optimization **stronger than the original black-box threat**. Such an experiment is a robustness *extension*, not automatically a falsification.

## Experiments, prioritized

| ID | Controlled question | Protocol and metrics | Verdict scope |
|---|---|---|---|
| F1 | Does ARFP resist independent inverse purification/restoration? | Frozen real ARFP checkpoint, named restorer, identical gallery/encoder/threshold, same consented subjects before/after attack; unauthorized match rate, paired protection-success proxy, 95% identity-cluster bootstrap CI | Candidate *in-scope* reproduction/falsification only if identical to the official registered claim |
| F2 | Does robustness transfer to a restorer trained on held-out identities? | Disjoint restoration-training/calibration/test identities, matched compute, paired attack and no-restoration controls | Transfer/generalization extension |
| F3 | Does the nonce indicator distinguish benign operations from malicious restoration without false alarms? | Pre-register nonce BER threshold on calibration people; JPEG quality sweep, repeated compression, resizing, crop, social-platform pipelines, restoration/tamper positive controls; report benign false-alarm and attack-detection rates | Calibration extension; author response already reports several benign conditions |
| F4 | Can authorized users still recover content? | Genuine generator/recovery, valid vs wrong key, wrong nonce, 1-bit flips, stable checkpoint; recovery SSIM/PSNR, frozen-encoder acceptance, nonce BER | Reproduction / key-sensitivity extension |
| F5 | How do privacy, fidelity, restoration robustness and computational cost trade off? | Use a documented, allowable model parameter or attack budget. Plot side-by-side genuine measurements, not fake knobs | Best workflow app / open artifact after reproduction |

**Most promising falsification attempt:** F1, with exact original threat and claimed comparator. **Most useful follow-on workflow:** F3/F4 as a transparent *Protect → Transform/Restore → Authenticate → Verify Integrity* investigation, where viewers compare tested benign and malicious paths.

## Required experimental controls

1. **Real implementation:** obtain the actual author implementation/checkpoint, commit/model hash, public licensing or author permission. Until then, no replacement model is a reproduction; the status is **blocked/inconclusive**.
2. **Data:** only consented/licensed data. Never commit personally identifiable face photos, biometric embedding vectors, keys/nonces, sample paths or private logs. The audit accepts scalar measurements with opaque pseudonymous IDs; review them before public release.
3. **Frozen encoder:** same preprocessing, gallery, verification threshold, encoder revision and evaluation identities across both members of each paired comparison. Choose cosine/nonce thresholds on a **disjoint calibration split**, not after test inspection.
4. **No leakage:** restoration model training identities are disjoint from test identities for transfer tests; document attack budget and compute, mask clipping and preprocessing, inference randomness and failure logs.
5. **Proper uncertainty:** repeated images or seeds from the same person are not independent subjects; report identity-cluster confidence intervals, effect sizes and per-condition counts.
6. **Metric parity:** the included `proxy_psr` is *the fraction with cosine similarity below a frozen verification threshold*. Confirm the author's actual PSR definition, threshold and reference gallery before comparing with the paper's PSR.
7. **Separate claims:** the paper describes empirical key sensitivity, not formal cryptographic guarantees. A stronger, out-of-scope attack is an extension; a meaningful falsification needs an independently checked contradiction of an in-scope, pre-registered central claim.
8. **Publication:** the hackathon demands end-to-end runnable experiment code, exact software environment, reported vs measured number, complete real logs including failures, clear verdict, a public agent trace dataset, and at least one build entry. An attractive educational Space alone is not sufficient.

## Preregistration JSON (values below are placeholders, **not reported author values**)

Save privately as `inputs/arfp_protocol.json`, fill all fields, and freeze its hash **before** running the test set. In particular, both safety gates start `false` on purpose.

```json
{
  "encoder": "FROZEN_ENCODER_NAME",
  "encoder_revision": "PINNED_COMMIT_OR_MODEL_REVISION",
  "dataset_provenance": "CONSENTED_OR_LICENSED_DATA_AND_SUBJECT_SPLITS",
  "threshold_source": "TRAIN_OR_CALIBRATION_ONLY",
  "attack_protocol": "FROZEN_RESTORER_SOURCE_BUDGET_HYPERPARAMETERS",
  "model_provenance": "VERIFIED_ARFP_CHECKPOINT_AND_CODE_COMMIT",
  "verification_threshold": 0.4,
  "nonce_ber_threshold": 0.2,
  "real_author_model": false,
  "permission_to_evaluate": false,
  "original_paper_protocol_matched": false,
  "registered_claim_exactly_verified": false
}
```

The example numerical thresholds are **illustrations only** and should be established from the actual evaluation/calibration protocol.

## Genuine-measurement input schema

Each private JSONL row corresponds to one sample, independent pseudonymous identity cluster, RNG seed and attacker condition:

```json
{"sample_id":"opaque-example","identity_id":"anonymous-cluster-1","seed":0,"attack":"binn","class":"restoration","protected_similarity":0.1,"post_attack_similarity":0.4,"authorized_similarity":0.9,"nonce_ber":0.49}
```

**Example is fictitious schema data and must NEVER appear as a measured result.** Allowed `class`: `restoration`, `benign`, `tamper`, `wrong_key`, `authorized`, `unmodified`. Optional scalar columns: `psnr`, `ssim`, `lpips`. Input face images, embeddings, keys, nonces and paths are forbidden. Similarities must measure the same target identity in a documented frozen face-verification setup.

## Reproducible analysis / release pathway

```bash
# Unit tests are synthetic SOFTWARE checks, not model evidence.
python -m unittest discover -s tests -p 'test_arfp_evidence.py' -v

# Real, licensed data + original author checkpoint are prerequisites; this will
# refuse if manifest real_author_model/permission_to_evaluate remain false.
python tasks/arfp_evidence.py \
  --protocol inputs/arfp_protocol.json \
  --measurements inputs/arfp_paired_measurements.jsonl \
  --output runs/arfp_real_audit_001

# After privacy review, place only sanitized aggregate summary.json at:
# spaces/arfp_evidence_lab/evidence/summary.json
python spaces/arfp_evidence_lab/app.py
```

The new paired auditor complements (does not replace) the simpler existing `tasks/arfp.py`. It validates source gates, rejects extra data fields, calculates paired pre/post attacked comparisons, identity-cluster bootstrap confidence intervals, authorized recovery accept rates and nonce tamper flag rates, and **never automatically declares paper falsification**.

## Decision tree

- **Author implementation unavailable or registered claim unverified** → `BLOCKED/INCONCLUSIVE`; preserve protocol and prioritize requesting permission/weights or obtaining a verified public release.
- **Claim reproduced faithfully** → `VERIFIED` *after scientific audit*; extend PRISM into a **Best Workflow App** that connects genuine protection, benign transformations, independent restorers, key/nonce recovery, and integrity metrics. Visualize aggregate real data only.
- **Apparent contradiction of in-scope registered claim** → reproduce with fresh subjects/seeds, inspect preprocessing/thresholds/source, repeat independently; only then propose `FALSIFIED`, with recorded raw logs and confidence intervals.
- **Only out-of-scope robustness weakness found** → report a novel *limitation/extension* while leaving original registered claim's verdict untouched.
