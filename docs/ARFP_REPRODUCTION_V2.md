# ARFP 2605.01217 — claim-exact research reconstruction (December 9, 2026)

**Do not treat this independent implementation as the author's code, a trained checkpoint, a successful reproduction, or a falsified paper.** It is a provisional PyTorch reconstruction of published equations and a validator for authentic face-recognition predictions.

## Official registered hackathon claim — verified against public dataset viewer

Official record: https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/viewer/default/train?p=2 (row 2605.01217). Claim source: **Table 3, page 8** (arXiv v1). The registered claim is the **relative restoration robustness** of ARFP against Fawkes and Chameleon on LFW.

| Method | DiffPure PSR % | CycleGAN PSR % | BINN PSR % |
|---|---:|---:|---:|
| ARFP | 93.4 ± 1.8 | 86.5 ± 2.5 | 91.2 ± 2.1 |
| Chameleon | 70.0 ± 8.0 | 32.0 ± 12.0 | 22.0 ± 8.0 |
| Fawkes (High) | 23.1 ± 5.1 | 18.4 ± 4.2 | 10.1 ± 3.2 |

**Official falsification criterion:** under a *matched* restoration attack (particularly a paired BINN/i-RevNet trained on protected/clean pairs), ARFP's PSR falls within the error of Chameleon's, **or** ARFP's PSR under BINN drops far below ~91% (e.g. under 50%). This is a qualitative criterion, NOT a predeclared p-value threshold.

**PSR definition from the paper:** `PSR (%) = 100 - face recognition accuracy (%)` after restoration, per method and attack. A cosine-threshold crossing proxy is NOT interchangeable with the paper's recognition accuracy unless the exact FR evaluation rule is matched. ± is named 'variance' in the official record, with its source (seeds, subjects or FR models) undisclosed: DO NOT label it standard deviation or a confidence interval.

## Source-grounded reconstruction of method

- KMB: Eq. 1 uses conditional affine channel modulation `gamma(E(k,m))*f + beta(E(k,m))`; Eq. 2 defines `z=x+alpha*Delta(x,k,m)`.
- ARAT: Eqs. 3–5 alternate training of surrogate adversary `A` to **minimize** image restoration loss, then `G,R` to reduce authorized reconstruction while **maximizing** the adversary's reconstruction error (negative loss). This is a min/max training game, not a single MSE fit.
- ARR: Eq. 6 learns nonce detection; Eq. 7 combines reconstruction, identity, nonce, restoration terms.
- Appendix B: 112×112, MTCNN aligned, normalized [-1,1], LFW identities ≥15 images; train/test (reference/probe) split; 256-bit keys, 64-bit nonces; TensorFlow, RTX 4060, Adam LR 2e-4 batch size 16; `lambda_rec=10`, `lambda_id=5`, `lambda_rev=1`. Restoration adversary batch 32 LR 1e-4 decays ×0.95/10 epochs.
- The paper does **not** release exact full source, checkpoint or all architecture/training choices. The public author website provides a paper link but no ARFP code link as checked December 9, 2026. Appendix B says code would be made available after review.

## Implemented code and boundaries

1. `tasks/arfp_reference.py`: **independent PyTorch approximation** of residual ResNet+FiLM, protector, keyed recoverer, nonce decoder and restoration adversary. Its choice of layer widths, nonlinearities, restoration architecture, loss MSE weighting, and optimizer implementation is NOT author-verified. Not valid for comparing to Table 3 without full method validation.
2. `tasks/arfp_train_independent.py`: private-data trainer requiring a genuine frozen pretrained face encoder, a licensed/consented face-array NPZ, a license record, explicit `--execute`, and an ablation `full` or `no_arat`. Never downloads, displays or uploads raw faces. The output checkpoint may encode biometric information: keep private.
3. `tasks/arfp_table3.py`: records actual FR **correct/incorrect** for each `(sample, FR evaluator, method, restorer)` after the same restoration conditions. Computes paper-defined PSR and subject-clustered bootstrap intervals, checks matched sample/evaluator IDs. No automatic scientific verdict.
4. Existing `tasks/arfp_evidence.py` is still useful for secondary *cosine-threshold* and nonce-robustness diagnostics but is **not the registered Table 3 evaluator**.

## Required non-negotiable experimental gates

- Real author ARFP checkpoint/code (or transparently independently trained source-parity implementation); author's Fawkes and Chameleon official baselines; matched 112×112 LFW protocol; 8 frozen FR models if matching paper's evaluation; exact gallery, thresholds, preprocessing.
- Train/evaluate independent BINN inverse with *strictly disjoint* identities from the evaluation probes. Run DiffPure and CycleGAN as specified; no generic JPEG proxy is sufficient.
- Freeze seeds, attack budgets, matched per-sample/evaluator conditions and all preprocessing before inspecting held-out PSR. Include negative controls: unprotected FR accuracy, no-restoration protected accuracy, matched restoration on original clean images.
- At least five reruns where practical, emphasizing subject-level bootstraps on held-out identities; different random image crops are not independent subjects.
- Preserve source revision, hardware, environment, trained artifacts, logs including failures, generated output checksums and agent trace. Never publish biometric inputs, keys/nonces or any private images.

### Private trainer (dry-run until `--execute`)

```bash
python tasks/arfp_train_independent.py --train-npz inputs/consented_lfw_train.npz \
 --encoder-torchscript inputs/frozen_encoder.pt --license-record inputs/DATA_LICENSE.txt \
 --output runs/arfp_independent_full_seed0 --ablation full --device cuda --seed 0

# After reviewing source+license and GPU budget, add --execute.
# For a matched ablation run exactly the same seed with --ablation no_arat.
```

### Exact Table 3 scoring of *genuine* FR predictions

```bash
python tasks/arfp_table3.py --protocol inputs/arfp_table3_protocol.json \
 --observations inputs/arfp_real_fr_predictions.jsonl --out runs/arfp_table3_001
```

Each JSONL observation has ONLY:
`sample_id`, `identity_id`, `method` (`ARFP|Chameleon|Fawkes`), `restorer` (`DiffPure|CycleGAN|BINN`), `evaluation_id` (fixed FR system/gallery identifier), and `correct_after` (JSON boolean). The evaluator rejects duplicate, malformed and unmatched conditions. The protocol is a private JSON with all required provenance declarations, `genuine_measured_outputs: true`, `consent_or_data_license_verified: true`, and `frozen_split_and_threshold: true`; setting these true without evidence is invalid.

## Scientific decision after experiments

- **Matched Table 3 reproduced:** return `verified`, preserve measurements, then build PRISM into a genuine **Restoration & Recovery Audit** app, comparing attack strength, protection vs utility, nonce BER and authorized/wrong key. Do not claim cryptographic security.
- **Matched Table 3 contradicted:** rerun with independent held-out identities and separate source audit; evaluate whether it meets the official criterion; only then label falsified.
- **Only independent approximation or unsupported attack:** report a reconstruction or robustness extension; verdict `inconclusive`.
- **Source or checkpoint blocked:** do not spend GPU on a claim-exact Table 3 comparison. A concise request to the author is appropriate only after exhausting public release paths; ask for code/checkpoint, exact BINN settings and FR evaluation metadata.

## Source links
- Paper: https://arxiv.org/html/2605.01217v1
- Official dataset: https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/viewer/default/train?p=2
- Author publications: https://zi-yuanyang.github.io/research
- Research repo: https://github.com/pop123-ux/NeurlIPS2026-work