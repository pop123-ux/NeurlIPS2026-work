# Detailed research contracts per paper

Every contract specifies: author experiment, controlled intervention, input provenance, measurement, falsification boundary, expected output and failure mode. Actual numbers belong exclusively in measured results and must not be invented.

## 2505.23086 — Equivariant Spherical Transformer

**Source:** https://arxiv.org/abs/2505.23086, author-sent est_expressiveness.zip (not tracked), https://github.com/ajy112/EST.

Official Table 5's primary target is L=1 and 3-/10-fold rotational symmetry; the provided extreme is n=100. Original generator makes a central star and two fixed phases with binary labels. Training accuracy is evaluated on those same two graphs. Run tasks/est.py and save all individual seeds, logits, margins, history, state and upstream checksums. Compare degree-1 TFN/MACE using verified predecessor models and common protocol. Robustness extensions: self-only vs cross-orientation attention; grid samples and Q/K gain; untouched initialization seeds and new phase angles. Out-of-distribution phase generalization is NOT the original Table 5 claim. Previous results supported EST rather than falsifying it.

## 2606.12232 — Re-evaluating confidence remasking

**Source:** https://arxiv.org/abs/2606.12232, https://github.com/stipefrkovic/remasking-dllm.

The author's repo provides benchmark configs for LLaDA and Dream, GSM8K/MATH500/HumanEval/MBPP and methods fastdllm/wino/saber/cover. Run tasks/remasking.py after installing their requirements. Compare matched model revision, prompt template, block lengths 32/128 and decoding stochasticity. Save each generated completion, correct/incorrect result, NFEs, wall time and flip-flop counts where available. Plot accuracy vs NFEs, not a single unqualified best score. Test whether gains disappear under standardized short blocks and whether diversity worsens under stochastic decoding. The paper already reports limitations, so reproducing them is not 'falsification' unless a different central claim truly fails.

## 2605.01217 — Asymmetric Invertible Threat / ARFP

**Source:** https://arxiv.org/abs/2605.01217. Requires original model checkpoint, defense/restoration functions, publicly licensed or consented evaluation data and pre-registered face-encoder thresholds.

Primary comparisons: protected image → evaluated identity similarity; protected image + compression / novel inverse mapping → restoration; authorized key restoration → identity recovery; wrong key/nonce perturbation → tamper behavior. Use tasks/arfp.py only on measured, saved embedding similarities. Never use an unrelated adversarial patch to claim ARFP failure. Do not publish identifiable face photographs or secret keys. Record attacks' perturbation budgets, sample-level success and confidence intervals.

## 2512.06776 — From Next-Token to Next-Block (NBDiff)

**Source:** https://arxiv.org/abs/2512.06776, https://github.com/YuchuanTian/NBDiff.

Released repo contains generation_utils.py and demo.py and links NBDiff-7B weights. Evaluate real prompts against identical checkpoints under different block sizes with tasks/nbdiff.py; record latency, output text, token counts, seeds and task accuracy if public gold answers exist. Do not describe this as reproducing the original 7B adaptation training. For full reproduction, obtain original data mixture, training config, AR initialization checkpoint and compute budget. For open artifact, offer a public block-size/quality explorer.

## 2601.22947 — Relaxing Positional Alignment in Masked Diffusion Language Models

**Source:** https://arxiv.org/abs/2601.22947.

Paper compares positional CE with alignment-flexible CTC involving slack tokens in masked diffusion language model fine-tuning; existing exact code release not verified. Build a controlled shifted-token evaluation and require real outputs from CE-trained and CTC-trained models under matched datasets/schedules. tasks/ctc.py calculates paired exact-match and edit similarity with bootstrap uncertainty; this is only an evaluation component, not a CTC trainer. Do not infer the paper's reported relative gains from toy token arrays.

## 2410.22559 — Identifiable pushforward factorisation

**Source:** https://arxiv.org/abs/2410.22559 (v7). The paper's mathematical equivalences rest on smoothness and factorization assumptions.

Use actual trained decoder and inferred latent vectors to measure Jacobian SVD, right singular directions and conditioning with tasks/disentangle.py. The script explicitly reports these as numerical diagnostics, not proofs or a falsified theorem. A rigorous claim test needs careful implementation of the exact C1/C2 definitions, a dataset with known independent factors or expert labels, and counterexamples satisfying *all* theorem hypotheses. Do not mistake singular-value instability or a nonidentifiable latent gauge for mathematical falsification.


### New actual dSprites empirical comparison
The official hackathon claim for 2410.22559 is Figure 6: diagonal vs full Gaussian VAE posterior covariance at beta=0.001,0.01,0.1,1 across five seeds and MIG/AAS. Use scripts/fetch_dsprites.py and tasks/disentangle_vae.py to train a source-grounded independent implementation on genuine dSprites with 5 known generative factors. It computes a discretized MIG plus an explicitly *not-AAS* axis proxy. DO NOT claim an exact Figure 6 reproduction until original architecture, data sampling and exact AAS implementation are matched. The Jacobian-SVD runner is a separate exploratory analysis.
