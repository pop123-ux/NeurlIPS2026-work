# Award strategy — evidence first

Source: https://huggingface.co/Neurips-2026-MLIntern-Repro (checked Dec 2026). The hackathon has seven categories; this repository prioritizes the user's four: falsification, open artifact, reproduction on Modal and community choice.

## Prioritization matrix (hypotheses, NOT measured outcomes)

| Paper | Falsification research | Open artifact | Reproduction / Modal | Community | Blocker |
| --- | --- | --- | --- | --- | --- |
| 2505.23086 EST | Low chance to refute *Table 5* (previous matched seeds supported it); strong mechanism-ablation story | Spherical-orientation diagnostics + honest 3D explainer | **Best near-term reproducibility candidate** with author ZIP and small compute | Strong if visualization is excellent | Need permission/rights for distributing author ZIP; output uses 2 training examples |
| 2606.12232 remasking | High-value conditional Pareto / diversity falsification or limitation (paper already reports limitations) | Reusable accuracy/NFE Pareto explorer | Official evaluation code; expensive 7B/8B inference | Strong DLM visual | Match model, tasks, block length, decoding and computation |
| 2605.01217 ARFP | Evaluate restoration & compression only with original ARFP checkpoint, threshold and legal dataset | Privacy/restoration interactive workflow | Unknown official code availability | Strong accessible story | Official weights/protocol not verified |
| 2601.22947 CE/CTC | Check whether CTC benefit survives matched data/decoding and positional shifts | Alignment/shift visualizer | Large full fine-tune likely expensive | Moderate | Need trained CE and CTC checkpoints |
| 2512.06776 NBDiff | Block-size/AR-guidance quality tradeoffs; not an instant disproof of 7B training claims | AR-to-block-DLM open eval toolkit | Inference released, training compute unrealistic for small budget | Strong demo | 7B checkpoint + memory and original training code |
| 2410.22559 pushforward | Theory assumptions must hold: empirical violations alone are not falsification | Open Jacobian gauge/SVD analyzer | Distinct real-decoder study feasible; theorem proof not reproducible by just SGD | Hard for broad audience | Exact C1/C2 theorem interpretation and real latent model |

## Competition requirements

1. Up to five **eligible** unique official-dataset papers per person. Do not select all six for submission.
2. One public Hugging Face Space **per submitted paper**, with script, exact environment, reported vs measured numbers, failure logs, verdict and agent trace in an HF dataset.
3. Best Reproduction on Modal requires **Modal computation**. RunPod training alone is insufficient even when results are reproducible.
4. Public publication requires removing secrets, private emails, raw face images, credentials, and identifiers. Keep source attachments private unless redistribution is authorized.
5. A provisional 'interesting failure' is not a falsified paper. Controls, statistical uncertainty, sources and implementation parity must establish a contradiction.

## Recommended launch order

First: verify official claims and reproduce EST/TFN/MACE from earlier work under a portable runner. Second: run remasking Fast-dLLM vs WINO at matched LLaDA settings and measure accuracy-NFE-diversity on named public benchmarks. Third: develop a reusable interactive Space with honest sources. Fourth: extend ARFP/CTC/NBDiff only when exact checkpoints and evaluation assets are available.

Do not publish to the Hub automatically; review outputs and access rights first.
