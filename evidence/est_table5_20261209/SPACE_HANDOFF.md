# EST Table 5 — verified-source handoff for the Hugging Face Space

**Source:** this repository's `evidence/est_table5_20261209/`.
**Date:** December 9, 2026.
**Scientific verdict:** `CONSISTENT_WITH_TABLE_5_UNDER_INDEPENDENT_MATCHED_BASELINES_NOT_AUTHOR_EXACT`.
This is **not** a byte-exact reconstruction of the paper's unreleased TFN/MACE run configurations and **not** a held-out molecular prediction benchmark.

## Files the Space must consume

- [`summary.json`](summary.json): evidence and protocol-verification flags, original/independent distinction.
- [`measurements.csv`](measurements.csv): **30 individual rows** for the registered 3-/10-fold comparison — EST 10 fits, TFN 10 fits, MACE 10 fits.
- [`table5_comparison.csv`](table5_comparison.csv): the six model-by-symmetry group summaries.
- [`REPORT.md`](REPORT.md): authoritative narrative and scientific caveats.
- [`raw/est/numerical_tests/full.txt`](raw/est/numerical_tests/full.txt): the actual five successful numerical-test records.
- [`raw/est/benchmark/run.json`](raw/est/benchmark/run.json): the original benchmark invocation and exit status.
- [`raw/baselines/est_modal_controls_5seed/protocol.json`](raw/baselines/est_modal_controls_5seed/protocol.json): baseline source revision, training and source hashes.
- [`raw/baselines/est_modal_controls_5seed/launch_manifest.json`](raw/baselines/est_modal_controls_5seed/launch_manifest.json): NVIDIA L4, full command, GPU environment and launcher exit code.
- [`raw/baselines/est_modal_controls_5seed/*/metrics.json`](raw/baselines/est_modal_controls_5seed): 20 genuine per-fit final predictions plus recorded training histories.

The original Modal ZIPs, binary checkpoints and privately supplied author implementation are *not* in this public directory. The report's audit claims were made against those separate private files. **Do not present checkpoint replay or redistribution permissions as verified here.**

## Actual Table 5 results (mean ± sample SD, 5 seeds; accuracy in %)

| Symmetry order | EST | TFN | MACE |
| --- | ---: | ---: | ---: |
| 3-fold | **100.00 ± 0.00** | 60.00 ± 22.36 | 50.00 ± 0.00 |
| 10-fold | **100.00 ± 0.00** | 50.00 ± 35.36 | 50.00 ± 0.00 |

Original author-reported Table 5 comparison: EST ≈100%, TFN/MACE ≈50% in the targeted settings.

**Crucial numerical warning:**

- TFN 3-fold seed 3 has 100% accuracy; TFN 10-fold seed 0 has 100% accuracy and TFN 10-fold seed 1 has 0% accuracy.
- Their logged **cross-entropy remains approximately 0.69314718056** (binary chance) and minimum logit margins are within floating-point precision of zero. For example, TFN 3-fold seed 3's final logits are almost identical for both graphs and both classes.
- This is a numerical argmax-tie artifact, **not convincing evidence of learned separation**.
- MACE 10/10 baseline experiments have 50% recorded accuracy with near-chance cross-entropy and effectively zero margin.
- All EST registered 3-/10-fold runs are at 100% training accuracy with positive minimum logit margins; means are ~9.103 (n=3) and ~9.016 (n=10).
- The quoted 60% TFN average must **not** be presented as reliable above-chance representational power.
- For more transparent comparisons display **accuracy AND cross-entropy AND minimum logit margin** together. A 100%-accuracy baseline with CE=ln(2) must trigger a tooltip/note `numerical tie; no meaningful separation`.

## Full evidence / execution provenance

- EST original-author-side benchmark: 15 fits (n=3,10,100 × seeds 0–4), data seed=0, **two training graphs**, degree `L=1`, 64 spherical grid samples, 32 channels, gain 8192, FP64, 1500 epochs; NVIDIA L4; benchmark subprocess 0; five numerical tests passed.
- Original author-source ZIP SHA-256 recorded as `39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2`. Do **not** publish the ZIP itself.
- TFN/MACE independent baseline: 20 fits (n=3,10 × both models × seeds 0–4); 1500 epochs; learning rate 0.0003; data seed 0; FP64; source commit `e1c710ec8016cabe547f696bfc9cfdc259a46b91` at `chaitjo/geometric-gnn-dojo`; `portable_torch_index_add_sum` aggregation; NVIDIA L4; launcher exit code 0.
- Archive SHA-256 recorded for EST: `4c236bf6c30f91c34746ca286d606432a257c5810f09d35fdca0ada484df37e1`; for TFN/MACE: `9f909adce2d57c0566bdbfcc529d72146b66aa5c97737a4c01bbd952ca51e54e`.
- EST n=100 is an educational extension, **not** part of the six-row registered comparison. Its full five-seed results are stored in the separate large original `raw/est/raw_results.json` and should not be invented or inferred from the Table 5 CSV.
- The report notes generic equivariance residuals between roughly 0.011 and 0.263 (relative means) across EST fits; do not imply exact numerical equivariance.

## UI implementation contract for ChatGPT Work

1. Build the interface independently of Modal GPUs; use static data derived from this public evidence.
2. Use `measurements.csv` as the **authoritative per-seed source** and `table5_comparison.csv` only after independently recomputing group means and sample SDs. Fail the build/validation if these disagree beyond a tight documented tolerance.
3. Render a chart for **3-fold and 10-fold**: distinguish **author-reported** from **our measured**; group EST/TFN/MACE and show five-seed distributions.
4. Each interactive seed displays actual accuracy, cross-entropy, margin, data seed and provenance. Show the numerical-tie warning when logits have near-zero margin and CE≈ln(2); this warning is an interpretation, not a new experiment.
5. The 3D geometry and spherical attention animations must be labeled **schematic** unless generated by the exact paper code or independently validated geometry.
6. Status label: **`Consistent under matched independent baselines (not author-exact)`**, with the original 2-training-example scope visible.
7. Do not claim a held-out test result, checkpoint replay, original TFN/MACE configuration equivalence, or that publication permissions are established.
8. Keep numerical tests, provenance, report, code and hashes accessible in the Evidence drawer. All raw private files stay off the public Space.
9. Make the static frontend ingest sanitized/generated JSON from these exact files in a repeatable build step. Do not scatter manually copied numbers across components.
10. Personal first-person hackathon reflections must be supplied by the actual researcher, not ghostwritten as an authentic testimonial.

## Next action for the UI builder

**Replace the old `TFN/MACE pending` state with these measured, checked results**, retain all caveats above, build the evidence import validator and rerun browser QA. Do not re-launch Modal merely to draw the chart.
