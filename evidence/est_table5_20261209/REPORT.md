# EST Table 5 measured comparison (not automatically an exact author replication)

**Scientific status:** CONSISTENT_WITH_TABLE_5_UNDER_INDEPENDENT_MATCHED_BASELINES_NOT_AUTHOR_EXACT

Reported Table 5: EST 100%, TFN/MACE 50% for the targeted 3-/10-fold cases.
The present results are *in-sample binary classification of two training graphs*, not generalization.
The pinned public TFN/MACE source is a matched independent protocol, not the unreleased exact EST-paper baseline recipe.
The conclusion concerns lack of meaningful baseline separation, not exact reproduction of every reported 50% argmax accuracy: floating-point ties can change accuracy on two examples.

The EST runs use the author-supplied implementation and an instrumented benchmark; exact parity with the paper's unreleased baseline configurations is not established. The archived EST operator diagnostics report generic rotation equivariance relative means ranging roughly from 0.011 to 0.263 across the 15 fits; this is a material limitation of this numerical setup, not evidence that exact equivariance was verified. Checkpoints were counted and CRC checked, but were not independently loaded and replayed.

The 50-epoch pilot finished four fits on an L4, all with 50% accuracy. TFN cross-entropy was 0.69317 (n=3) and 0.69325 (n=10), with minimum margins -0.01452 and -0.02900. MACE cross-entropy was 0.70514 and 0.69718, with margins -0.31034 and -0.17969. This short pilot does not establish convergence. The full run used 1500 epochs; all 20 final baseline cross-entropies were approximately 0.69314718 and none had a minimum margin above 1e-6. Raw metrics and recorded histories are included below `raw/`.

The private Modal archives retain the original checkpoints and full logs. The public evidence exports measurements, selected execution records and logs, and environment manifests; it excludes author source, archives and checkpoints. SHA-256 values below identify the private archives. n=100 is an extension and is not included in the comparison table.

| Symmetry order | Model | Independent seeds | Accuracy mean ± SD (%) | Mean minimum logit margin | Positive-margin fits |
|---|---|---:|---:|---:|---:|
| 3 | EST | 5 | 100.00 ± 0.00 | 9.10285 | 5/5 |
| 3 | MACE | 5 | 50.00 ± 0.00 | -0.00000 | 0/5 |
| 3 | TFN | 5 | 60.00 ± 22.36 | -0.00000 | 0/5 |
| 10 | EST | 5 | 100.00 ± 0.00 | 9.01593 | 5/5 |
| 10 | MACE | 5 | 50.00 ± 0.00 | -0.00000 | 0/5 |
| 10 | TFN | 5 | 50.00 ± 35.36 | -0.00000 | 0/5 |

## Audit evidence

```json
{
  "est": {
    "archive": "outputs\\est_modal_5seed_results.zip",
    "sha256": "4c236bf6c30f91c34746ca286d606432a257c5810f09d35fdca0ada484df37e1",
    "memo_hash_matches": true,
    "record_count": 15,
    "checkpoint_count": 15,
    "fold_seed_data_pairs": [
      [
        3,
        0,
        0
      ],
      [
        3,
        1,
        0
      ],
      [
        3,
        2,
        0
      ],
      [
        3,
        3,
        0
      ],
      [
        3,
        4,
        0
      ],
      [
        10,
        0,
        0
      ],
      [
        10,
        1,
        0
      ],
      [
        10,
        2,
        0
      ],
      [
        10,
        3,
        0
      ],
      [
        10,
        4,
        0
      ],
      [
        100,
        0,
        0
      ],
      [
        100,
        1,
        0
      ],
      [
        100,
        2,
        0
      ],
      [
        100,
        3,
        0
      ],
      [
        100,
        4,
        0
      ]
    ],
    "coverage_3_10_100_5seeds": true,
    "all_final_train_accuracy_100": true,
    "history_lengths_present": [
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500,
      1500
    ],
    "all_histories_1500_if_available": true,
    "author_sha_in_protocol": "39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2",
    "protocol_source_matches_expected": true,
    "private_author_file_sha": "39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2",
    "private_author_file_matches_expected": true,
    "subprocess_checks": {
      "numerical_tests_returncode_zero": true,
      "numerical_tests_full_log_exists_nonempty": true,
      "benchmark_returncode_zero": true,
      "benchmark_full_log_exists_nonempty": true,
      "numerical_tests_logged_OK": true
    },
    "numerical_tests_logged_count": 5,
    "archive_entry_count": 22,
    "in_sample_only": true,
    "checks_sufficient_for_est_run_acceptance": true,
    "remaining_uncertainty": [
      "This is a two-example in-sample fit, not a held-out molecular benchmark.",
      "Actual checkpoints are counted and ZIP CRC checked; model-weight equivalence is not proven by name/count."
    ]
  },
  "baseline": {
    "archive": "outputs\\est_modal_controls_5seed.zip",
    "sha256": "9f909adce2d57c0566bdbfcc529d72146b66aa5c97737a4c01bbd952ca51e54e",
    "record_count": 20,
    "coverage_20_expected": true,
    "checkpoint_count": 20,
    "per_fit_metrics_json_count": 20,
    "source_sha_matches_author": true,
    "baseline_repo_revision": "e1c710ec8016cabe547f696bfc9cfdc259a46b91",
    "baseline_repo_commit_matches_pin": true,
    "modal_and_training_config_provenance_ok": true,
    "per_fit_metrics_parsed_and_nonempty": true,
    "aggregation_backend": "portable_torch_index_add_sum",
    "modal_launcher_exit_code_zero": true,
    "modal_launcher_log_nonempty": true,
    "original_joshi_baselines_not_est_author_exact_recipe": true,
    "evidence_complete": true
  }
}
```

## Interpretation guardrails

- 50% accuracy can reflect numerically tied logits. Read out both margins and cross-entropy, not accuracy alone.
- Training accuracy on the two original graphs does not prove generalization to unseen graphs.
- Some geometry orders and initialization seeds can differ; never conflate n=100 (extension) with the registered n=3/10 claim.
- If a public baseline exceeds chance, audit whether graph readout, model depth, degree limit, optimizer and source graph generation genuinely match the author comparison.
- Do not redistribute Junyi An's private ZIP without explicit permission.
