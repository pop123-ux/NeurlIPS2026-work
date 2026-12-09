> **Status correction after separate EST Modal audit memo (Dec 9):** A provided audit document reports actual 15-fit EST execution on Modal (L4), but **the underlying raw results ZIP, logs, checkpoints, and test outputs have not been independently rechecked in this reconstruction**. This supersedes the older instruction below to blindly rerun EST on Modal. First obtain and audit that archive; then address the registered **Table 5 comparison** with TFN/MACE. See [EST next steps](EST_AFTER_ARFP.md).

# NeurIPS 2026 — final submission sprint (9–13 December)

## Evidence status, not just status flags

- **PRISM / ARFP (2605.01217)**: user reports one Explainer Space submitted. It is an interactive educational simulation. Research archive has **zero ARFP measured rows**; it is not an original-method falsification/reproduction. **Eligibility risk:** the organizer explicitly requires an actual paper reproduction behind each build entry; a teaching-only simulation does not satisfy this. Independently check the public Space, submitted registration, real experiment, paper linkage, trace dataset, licenses, and accurate explanatory labels.
- **Remasking (2606.12232)**: one inference seed, first 64 official GSM8K test samples, LLaDA-8B-Instruct, Fast-dLLM versus WINO, blocks 32/128 and thresholds 0.5–0.9. **20/20 saved condition manifests**, but only **14/20 raw files present in the December 9 review archive**. Six earlier block-32 paths had internal \`.cache\` directories accidentally excluded by the old archive command. Do not equate manifest completion with independent raw verification. Restore the six original files from the pod/earlier unrestricted backup; **do not rerun paid experiments solely for that packaging mistake**.
- **EST (2505.23086)**: real five-seed evidence imported. The paper's Table 5 is a *two-example in-sample expressiveness* task, not held-out molecular prediction. Private author source ZIP remains private.
- **dSprites/pushforward (2410.22559)**: independent short β-VAE pilot; not an original-paper AAS reproduction or theoretical falsification.
- **NBDiff and CE/CTC**: blocked or incomplete; do not claim a reproduction.

## One consolidated review command

\`python scripts/research_handoff.py verify --strict\`

Reports independently present raw files, per-file SHA-256 agreement, sample indices, per-condition consistency, and CSV/checksum agreement. A manifest hash without source bytes is **unverified**. Exit status 2 in strict mode is expected on the December 9 archive because the six raw files are absent.

\`python scripts/research_handoff.py pack --out /workspace/neurips-review.tar.gz\`

Creates a compressed review archive with a built-in per-file SHA-256 manifest. Unlike the prior tar exclusion rules, this captures nested \`.cache\` components inside **research-result paths**, while excluding original weights, source ZIPs, agent transcripts, vendor checkouts and private inputs. It does NOT certify privacy: review logs and files before sharing.

## Four-day priorities

1. **Recover and verify** the six omitted remasking raw files; complete 20-cell analysis with both block lengths and all five thresholds. The existing \`analyze_recovered_remasking.py\` was originally designed for just six block-32 cells: its keys and plots are not valid for the full grid without a fix. Check the PRISM Space's actual submission status.
2. **Execute EST on Modal**, with the original author archive in a private volume and the genuine Modal GPU execution logs. RunPod measurements do not satisfy the Modal award requirement.
3. **Publish a measured remasking Open Artifact Space** (paper 2606.12232), based on correct per-block paired comparisons, accuracy/NFE frontiers, limitations, and source/experiment/agent traces. Use the scientifically supported verdict **not falsified**.
4. **QA and freeze** the public Spaces and qualifying reproduction: official paper eligibility, real execution, per-paper code, logs, environment, links, trace datasets, evidence parity, and organizer deadline (Dec 13, 23:59 Anywhere on Earth = Dec 14, 13:59 Europe/Bucharest). Back up files.

## Do not chase incomplete papers for submission volume

ARFP white-box/JPEG tests require the *actual* author method, appropriate consented face data, a frozen recognition model and a registered threshold. The PRISM teaching simulation is not such evidence. CE/CTC and NBDiff need validated checkpoints/measurements. Submission count is not evidence quality. This checklist does not establish that a Space has been formally accepted.

Official organizer requirements (checked Dec 9): https://huggingface.co/Neurips-2026-MLIntern-Repro — each entry must build on a reproduced paper; the Space must publicly contain an end-to-end script, exact environment, reported and measured numbers, complete logs (including failures), a verified/falsified/inconclusive verdict, and a public agent trace dataset. Modal is an execution qualifier, not a standalone category without a build entry. An accepted form submission is not proof of scientific eligibility.
