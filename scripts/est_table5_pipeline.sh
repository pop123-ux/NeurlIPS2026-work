#!/usr/bin/env bash
# EST Table 5: author-exact EST archival audit + matched TFN/MACE on Modal.
# Usage from any subdirectory of pop123-ux/NeurlIPS2026-work:
#   bash scripts/est_table5_pipeline.sh preflight
#   bash scripts/est_table5_pipeline.sh pilot --execute
#   bash scripts/est_table5_pipeline.sh full --execute
#   bash scripts/est_table5_pipeline.sh all --execute
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODE="${1:-preflight}"
if [[ $# -ge 1 ]]; then shift; fi
RUN_CONFIRM="${1:-}"
EST_VOLUME="${EST_VOLUME:-neurips-est-repro-output}"
BASE_VOLUME="${BASE_VOLUME:-neurips-est-controls-output}"
SOURCE_VOLUME="${SOURCE_VOLUME:-neurips-est-private-inputs}"
EST_ZIP="${EST_ZIP:-$ROOT/outputs/est_modal_5seed_results.zip}"
BASE_ZIP="${BASE_ZIP:-$ROOT/outputs/est_modal_controls_5seed.zip}"
EXPECTED_AUTHOR_SHA="39a2d9deb1c7cc08a4c0cc6a804ea97585907bb65344d0d2e503b9c3df71c9e2"

note() { printf '[EST Table 5] %s\n' "$*"; }
die() { printf '[EST Table 5] ERROR: %s\n' "$*" >&2; exit 1; }
usage() {
  cat <<'HELP'
EST Table 5 reproduction commands:
  preflight         No GPU. Check Modal credentials, source volume, local files.
  upload-source     Upload a *privately saved* inputs/est_expressiveness.zip after SHA-256 verification.
  reproduce-est --execute  Re-run the exact author EST ZIP on Modal only if necessary (paid GPU).\n  fetch-est         Download existing original EST Modal result archive to outputs/.
  audit-est         Audit raw EST results; never infer original success from memo alone.
  pilot --execute   Run TFN/MACE 50-epoch/seed0 smoke test on L4 (paid GPU).
  full --execute    Run TFN/MACE 1500 epochs x five seeds x n3,n10 (paid GPU).
  fetch-baselines   Download the complete Modal baseline ZIP to outputs/.
  report            Generate measured Table 5 comparison and audit report.
  all --execute     Fetch original EST, audit, run pilot/full, fetch and report.

Input private volume: neurips-est-private-inputs:/est_expressiveness.zip
Original EST results: neurips-est-repro-output:/est_modal_5seed_results.zip
Baseline results: neurips-est-controls-output:/est_modal_controls_5seed.zip

Overrides: EST_VOLUME BASE_VOLUME SOURCE_VOLUME EST_ZIP BASE_ZIP.
No command uploads public artifacts or publishes the private author ZIP.
HELP
}
need_modal() { command -v modal >/dev/null 2>&1 || die 'Install: python -m pip install "modal>=1,<2"; then modal setup'; }
need_exec() { [[ "$RUN_CONFIRM" == '--execute' ]] || die "Paid GPU action requires explicit --execute (received '${RUN_CONFIRM:-nothing}')"; }
sha_file() { python - "$1" <<'PY'
import hashlib,sys
with open(sys.argv[1],'rb') as f:
 h=hashlib.sha256()
 for part in iter(lambda:f.read(1024*1024),b''): h.update(part)
 print(h.hexdigest())
PY
}
source_check() {
 local p="${1:-$ROOT/inputs/est_expressiveness.zip}"
 [[ -f "$p" ]] || die "Author ZIP not found at $p; download privately from Junyi's email or use already-staged Modal volume."
 [[ "$(sha_file "$p")" == "$EXPECTED_AUTHOR_SHA" ]] || die 'Original author archive SHA-256 mismatch; refusing upload.'
}
fetch_est() {
  need_modal
  if [[ -s "$EST_ZIP" ]]; then note "Existing raw EST ZIP retained: $EST_ZIP"; return; fi
  mkdir -p "$(dirname "$EST_ZIP")"
  note 'Downloading original Modal EST results (not rerunning EST)'
  modal volume get "$EST_VOLUME" /est_modal_5seed_results.zip "$EST_ZIP"
  [[ -s "$EST_ZIP" ]] || die "Expected downloaded EST ZIP missing: $EST_ZIP"
}
fetch_baselines() {
  need_modal
  if [[ -s "$BASE_ZIP" ]]; then note "Existing baseline ZIP retained: $BASE_ZIP"; return; fi
  mkdir -p "$(dirname "$BASE_ZIP")"
  modal volume get "$BASE_VOLUME" /est_modal_controls_5seed.zip "$BASE_ZIP"
  [[ -s "$BASE_ZIP" ]] || die "Expected downloaded baseline ZIP missing: $BASE_ZIP"
}
audit_est() {
  [[ -s "$EST_ZIP" ]] || die "Missing $EST_ZIP; run fetch-est first"
  local args=(--est-zip "$EST_ZIP" --audit-only)
  if [[ -f inputs/est_expressiveness.zip ]]; then args+=(--author-zip inputs/est_expressiveness.zip); fi
  python scripts/est_table5_report.py "${args[@]}"
}
report() {
  [[ -s "$EST_ZIP" ]] || die "Missing $EST_ZIP"
  [[ -s "$BASE_ZIP" ]] || die "Missing $BASE_ZIP; run full --execute then fetch-baselines"
  local dest="${REPORT_DIR:-$ROOT/outputs/table5_report_$(date -u +%Y%m%dT%H%M%SZ)}"
  [[ ! -e "$dest" ]] || die "Output already exists: $dest"
  local args=(--est-zip "$EST_ZIP" --baseline-zip "$BASE_ZIP" --output "$dest")
  if [[ -f inputs/est_expressiveness.zip ]]; then args+=(--author-zip inputs/est_expressiveness.zip); fi
  python scripts/est_table5_report.py "${args[@]}"
  note "Report generated in $dest"
}
preflight() {
  [[ -f tasks/est_baselines.py ]] || die 'Missing tasks/est_baselines.py'
  [[ -f tasks/modal_est_baselines.py ]] || die 'Missing Modal launcher tasks/modal_est_baselines.py'
  [[ -f scripts/est_table5_report.py ]] || die 'Missing report script scripts/est_table5_report.py'
  need_modal
  modal --version
  note 'Inspecting private source volume (does not download author source):'
  local source_inventory\n  source_inventory="$(modal volume ls "$SOURCE_VOLUME")" || die 'Cannot access private source Volume. Run modal setup and check Modal workspace.'\n  printf '%s\\n' "$source_inventory"\n  grep -Fq 'est_expressiveness.zip' <<< "$source_inventory" || die 'Private Modal source Volume is missing est_expressiveness.zip. Use upload-source after checking its SHA-256.'
  note 'Inspecting original EST results volume:'
  modal volume ls "$EST_VOLUME" || die 'Cannot access original EST output Volume.'
  if [[ -f inputs/est_expressiveness.zip ]]; then source_check; note 'Optional locally held author ZIP SHA-256 matches'; fi
  note 'Preflight complete; no GPU train launched.'
}
case "$MODE" in
  help|-h|--help) usage ;;
  preflight) preflight ;;
  upload-source)
    need_modal; source_check
    modal volume put "$SOURCE_VOLUME" inputs/est_expressiveness.zip /est_expressiveness.zip
    note 'Private author ZIP uploaded to the private Volume only.' ;;
  reproduce-est) need_exec; need_modal; modal run tasks/modal_est.py ;;\n  fetch-est) fetch_est ;;
  audit-est) audit_est ;;
  pilot) need_exec; need_modal; modal run tasks/modal_est_baselines.py --pilot ;;
  full) need_exec; need_modal; modal run tasks/modal_est_baselines.py ;;
  fetch-baselines) fetch_baselines ;;
  report) report ;;
  all)
    need_exec
    preflight
    fetch_est
    audit_est
    note 'Running both real GPU stages only after audit and explicit confirmation.'
    modal run tasks/modal_est_baselines.py --pilot
    modal run tasks/modal_est_baselines.py
    fetch_baselines
    report ;;
  *) usage; die "Unknown command: $MODE" ;;
esac