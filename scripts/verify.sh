#!/usr/bin/env bash
# One command per verification area, so "which suites do I run" is never
# a memory exercise. Wraps the regression table in CONTRIBUTING.md.
#
# Usage:
#   bash scripts/verify.sh chat      # ingest, themes, prompt, scope, turns, summary, when, gate, floor, options
#   bash scripts/verify.sh chat mcp docs    # several areas, one after the other
#   bash scripts/verify.sh all      # every CPU suite + eval smoke + docs
#   SALT_ENV=salt-next bash scripts/verify.sh all    # the same, in another conda env
#   SALT_PY=/path/to/python bash scripts/verify.sh all  # or under any interpreter
#   SMOKE_BASE=runs/base bash scripts/verify.sh smoke   # compare with a reference run
#
# Areas: chat, engine, salt, dedup, keys, evict, incr, tail, text, prompt, scope, turns, summary,
# when, gate, floor, options, agents, mcp, tools, models, pdf, docs, smoke, vllm, serve, all. `all` covers everything that
# runs on CPU with no server (vllm and serve need a GPU or a running server, run
# them explicitly).
#
# Suites run under the `salt` conda environment when it exists (they need
# its dependencies, e.g. pypdf), else under the current python. SALT_ENV
# names another conda environment and SALT_PY any interpreter, and the
# smoke run follows the same choice. With SMOKE_BASE the smoke output must
# match that run byte for byte, or under the cross-environment rule with
# SMOKE_ACROSS=1.
#
# A suite that cannot run here, for want of a model, a package or the data,
# ends with status 77. It is named as skipped in the last line, and when
# nothing else ran this script ends with 77 too.
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SALT_ENV="${SALT_ENV:-salt}"
PY=(python)
if [ -n "${SALT_PY:-}" ]; then
  if [ ! -x "$SALT_PY" ]; then
    echo "SALT_PY is not an executable python: $SALT_PY" >&2
    exit 2
  fi
  PY=("$SALT_PY")
  PATH="$(dirname "$SALT_PY"):$PATH"
elif command -v conda >/dev/null 2>&1 \
    && conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$SALT_ENV"; then
  PY=(conda run --no-capture-output -n "$SALT_ENV" python)
  SALT_PY="$(conda env list | awk -v n="$SALT_ENV" '$1 == n {print $NF}')/bin/python"
elif [ "$SALT_ENV" != salt ]; then
  echo "no conda environment named $SALT_ENV" >&2
  exit 2
fi
export PATH
[ -n "${SALT_PY:-}" ] && export SALT_PY
# the encoder gains nothing from more threads than these, and on a busy
# machine they spend their time waiting for each other
PY=(env "OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}" "${PY[@]}")

FAILED=()
SKIPPED=()
SEEN="|"
passed=0

run() {
  local label="$1" code=0; shift
  case "$SEEN" in *"|$label|"*) return ;; esac
  SEEN="$SEEN$label|"
  echo "== $label"
  "$@" || code=$?
  case "$code" in
    0) passed=$((passed + 1)) ;;
    77) SKIPPED+=("$label"); echo "-- skipped: $label" ;;
    *) FAILED+=("$label"); echo "-- FAILED: $label" ;;
  esac
}

names() {
  local all
  printf -v all '%s, ' "$@"
  echo "${all%, }"
}

docs_suite() {
  # mkdocs may be on the PATH, or only in the environment of the suites
  if command -v mkdocs >/dev/null 2>&1; then
    mkdocs build --strict
  elif "${PY[@]}" -m mkdocs --version >/dev/null 2>&1; then
    "${PY[@]}" -m mkdocs build --strict
  else
    echo "mkdocs not found. Install it with: pip install -e '.[docs]'"
    return 77
  fi
}

pdf_suite() {
  # pypdf is nondeterministic: believe a failure only when it repeats
  local n
  for n in 1 2 3; do
    if "${PY[@]}" scripts/chat_pdf_regression.py; then return 0; fi
    echo "-- pdf suite attempt $n/3 failed (pypdf nondeterminism, retrying)"
  done
  return 1
}

smoke_suite() {
  local data="${DATA_DIR:-$REPO_ROOT/salt/datasets/longbench/data}"
  local out="$REPO_ROOT/runs/run_$(date +%Y%m%d_%H%M%S)"
  if ! compgen -G "$data/*.jsonl" >/dev/null; then
    echo "no LongBench files in $data. Fetch them with:"
    echo "  python salt/datasets/download_longbench.py"
    return 77
  fi
  MAX_SAMPLES=5 RUN_EVAL=0 OUT_DIR="$out" bash scripts/run_datasets.sh || return 1
  if [ -n "${SMOKE_BASE:-}" ]; then
    "${PY[@]}" scripts/smoke_compare.py "$SMOKE_BASE" "$out" \
      ${SMOKE_ACROSS:+--across}
  fi
}

area_chat()   { run "chat ingest"     "${PY[@]}" scripts/chat_ingest_regression.py
                run "chat themes"     "${PY[@]}" scripts/chat_theme_regression.py
                area_prompt; area_scope; area_turns; area_summary; area_when
                area_gate; area_floor; area_options; }
area_dedup()  { run "near-dup gate"   "${PY[@]}" scripts/chat_dedup_regression.py; }
area_keys()   { run "coverage keys"   "${PY[@]}" scripts/chat_keystab_regression.py; }
area_evict()  { run "session cap"     "${PY[@]}" scripts/chat_evict_regression.py; }
area_incr()   { run "carried caches"  "${PY[@]}" scripts/chat_incremental_regression.py; }
area_tail()   { run "tail exclusion"  "${PY[@]}" scripts/chat_tail_regression.py; }
area_text()   { run "chat text"       "${PY[@]}" scripts/chat_textclean_regression.py; }
area_prompt() { run "typed text"      "${PY[@]}" scripts/chat_prompt_regression.py; }
area_scope()  { run "branch scope"    "${PY[@]}" scripts/chat_scope_regression.py; }
area_turns()  { run "scripted turns"  "${PY[@]}" scripts/chat_turns_regression.py; }
area_summary() { run "summary coverage" "${PY[@]}" scripts/chat_summary_regression.py; }
area_when()   { run "time windows"    "${PY[@]}" scripts/chat_when_regression.py; }
area_gate()   { run "search gate"     "${PY[@]}" scripts/chat_gate_regression.py; }
area_floor()  { run "memory floor"    "${PY[@]}" scripts/chat_floor_regression.py; }
area_options() { run "options page"   "${PY[@]}" scripts/options_regression.py; }
area_agents() { run "agent layer"     "${PY[@]}" scripts/chat_agents_regression.py; }
area_mcp()    { run "mcp server"      "${PY[@]}" scripts/chat_mcp_regression.py; }
area_tools()  { run "chat tools"      "${PY[@]}" scripts/chat_tools_regression.py; }
area_models() { run "model loading"   "${PY[@]}" scripts/chat_models_regression.py; }
area_pdf()    { run "pdf ingestion"   pdf_suite; }
area_salt()   { run "salt command"    "${PY[@]}" scripts/salt_command_regression.py
                run "fixed selection" "${PY[@]}" scripts/selection_regression.py; }
area_smoke()  { run "eval smoke"      smoke_suite; }
area_docs()   { run "mkdocs strict"   docs_suite; area_options; }
area_engine() { area_chat; area_salt; area_smoke; }
area_vllm()   { run "vllm backend"    "${PY[@]}" scripts/chat_vllm_regression.py; }
area_serve()  { run "serving"         "${PY[@]}" scripts/chat_serve_regression.py; }
area_all()    { area_text; area_keys; area_chat; area_dedup; area_evict
                area_incr; area_tail; area_agents; area_mcp; area_tools; area_models; area_pdf
                area_salt; area_smoke; area_docs; }

[ "$#" -gt 0 ] || set -- --help
for area in "$@"; do
  case "$area" in
    chat|engine|salt|dedup|keys|evict|incr|tail|text|prompt|scope|turns|summary|when|gate|floor|options|agents|mcp|tools|models|pdf|docs|smoke|vllm|serve|all) ;;
    *)
      awk 'NR == 1 { next } !/^#/ { exit } { sub(/^# ?/, ""); print }' "$0"
      case "$area" in -h|--help) ;; *)
        echo
        echo "unknown area: $area. Nothing was run." >&2 ;;
      esac
      exit 2 ;;
  esac
done
for area in "$@"; do "area_$area"; done

echo
skipped=""
[ "${#SKIPPED[@]}" -eq 0 ] || skipped="skipped: $(names "${SKIPPED[@]}")"
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "verify: FAILED - $(names "${FAILED[@]}")${skipped:+ ($skipped)}"
  exit 1
elif [ "$passed" -eq 0 ]; then
  echo "verify: nothing was tested, $skipped"
  exit 77
fi
echo "verify: ${skipped:+green, }${skipped:-all green}"
