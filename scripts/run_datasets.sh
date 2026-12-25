#!/usr/bin/env bash
# Compress every LongBench dataset that exists at the data path, then optionally
# evaluate the compressed outputs. Selector defaults to coverage (CELF); set
# SELECTOR=legacy for the heuristic trie_select selector.
#
# Per-dataset routing:
#   passage_count, passage_retrieval_en  -> --synthetic  (paragraph-unit adapter)
#   lcc, repobench-p                     -> --code       (coverage only; prose path under legacy)
#   trec, triviaqa, samsum               -> few-shot bypass (automatic, no flag)
#   everything else                      -> standard prose
#
# Usage:
#   bash scripts/run_datasets.sh                             # coverage (CELF), vLLM eval
#   SELECTOR=legacy bash scripts/run_datasets.sh             # legacy trie_select selector
#   MAX_SAMPLES=5 RUN_EVAL=0 bash scripts/run_datasets.sh    # quick smoke test, compress only
#   EVAL_BACKEND=hf bash scripts/run_datasets.sh             # score with the HF backend
#   SALT_DEVICE=cpu bash scripts/run_datasets.sh             # compress without a GPU
#   SALT_PY=/path/to/python bash scripts/run_datasets.sh     # under any interpreter
#
# It runs under the conda environment salt, else under the python on the
# PATH, such as that of an active venv. SALT_ENV names another conda
# environment, and then no other python is tried. Without a GPU it
# compresses on the CPU and leaves the scoring out. Without vLLM it scores
# with the HF backend.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SELECTOR="${SELECTOR:-coverage}"          # coverage (CELF, default) | legacy
DATA_DIR="${DATA_DIR:-$REPO_ROOT/salt/datasets/longbench/data}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/runs/run_$(date +%Y%m%d_%H%M%S)}"
BUDGET="${BUDGET:-0.20}"
GPU_ASKED="${GPU:-}"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES-0}}"  # the first card this shell may use, or GPU=1 for another
GPU="${GPU%%,*}"
SALT_DEVICE="${SALT_DEVICE:-}"            # cuda | cpu, empty = cuda when there is a card
MAX_SAMPLES="${MAX_SAMPLES:-}"            # empty = full dataset
SALT_ENV="${SALT_ENV:-salt}"
SALT_PY="${SALT_PY:-}"
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
RUN_EVAL="${RUN_EVAL:-}"                  # 1 | 0, empty = 1 when there is a card
EVAL_BACKEND="${EVAL_BACKEND:-}"          # vllm | hf, empty = vllm when it is installed
MAX_INPUT_LEN="${MAX_INPUT_LEN:-14000}"   # cap so a 24 GB GPU does not OOM on the 128k window

# The 16 English LongBench tasks (matches salt/datasets/download_longbench.py).
LONGBENCH_EN=(narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa musique
              gov_report qmsum multi_news trec triviaqa samsum
              passage_count passage_retrieval_en lcc repobench-p)
SYNTH_SET=" passage_count passage_retrieval_en "
CODE_SET=" lcc repobench-p "

case "$SELECTOR" in coverage|legacy) ;; *)
  echo "ERROR: SELECTOR must be coverage|legacy, got '$SELECTOR'" >&2; exit 1;; esac

case "$SALT_DEVICE" in ""|cuda|cpu) ;; *)
  echo "ERROR: SALT_DEVICE must be cuda|cpu, got '$SALT_DEVICE'" >&2; exit 1;; esac
case "$EVAL_BACKEND" in ""|vllm|hf) ;; *)
  echo "ERROR: EVAL_BACKEND must be vllm|hf, got '$EVAL_BACKEND'" >&2; exit 1;; esac

has() {
  "$1" -c 'import sys
from importlib.util import find_spec
sys.exit(None in map(find_spec, sys.argv[1:]))' "${@:2}" 2>/dev/null
}
if [ -n "$SALT_PY" ]; then
  command -v "$SALT_PY" >/dev/null || {
    echo "ERROR: python not found: $SALT_PY" >&2; exit 1; }
  pythons=("$SALT_PY")
else
  pythons=(python python3)
  if command -v conda >/dev/null 2>&1 || [ "$SALT_ENV" != salt ]; then
    conda_base="$(conda info --base 2>/dev/null || true)"
    pythons=("$conda_base/envs/$SALT_ENV/bin/python" "${pythons[@]}")
  fi
  [ "$SALT_ENV" = salt ] || pythons=("${pythons[0]}")
fi
SALT_PY=""
for py in "${pythons[@]}"; do
  if has "$py" torch transformers; then SALT_PY="$(command -v "$py")"; break; fi
done
[ -n "$SALT_PY" ] || {
  echo "ERROR: no python with torch and transformers, tried: ${pythons[*]}" >&2
  echo "Activate the environment SALT is installed in, or name its python:" >&2
  echo "  SALT_PY=/path/to/python bash scripts/run_datasets.sh" >&2; exit 1; }

[ -d "$DATA_DIR" ] || { echo "ERROR: data dir not found: $DATA_DIR" >&2
  echo "Build it with: $SALT_PY salt/datasets/download_longbench.py" >&2; exit 1; }

card=1
if [ "$SALT_DEVICE" != cuda ]; then
  CUDA_VISIBLE_DEVICES="$GPU" "$SALT_PY" -c 'import sys, torch
sys.exit(not torch.cuda.is_available())' || card=0
fi
if [ -z "$SALT_DEVICE" ]; then
  SALT_DEVICE=cuda
  if [ "$card" = 0 ]; then
    [ -z "$GPU_ASKED" ] || {
      echo "ERROR: no CUDA GPU $GPU found. To compress on the CPU:" >&2
      echo "  SALT_DEVICE=cpu bash scripts/run_datasets.sh" >&2; exit 1; }
    SALT_DEVICE=cpu
    echo "no CUDA GPU found: compressing on the CPU, which is slower"
  fi
fi
if [ -z "$RUN_EVAL" ]; then
  RUN_EVAL=1
  [ "$SALT_DEVICE" = cuda ] || { RUN_EVAL=0; echo "scoring needs a GPU and is left out"; }
fi
vllm_loads() { "$SALT_PY" -c 'import vllm' >/dev/null 2>&1; }
if [ -z "$EVAL_BACKEND" ]; then
  EVAL_BACKEND=hf
  if [ "$RUN_EVAL" != 1 ]; then
    ! has "$SALT_PY" vllm || EVAL_BACKEND=vllm
  elif [ "$card" = 0 ]; then
    echo "scoring on the CPU, which is slow"
  elif vllm_loads; then
    EVAL_BACKEND=vllm
  else
    echo "vLLM does not load here: scoring with the HF backend, which is slower"
  fi
elif [ "$EVAL_BACKEND" = vllm ] && [ "$RUN_EVAL" = 1 ]; then
  [ "$card" = 1 ] || {
    echo "ERROR: EVAL_BACKEND=vllm needs a CUDA GPU and none was found" >&2; exit 1; }
  vllm_loads || {
    echo "ERROR: vLLM does not load under $SALT_PY" >&2
    echo "  install it:  pip install -e '.[vllm]'" >&2
    echo "  or score with the HF backend:  EVAL_BACKEND=hf bash scripts/run_datasets.sh" >&2
    exit 1; }
fi

mkdir -p "$OUT_DIR"
echo "python: $SALT_PY"
echo "selector: $SELECTOR"
echo "data:   $DATA_DIR"
echo "output: $OUT_DIR"
echo "budget: $BUDGET   device: $SALT_DEVICE   gpu: $GPU   max_samples: ${MAX_SAMPLES:-full}"
echo

samples_flag=()
[ -n "$MAX_SAMPLES" ] && samples_flag=(--max-samples "$MAX_SAMPLES")

n_run=0; n_skip=0
for ds in "${LONGBENCH_EN[@]}"; do
  data="$DATA_DIR/$ds.jsonl"
  if [ ! -f "$data" ]; then
    echo "-- skip $ds (not at path)"; n_skip=$((n_skip + 1)); continue
  fi
  # --code is coverage-only; under legacy, code datasets take the prose path.
  if [[ "$SYNTH_SET" == *" $ds "* ]]; then
    flags=(--synthetic)
  elif [[ "$CODE_SET" == *" $ds "* && "$SELECTOR" == coverage ]]; then
    flags=(--code)
  else
    flags=()
  fi

  echo "== $ds  ($SELECTOR, ${flags[*]:-prose}) =="
  CUDA_VISIBLE_DEVICES="$GPU" "$SALT_PY" -m salt.compress \
    --data "$data" --output "$OUT_DIR/$ds.jsonl" \
    --selector "$SELECTOR" \
    --device "$SALT_DEVICE" --token-budget-pct "$BUDGET" \
    ${flags[@]+"${flags[@]}"} ${samples_flag[@]+"${samples_flag[@]}"} || {
    echo "ERROR: stopped at $ds, which did not come out whole. The datasets after it are not compressed." >&2
    exit 1; }
  n_run=$((n_run + 1))
done

echo
echo "compressed $n_run dataset(s), skipped $n_skip  ->  $OUT_DIR"

eval_flags=(--backend "$EVAL_BACKEND" --data-dir "$OUT_DIR" --model "$MODEL"
            --gpu "$GPU" --max-input-len "$MAX_INPUT_LEN")
score_later() {
  echo "  $SALT_PY eval.py ${eval_flags[*]}"
  echo "  $SALT_PY scripts/longbench_categories.py $OUT_DIR/eval_all.json"
}

if [ "$RUN_EVAL" = "1" ] && [ "$n_run" -gt 0 ]; then
  echo
  echo "== eval ($EVAL_BACKEND, $MODEL) =="
  [ "$card" = 1 ] || eval_flags+=(--device cpu)
  "$SALT_PY" eval.py "${eval_flags[@]}" || {
    echo "ERROR: not every task is scored. The compressed files and the scores so far are kept. To score the rest (--backend hf does without vLLM):" >&2
    eval_flags+=(--skip-existing); score_later >&2; exit 1; }
  echo "scores -> $OUT_DIR/eval_all.json"

  echo
  echo "== LongBench category summary =="
  "$SALT_PY" scripts/longbench_categories.py "$OUT_DIR/eval_all.json"
else
  echo "eval skipped (RUN_EVAL=$RUN_EVAL). To score later, on a GPU:"
  score_later
fi
