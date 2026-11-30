#!/usr/bin/env bash
# run_agent.sh — the single command that runs the biomedical data analysis agent.
#
#   ./run_agent.sh <dataset> "<objective>" [report_name] [budget_minutes]
#
#   dataset        folder name under data/ (must contain dataset.json + DATA.md)
#   objective      the user's goal, in plain language
#   report_name    default: generated_report_<dataset>  (e.g. generated_report_1)
#   budget_minutes training-time budget for any learned model (default 15)
#
# Example:
#   ./run_agent.sh pbmc_multiome "Find the cell populations in this sample ..." generated_report_1
#
# The agent (Claude Code, headless) reads AGENTS.md + .agents/skills/, then
# inspects the data, identifies the analytical challenges, writes an analysis
# plan, runs and evaluates the analyses, and writes reports/<report_name>.md (+ .pdf).
# Everything it produces goes to outputs/<run_id>/ (plan: analysis_plan.md,
# decisions: decisions.jsonl, transcript: agent_transcript.jsonl).
#
# Environment overrides: PYTHON (interpreter), CLAUDE_MODEL (default claude-sonnet-5-5).
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -lt 2 ]; then
  sed -n '2,20p' "$0"; exit 1
fi
DATASET="$1"; OBJECTIVE="$2"
REPORT="${3:-generated_report_${DATASET}}"
BUDGET="${4:-15}"
RUN_ID="$(basename "$REPORT")_${DATASET}"
OUT="outputs/${RUN_ID}"
PY="${PYTHON:-$(command -v python3 || command -v python)}"
export PYTORCH_ENABLE_MPS_FALLBACK=1

[ -f "data/${DATASET}/dataset.json" ] || { echo "data/${DATASET}/dataset.json missing — run: cd data/${DATASET} && $PY prepare.py"; exit 1; }
command -v claude >/dev/null || { echo "Claude Code CLI ('claude') not found on PATH"; exit 1; }
# A repeated run never mixes with an earlier one: move the earlier attempt aside.
if [ -e "$OUT" ] || [ -e "reports/${REPORT}.md" ]; then
  PREV="outputs/_previous/${RUN_ID}_$(date '+%Y%m%d_%H%M%S')"
  mkdir -p "$PREV"
  [ -e "$OUT" ] && mv "$OUT" "$PREV/outputs"
  for ext in md pdf; do [ -e "reports/${REPORT}.${ext}" ] && mv "reports/${REPORT}.${ext}" "$PREV/"; done
  echo "Previous attempt moved to $PREV"
fi
mkdir -p "$OUT" "reports/$(dirname "$REPORT")"

DEVICE="$("$PY" -c 'import sys; sys.path.insert(0, "tools")
try:
    from common import get_device; print(get_device())
except ImportError:
    print("cpu (torch not installed: learned integration unavailable)")')"
cat > "$OUT/objective.md" <<EOF
# Run ${RUN_ID}
- dataset: data/${DATASET}
- objective: ${OBJECTIVE}
- report: reports/${REPORT}.md
- training budget: ${BUDGET} minutes
- device: ${DEVICE}
- agent model: ${CLAUDE_MODEL:-claude-sonnet-5-5}
- started: $(date '+%Y-%m-%d %H:%M:%S')
EOF

PROMPT="Follow AGENTS.md exactly. You are running unattended; do not ask questions.
Dataset folder: data/${DATASET}
User objective: \"${OBJECTIVE}\"
Run id: ${RUN_ID}
Output folder (every tool --out goes under it): ${OUT}
Analysis plan to write: ${OUT}/analysis_plan.md
Report to write: reports/${REPORT}.md (and export reports/${REPORT}.pdf)
Training budget for learned models: ${BUDGET} minutes (sum of --max-minutes over all train.py runs).
Compute device the tools will use: ${DEVICE}.
Python interpreter for every tool call: ${PY}   (e.g. ${PY} tools/inspect_data.py --data data/${DATASET} --out ${OUT})"

MODEL="${CLAUDE_MODEL:-claude-sonnet-5-5}"
MODEL_ARGS=(--model "$MODEL")

echo "=== agent run ${RUN_ID} | model ${MODEL} | device ${DEVICE} | budget ${BUDGET} min ==="
echo "    transcript: ${OUT}/agent_transcript.jsonl"
# The agent may run shell commands and edit files inside this project without
# asking (it is unattended). It is instructed not to modify tools/.
claude -p "$PROMPT" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
  --output-format stream-json --verbose \
  --permission-mode acceptEdits \
  --allowedTools "Bash,Read,Write,Edit,Glob,Grep" \
  | "$PY" tools/show_progress.py "${OUT}/agent_transcript.jsonl"

# Safety nets: summary files and PDF exist even if the agent skipped a step.
"$PY" tools/run_summary.py --out "$OUT" >/dev/null 2>&1 || true
if [ -f "reports/${REPORT}.md" ]; then
  "$PY" tools/export_report.py "reports/${REPORT}.md" || true
else
  echo "WARNING: the agent did not write reports/${REPORT}.md"
fi
[ -f "$OUT/analysis_plan.md" ] || echo "WARNING: the agent did not write $OUT/analysis_plan.md"

echo "Report: reports/${REPORT}.md   Plan: ${OUT}/analysis_plan.md   Decisions: ${OUT}/decisions.jsonl"
