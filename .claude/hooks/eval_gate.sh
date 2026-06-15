#!/usr/bin/env bash
# Stop-hook NOTIFIER for the AGORA_KG refactor's per-phase evaluation.
#
# A Stop hook fires on EVERY turn-end. This gate is a no-op unless the main
# session signalled a completed phase by writing the sentinel file
# .claude/eval/PHASE_DONE (line 1 = phase number, remaining lines = touched files).
#
# DESIGN (revised — see plan: to-split-up-this-velvet-papert.md):
#   The hook does NOT run the evaluation itself. Spawning `claude -p` from inside a
#   hook in a live session is a known-broken path (empty output, exit 0; bug #38774),
#   and `type: "agent"` hooks are not allowed on the Stop event. So instead this hook
#   acts as a NOTIFIER: when a phase sentinel is present it exits 2 (with asyncRewake
#   configured in settings.json) to WAKE the main Claude Code agent, handing it the
#   phase number + file list. The agent then spawns a real evaluation subagent (via the
#   Agent tool, which works reliably) and writes findings to .claude/eval/phase-<n>.md.
#
# It records a pending-marker log and stamps the sentinel as consumed so the same phase
# is only announced once.

set -euo pipefail

ROOT="${CLAUDE_PROJECT_DIR:-/Users/vthakur/Desktop/AGORA_KG}"
EVAL_DIR="$ROOT/.claude/eval"
SENTINEL="$EVAL_DIR/PHASE_DONE"

# Gate: nothing to do unless a phase was just completed.
[ -f "$SENTINEL" ] || exit 0

PHASE="$(head -n1 "$SENTINEL" | tr -dc '0-9')"
FILES="$(tail -n +2 "$SENTINEL")"
LOG="$EVAL_DIR/phase-${PHASE:-unknown}.md"

# Consume the sentinel immediately so this phase is announced exactly once.
rm -f "$SENTINEL"

# Leave a pending marker; the main agent overwrites this with the real evaluation.
{
  echo "# Phase $PHASE evaluation"
  echo "_Boundary detected $(date -u +%Y-%m-%dT%H:%M:%SZ) — files: $(echo "$FILES" | tr '\n' ' ')_"
  echo
  echo "_Status: PENDING — awaiting evaluation subagent spawned by the main session._"
} > "$LOG"

# Wake the main agent (asyncRewake + exit 2). stderr is surfaced to the model as the
# rewake message; keep it short and actionable.
{
  echo "PHASE_EVAL_DUE phase=$PHASE log=$LOG"
  echo "Spawn an evaluation subagent (Haiku) to compare these files against the monolith"
  echo "for behavior drift + logic-quality notes, then write findings to $LOG :"
  echo "$FILES"
} >&2
exit 2
