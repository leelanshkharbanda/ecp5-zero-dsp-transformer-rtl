#!/usr/bin/env bash
# Source this file from Bash or Zsh before running an experiment.
if [[ -n "${ZSH_VERSION:-}" ]]; then
    ENV_SCRIPT="${(%):-%x}"
elif [[ -n "${BASH_VERSION:-}" ]]; then
    ENV_SCRIPT="${BASH_SOURCE[0]}"
else
    printf 'tools/env.sh requires Bash or Zsh\n' >&2
    return 1 2>/dev/null || exit 1
fi
RESEARCH_ROOT="$(cd -- "$(dirname -- "$ENV_SCRIPT")/.." && pwd)"
unset ENV_SCRIPT

if [[ -d "$RESEARCH_ROOT/.tools/oss-cad-suite/bin" ]]; then
    export PATH="$RESEARCH_ROOT/.tools/oss-cad-suite/bin:$PATH"
fi

if [[ -x "$RESEARCH_ROOT/.tools/venv/bin/python" ]]; then
    export VIRTUAL_ENV="$RESEARCH_ROOT/.tools/venv"
    export PATH="$VIRTUAL_ENV/bin:$PATH"
fi

export PYTHONNOUSERSITE=1
