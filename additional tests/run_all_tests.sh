#!/usr/bin/env bash
set -euo pipefail
export QT_QPA_PLATFORM=offscreen

printf '\n[1/2] Suíte completa espelhada + testes adicionais\n'
python -m pytest -q "additional tests"

printf '\n[2/2] Matriz de 24 testes do fileops.py\n'
python "additional tests/run_fileops_24.py" --repo .
