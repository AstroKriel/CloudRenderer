#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

## numba keeps compiled functions next to the source, and cannot read them once a module they use is renamed
find src -type f \( -name "*.nbi" -o -name "*.nbc" \) -delete

echo "cleared the numba cache; the next run compiles the functions again"

## .
