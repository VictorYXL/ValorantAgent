#!/usr/bin/env bash
set -euo pipefail
if (( $# < 3 )); then
    echo "Usage: $0 RECORDINGS ANNOTATIONS.csv OUTPUT [training options]" >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
module="$root/train/va/teachers/navigation"
out="$3"
mkdir -- "$out"
python "$module/prepare_bearing.py" "$1" "$2" "$out/crops"
shift 3
python "$module/train_bearing.py" "$out/crops" "$out/model" "$@"
