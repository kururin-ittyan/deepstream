#!/usr/bin/env bash
# deepstream host tests (verification layer 1: host only), plus the
# shape-mismatch compile rejection check and the pure-Python training
# reproducibility check (regenerated header must match the bundled one).
set -euo pipefail
cd "$(dirname "$0")/.."
CXX="${CXX:-g++}"
CXXFLAGS="-std=c++11 -Wall -Wextra -Werror -O1 -Isrc"
if [ "${DEEPSTREAM_SANITIZE:-0}" = "1" ]; then
  CXXFLAGS="$CXXFLAGS -fsanitize=address,undefined -fno-sanitize-recover=all"
fi
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT
"$CXX" $CXXFLAGS tests/host_test.cpp -o "$OUT/host_test"
"$OUT/host_test"
if "$CXX" $CXXFLAGS -fsyntax-only tests/invalid_shape.cpp 2>"$OUT/invalid.log"; then
  echo "FAIL: tests/invalid_shape.cpp compiled but must be rejected" >&2
  exit 1
fi
echo "invalid_shape.cpp correctly rejected"
python3 deep-study-stream/train_mlp.py --out "$OUT/model_xor.h" >"$OUT/train.log"
cat "$OUT/train.log"
cmp examples/DeepDoNano/model_xor.h "$OUT/model_xor.h"
echo "generated model header reproducible (byte-identical)"
