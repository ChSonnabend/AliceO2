#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODEL=${1:-${SCRIPT_DIR}/net.onnx}
if [[ ! -f $MODEL ]]; then
  echo "sofie-inference-test: model not found: $MODEL" >&2
  exit 2
fi

TESTER=${SOFIE_INFERENCE_TEST_BINARY:-${SCRIPT_DIR}/o2-test-gpu-sofie-inference}

# The model is compiled for the host with a C++20 compiler
COMPILER=${SOFIE_INFERENCE_TEST_CPU_COMPILER:-g++}
echo "sofie-inference-test: cpu, compiler $COMPILER"

exec "$TESTER" \
  --model "$MODEL" \
  --backend cpu \
  --compiler "$COMPILER" \
  --expected-input-elements "${SOFIE_INFERENCE_TEST_EXPECTED_INPUTS:-246}" \
  --expected-output-elements "${SOFIE_INFERENCE_TEST_EXPECTED_OUTPUTS:-7}"
