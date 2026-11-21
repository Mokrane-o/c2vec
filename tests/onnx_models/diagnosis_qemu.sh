#!/bin/bash
# ONNX -> C -> SVE: compare the C reference and SVE output under AArch64 QEMU.
# The historical filename is retained; this script no longer uses Spike/PK.
#
# From any directory:
#   bash tests/onnx_models/diagnosis_spike.sh
#   MODEL=tinyImageClass MODES=standard bash tests/onnx_models/diagnosis_spike.sh
#   MODEL=vit-layer6.onnx MODES="matmul_only standard" bash tests/onnx_models/diagnosis_spike.sh
#
# Build the converter first with -DVECTOR_BACKEND=SVE -DSEW=32 -DLMUL=1.
# Overrides: BUILD_DIR, ONNX2C, C2SVE, CC, QEMU_AARCH64, QEMU_CPU, OUT_BASE,
#            CFLAGS, LDFLAGS, TEST_ATOL (default 1e-4), TEST_RTOL (default 1e-3).
# QEMU validates correctness; its execution time is not a hardware benchmark.
set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2VEC_ROOT="$(cd "$WORK_DIR/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$C2VEC_ROOT/build}"
ONNX2C="${ONNX2C:-$C2VEC_ROOT/third_party/onnx2c/build/onnx2c}"
C2SVE="${C2SVE:-$BUILD_DIR/c2sve}"
CC="${CC:-aarch64-linux-gnu-gcc}"
QEMU_AARCH64="${QEMU_AARCH64:-qemu-aarch64}"
QEMU_CPU="${QEMU_CPU:-max,sve-default-vector-length=64}"
OUT_BASE="${OUT_BASE:-$WORK_DIR/build_output/sve}"
TEST_ATOL="${TEST_ATOL:-1e-4}"
TEST_RTOL="${TEST_RTOL:-1e-3}"

# These overrides are whitespace-separated compiler/linker arguments.
read -r -a compile_flags <<< "${CFLAGS:--O3 -std=c11 -march=armv8.2-a+sve}"
read -r -a link_flags <<< "${LDFLAGS:--static}"

for tool in "$ONNX2C" "$C2SVE" "$CC" "$QEMU_AARCH64" python3; do
    if ! command -v "$tool" > /dev/null 2>&1; then
        echo "Error: required tool not found: $tool" >&2
        echo "Build c2sve and onnx2c; install gcc-aarch64-linux-gnu and qemu-user." >&2
        exit 1
    fi
done
if [[ "$("$CC" -dumpmachine)" != aarch64* ]]; then
    echo "Error: CC must be an AArch64 compiler (for example aarch64-linux-gnu-gcc)." >&2
    exit 1
fi

models=()
if [[ -n "${MODEL:-}" ]]; then
    target_model="${MODEL%.onnx}"
    if [[ ! -f "$WORK_DIR/$target_model.onnx" ]]; then
        echo "Error: model not found: $WORK_DIR/$target_model.onnx" >&2
        exit 1
    fi
    models+=("$target_model")
else
    for onnx_path in "$WORK_DIR"/*.onnx; do
        [[ -f "$onnx_path" ]] || continue
        models+=("$(basename "$onnx_path" .onnx)")
    done
fi
if [[ ${#models[@]} -eq 0 ]]; then
    echo "Error: no .onnx models found in $WORK_DIR" >&2
    exit 1
fi

# Keep the same isolation sweeps, in a reproducible order, plus full conversion.
# --disable-all-rvv is the existing shared CLI flag, also supported by c2sve.
operations=(conv matmul elementwise maxpool relu sigmoid silu reshape resize slice transpose softmax concat split)
declare -A mode_flags=([standard]="")
default_modes=()
for operation in "${operations[@]}"; do
    mode="${operation}_only"
    mode_flags["$mode"]="--disable-all-rvv=true --enable-$operation=true"
    default_modes+=("$mode")
done
default_modes+=(standard)
read -r -a modes <<< "${MODES:-${default_modes[*]}}"
for mode in "${modes[@]}"; do
    if [[ ! -v "mode_flags[$mode]" ]]; then
        echo "Error: unknown mode '$mode'. Available: ${default_modes[*]}" >&2
        exit 1
    fi
done

mkdir -p "$OUT_BASE"
echo "=========================================================="
echo "Starting c2sve correctness suite (AArch64 QEMU)"
echo "Models: ${models[*]}"
echo "Modes: ${modes[*]}"
echo "QEMU CPU: $QEMU_CPU"
echo "Reports: $OUT_BASE"
echo "=========================================================="

for model in "${models[@]}"; do
    model_safe="$(printf '%s' "$model" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_]/_/g')"
    [[ "$model_safe" =~ ^[a-z_] ]] || model_safe="model_$model_safe"
    test_c="$WORK_DIR/test_${model_safe}.c"
    [[ -f "$test_c" ]] || test_c="$WORK_DIR/test_${model}.c"
    if [[ ! -f "$test_c" ]]; then
        echo "Error: test harness not found for $model (expected test_${model_safe}.c)." >&2
        exit 1
    fi

    model_out="$OUT_BASE/$model"
    mkdir -p "$model_out"
    report_md="$OUT_BASE/${model}_sve_evaluation_report.md"
    scalar_c="$model_out/test_file_c.c"
    staged_test="$model_out/test_${model_safe}_sve.c"
    cat > "$report_md" <<EOF
# c2sve Evaluation Report: $model
**ONNX File:** \`$model.onnx\`  
**Original Test Harness:** \`$(basename "$test_c")\`  
**Execution Timestamp:** $(date -Iseconds)  
**Executor:** AArch64 QEMU, CPU \`$QEMU_CPU\`  
**Comparison:** abs(error) <= $TEST_ATOL + $TEST_RTOL * abs(reference)

QEMU results verify correctness; they do not measure real SVE hardware speedup.

---
EOF

    # Adapt a copy of the existing model-specific harness. The original RVV
    # harnesses remain untouched. They currently print differences but return
    # zero unconditionally, so enforce finite results and tolerances here.
    python3 - "$test_c" "$staged_test" "$TEST_ATOL" "$TEST_RTOL" <<'PY'
import math
from pathlib import Path
import sys

original, destination, atol, rtol = sys.argv[1:]
atol, rtol = float(atol), float(rtol)
if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
    raise SystemExit("TEST_ATOL and TEST_RTOL must be finite, non-negative numbers")
source = Path(original).read_text().replace("RVV", "SVE").replace("rvv", "sve")
if "scalar_output" not in source or "sve_output" not in source or "return 0;" not in source:
    raise SystemExit(f"{original}: expected a comparison harness with scalar_output and rvv_output arrays")
validation = r'''
    size_t sve_mismatches = 0;
    const float *sve_reference = (const float *)scalar_output;
    const float *sve_actual = (const float *)sve_output;
    if (sizeof(scalar_output) != sizeof(sve_output)) {
        fprintf(stderr, "FAIL: scalar and SVE output sizes differ\n");
        return 1;
    }
    for (size_t i = 0; i < sizeof(scalar_output) / sizeof(float); ++i) {
        float reference = sve_reference[i], actual = sve_actual[i];
        float tolerance = C2SVE_TEST_ATOL + C2SVE_TEST_RTOL * fabsf(reference);
        if (!isfinite(reference) || !isfinite(actual) || fabsf(actual - reference) > tolerance) {
            if (sve_mismatches < 5)
                fprintf(stderr, "FAIL output[%zu]: C=%.9g SVE=%.9g\n", i, reference, actual);
            ++sve_mismatches;
        }
    }
    printf("SVE numerical verification: %s (%zu mismatches)\n",
           sve_mismatches ? "FAIL" : "PASS", sve_mismatches);
    return sve_mismatches ? 1 : 0;
'''
prefix, suffix = source.rsplit("return 0;", 1)
Path(destination).write_text(
    f"#define C2SVE_TEST_ATOL {atol:.17e}f\n#define C2SVE_TEST_RTOL {rtol:.17e}f\n"
    + prefix + validation + suffix
)
PY

    echo "[$model] Generating C reference with onnx2c..."
    "$ONNX2C" "$WORK_DIR/$model.onnx" > "$scalar_c"
    "$CC" "${compile_flags[@]}" -fno-tree-vectorize -c "$scalar_c" \
        "-Dentry=${model_safe}_scalar_entry" -o "$model_out/scalar.o"

    test_args=()
    [[ ! -f "$WORK_DIR/cifar10_classes.csv" ]] || test_args+=("$WORK_DIR/cifar10_classes.csv")
    for mode in "${modes[@]}"; do
        mode_out="$model_out/$mode"
        mkdir -p "$mode_out"
        sve_c="$mode_out/test_file_sve.c"
        out_bin="$mode_out/${model}_sve.out"
        read -r -a conversion_flags <<< "${mode_flags[$mode]}"
        echo "[$model/$mode] Converting to SVE..."
        "$C2SVE" -p "$BUILD_DIR" "$scalar_c" -o "$sve_c" "${conversion_flags[@]}" -- -std=c11
        echo "[$model/$mode] Compiling and linking AArch64 test..."
        "$CC" "${compile_flags[@]}" -I "$C2VEC_ROOT/include/utils" -c "$sve_c" \
            "-Dentry=${model_safe}_sve_entry" -o "$mode_out/sve.o"
        "$CC" "${compile_flags[@]}" "${link_flags[@]}" -I "$WORK_DIR" "-DMODEL_NAME=$model_safe" \
            "$staged_test" "$model_out/scalar.o" "$mode_out/sve.o" -lm -o "$out_bin"

        printf '\n## Mode: `%s`\n\n```text\n' "$mode" >> "$report_md"
        echo "[$model/$mode] Executing on QEMU..."
        status=0
        "$QEMU_AARCH64" -cpu "$QEMU_CPU" "$out_bin" "${test_args[@]}" 2>&1 \
            | tee "$mode_out/execution.log" | tee -a "$report_md" || status=$?
        printf '\n```\n\n**Exit status:** %s\n' "$status" >> "$report_md"
        if (( status != 0 )); then
            echo "FAIL: $model/$mode. See $report_md" >&2
            exit "$status"
        fi
    done
    echo "Report saved to: $report_md"
done

echo "All requested SVE modes completed successfully."
