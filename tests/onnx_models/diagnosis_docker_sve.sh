#!/bin/bash
# Compare scalar C and ARM SVE under AArch64 QEMU in Docker.
# Run all ONNX models, or select one by name with or without the .onnx suffix.
#   ./diagnosis_docker_sve.sh
#   MODEL=vit-layer6.onnx ./diagnosis_docker_sve.sh
#   MODEL=tinyImageClass QEMU_CPU=max ./diagnosis_docker_sve.sh

set -euo pipefail

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2VEC_ROOT="$(cd "$WORK_DIR/../.." && pwd)"
QEMU_CPU="${QEMU_CPU:-max}"

if [[ -z "${DOCKER_CONTAINER:-}" ]]; then
    echo "[Host] Initializing Git submodules..."
    git -C "$C2VEC_ROOT" submodule update --init --recursive

    echo "[Host] Launching the SVE diagnostic suite in Docker..."
    tty_args=()
    if [[ -t 0 && -t 1 ]]; then
        tty_args=(-it)
    fi
    docker run --rm "${tty_args[@]}" \
        -v "$C2VEC_ROOT:/workspace" \
        -w "/workspace/${WORK_DIR#"$C2VEC_ROOT"/}" \
        -e DOCKER_CONTAINER=1 \
        -e MODEL="${MODEL:-}" \
        -e QEMU_CPU="$QEMU_CPU" \
        -e CMAKE_BUILD_PARALLEL_LEVEL \
        -e GIT_CONFIG_COUNT=2 \
        -e GIT_CONFIG_KEY_0=safe.directory \
        -e GIT_CONFIG_VALUE_0=/workspace/third_party/onnx2c \
        -e GIT_CONFIG_KEY_1=safe.directory \
        -e GIT_CONFIG_VALUE_1=/workspace/third_party/onnx2c/benchmark \
        25om25/sve-toolchain-env:latest \
        bash "./$(basename "${BASH_SOURCE[0]}")"
    exit 0
fi

cd "$WORK_DIR"

MODELS=()
if [[ -n "${MODEL:-}" ]]; then
    target_model="${MODEL%.onnx}"
    if [[ ! -f "$WORK_DIR/$target_model.onnx" ]]; then
        echo "Error: Model '$target_model.onnx' not found in$WORK_DIR" >&2
        exit 1
    fi
    MODELS+=("$target_model")
else
    for onnx_path in "$WORK_DIR"/*.onnx; do
        [[ -f "$onnx_path" ]] || continue
        MODELS+=("$(basename "$onnx_path" .onnx)")
    done
fi

if (( ${#MODELS[@]} == 0 )); then
    echo "Error: No ONNX models found in $WORK_DIR" >&2
    exit 1
fi

CC=aarch64-linux-gnu-gcc
QEMU=qemu-aarch64
for tool in cmake "$CC" "$QEMU"; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Error: Required tool not found: $tool" >&2
        exit 1
    fi
done

echo "[Container] Building onnx2c and c2sve..."
BUILD_ROOT="$(mktemp -d)"
trap 'rm -rf -- "$BUILD_ROOT"' EXIT
ONNX2C_BUILD="$BUILD_ROOT/onnx2c"
SVE_BUILD="$BUILD_ROOT/c2sve"

cmake -S "$C2VEC_ROOT/third_party/onnx2c" -B "$ONNX2C_BUILD" -DTONNX2C_BUILD_TESTS=OFF
cmake --build "$ONNX2C_BUILD" --target onnx2c --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"
cmake -S "$C2VEC_ROOT" -B "$SVE_BUILD" \
    -DVECTOR_BACKEND=SVE \
    -DBUILD_TESTING=OFF \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$SVE_BUILD" --target c2sve --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-$(nproc)}"

ONNX2C="$ONNX2C_BUILD/onnx2c"
C2SVE="$SVE_BUILD/c2sve"
CFLAGS=(-march=armv8.2-a+sve -O3 -std=c99)
SVE_INC_DIRS=(-I"$SVE_BUILD" -I"$C2VEC_ROOT/include/utils" -I"$C2VEC_ROOT/include" -I"$WORK_DIR")
OUT_BASE="$WORK_DIR/test_results_sve_diagnosis"

# c2sve and c2rvv share the --disable-all-rvv option.
declare -A OP_MODES

OP_MODES["conv_only"]="--disable-all-rvv=true --enable-conv=true"
OP_MODES["matmul_only"]="--disable-all-rvv=true --enable-matmul=true"
OP_MODES["elementwise_only"]="--disable-all-rvv=true --enable-elementwise=true"
OP_MODES["maxpool_only"]="--disable-all-rvv=true --enable-maxpool=true"
OP_MODES["relu_only"]="--disable-all-rvv=true --enable-relu=true"
OP_MODES["sigmoid_only"]="--disable-all-rvv=true --enable-sigmoid=true"
OP_MODES["silu_only"]="--disable-all-rvv=true --enable-silu=true"
OP_MODES["reshape_only"]="--disable-all-rvv=true --enable-reshape=true"
OP_MODES["resize_only"]="--disable-all-rvv=true --enable-resize=true"
OP_MODES["slice_only"]="--disable-all-rvv=true --enable-slice=true"
OP_MODES["transpose_only"]="--disable-all-rvv=true --enable-transpose=true"
OP_MODES["softmax_only"]="--disable-all-rvv=true --enable-softmax=true"
OP_MODES["concat_only"]="--disable-all-rvv=true --enable-concat=true"
OP_MODES["split_only"]="--disable-all-rvv=true --enable-split=true"

# Deterministic execution order
OP_ORDER=(
    conv_only
    matmul_only
    elementwise_only
    maxpool_only
    relu_only
    sigmoid_only
    silu_only
    reshape_only
    resize_only
    slice_only
    transpose_only
    softmax_only
    concat_only
    split_only
)

test_args=()
if [[ -f "$WORK_DIR/cifar10_classes.csv" ]]; then
    test_args+=("$WORK_DIR/cifar10_classes.csv")
fi

run_qemu() {
    local binary="$1"
    local mode="$2"
    local report="$3"
    local status=0

    echo "  -> Executing on QEMU [$mode, CPU$QEMU_CPU]..."
    printf '## Mode: `%s`\n\n```text\n' "$mode" >> "$report"
    "$QEMU" -cpu "$QEMU_CPU" "$binary" "${test_args[@]}" 2>&1 | tee -a "$report" \vert{}\vert{} status=$?
    printf '\n```\n\n**Exit status:** %s\n\n' "$status" >> "$report"

    if (( status != 0 )); then
        echo "Warning: QEMU run exited with status $status in mode '$mode'. See $report" >&2
    fi
    return 0
}

echo "Starting ARM SVE diagnostics for: ${MODELS[*]}"
echo "QEMU CPU: $QEMU_CPU"

for model in "${MODELS[@]}"; do
    model_safe="$(printf '%s' "$model" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9_]/_/g')"
    if [[ "$model_safe" =~ ^[0-9] ]]; then
        model_safe="model_$model_safe"
    fi

    TEST_C="$WORK_DIR/test_${model_safe}.c"
    if [[ ! -f "$TEST_C" ]]; then
        TEST_C="$WORK_DIR/test_${model}.c"
    fi
    if [[ ! -f "$TEST_C" ]]; then
        echo "Error: No test harness found for '$model'. Expected test_${model_safe}.c or test_${model}.c." >&2
        exit 1
    fi

    MODEL_OUT="$OUT_BASE/$model"
    SCALAR_C="$MODEL_OUT/${model}_c.c"
    SCALAR_OBJ="$MODEL_OUT/scalar.o"
    REPORT_MD="$MODEL_OUT/${model}_sve_evaluation_report.md"
    mkdir -p "$MODEL_OUT"

    echo ""
    echo "Processing $model with $(basename "$TEST_C")"
    {
        printf '# ARM SVE Evaluation Report: %s\n\n' "$model"
        printf '**ONNX File:** `%s.onnx`  \n' "$model"
        printf '**Test Harness:** `%s`  \n' "$(basename "$TEST_C")"
        printf '**QEMU CPU:** `%s`  \n' "$QEMU_CPU"
        printf '**Execution Timestamp:** %s\n\n---\n\n' "$(date -Iseconds)"
    } > "$REPORT_MD"

    echo "[1/4] Converting ONNX to scalar C..."
    "$ONNX2C" "$WORK_DIR/$model.onnx" > "$SCALAR_C"

    echo "[2/4] Compiling the scalar reference..."
    "$CC" "${CFLAGS[@]}" -fno-tree-vectorize "${SVE_INC_DIRS[@]}" -c "$SCALAR_C" \
        "-Dentry=${model_safe}_scalar_entry" -o "$SCALAR_OBJ"

    echo "[3/4] Running SVE operation isolation sweeps..."
    for mode in "${OP_ORDER[@]}" standard; do
        conversion_flags=()
        if [[ "$mode" == standard ]]; then
            echo "[4/4] Running the standard SVE conversion..."
        else
            read -r -a conversion_flags <<< "${OP_MODES[$mode]}"
        fi

        MODE_OUT="$MODEL_OUT/$mode"
        SVE_C="$MODE_OUT/${model}_sve.c"
        SVE_OBJ="$MODE_OUT/sve.o"
        OUT_BIN="$MODE_OUT/test_file.out"
        mkdir -p "$MODE_OUT"

        echo "  -> Converting and compiling [$mode]..."
        "$C2SVE" -p "$SVE_BUILD" "$SCALAR_C" -o "$SVE_C" "${conversion_flags[@]}" -- -std=c99
        "$CC" "${CFLAGS[@]}" "${SVE_INC_DIRS[@]}" -c "$SVE_C" \
            "-Dentry=${model_safe}_sve_entry" -o "$SVE_OBJ"
        "$CC" "${CFLAGS[@]}" "${SVE_INC_DIRS[@]}" -static "-DMODEL_NAME=$model_safe" \
            "$TEST_C" "$SCALAR_OBJ" "$SVE_OBJ" -lm -o "$OUT_BIN"

        run_qemu "$OUT_BIN" "$mode" "$REPORT_MD"
    done

    echo "Report saved to: $REPORT_MD"
done

echo "All SVE isolation sweeps and standard builds completed."