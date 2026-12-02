
#!/bin/bash
# ==============================================================================
# End-to-End ONNX to RISC-V Vector (RVV) Diagnostic Test Suite
#
# Features:
#   - Docker-based reproducible compilation
#   - Automatic ONNX model discovery
#   - Automatic model-specific test harness detection
#   - Individual RVV operation isolation sweeps
#   - Final standard RVV conversion
#   - Scalar vs RVV comparison on Spike/PK
#   - Live terminal logging and Markdown evaluation reports
#
# Usage:
#   ./diagnosis.sh
#   MODEL=vit-layer6 ./diagnosis.sh
#   MODEL=mlp_mixer_10.onnx ./diagnosis.sh
#   MODEL=tinyImageClass.onnx ./diagnosis.sh
# ==============================================================================

set -euo pipefail

# ==============================================================================
# 1. DIRECTORIES AND DOCKER SETUP
# ==============================================================================

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2VEC_ROOT="$(cd "$WORK_DIR/../.." && pwd)"

if [ -z "${DOCKER_CONTAINER:-}" ]; then

    echo "=========================================================="
    echo "[1/3] Initializing Git Submodules..."
    echo "=========================================================="

    cd "$C2VEC_ROOT"
    git submodule update --init --recursive

    echo ""
    echo "=========================================================="
    echo "[2/3] Launching Test Suite Inside Docker..."
    echo "=========================================================="

    docker run --rm -it \
        -v "$C2VEC_ROOT:/workspace" \
        -w "/workspace/$(realpath --relative-to="$C2VEC_ROOT" "$WORK_DIR")" \
        -e DOCKER_CONTAINER=1 \
        -e MODEL="${MODEL:-}" \
        25om25/riscv-toolchain-env:latest \
        bash "./$(basename "${BASH_SOURCE[0]}")"

    echo ""
    echo "=========================================================="
    echo "[3/3] Host Execution Complete!"
    echo "=========================================================="

    exit 0
fi

# ==============================================================================
# 2. BUILD ONNX2C AND C2RVV
# ==============================================================================

echo "=========================================================="
echo "[Container] Building onnx2c and c2rvv..."
echo "=========================================================="

# Build onnx2c
cd /workspace/third_party/onnx2c

rm -rf build
mkdir -p build
cd build

cmake .. -DTONNX2C_BUILD_TESTS=OFF
make onnx2c -j"$(nproc)"

# Build c2rvv
cd /workspace

rm -rf build
mkdir -p build
cd build

cmake ..
make -j"$(nproc)"

cd "$WORK_DIR"

# ==============================================================================
# 3. TOOLCHAIN CONFIGURATION
# ==============================================================================

ONNX2C="/workspace/third_party/onnx2c/build/onnx2c"
C2RVV="/workspace/build/c2rvv"

CC="/opt/riscv/bin/riscv64-unknown-elf-gcc"
SPIKE="/opt/riscv/bin/spike"
PK="/opt/riscv/riscv64-unknown-elf/bin/pk"

RVV_MATH_H="/workspace/include/utils/rvv_math.h"

CFLAGS=(
    -march=rv64gcv_zvfh
    -mabi=lp64d
    -O3
    -std=c99
    -I"$WORK_DIR"
    -I"/workspace/include/utils"
)

OUT_BASE="$WORK_DIR/test_results"
mkdir -p "$OUT_BASE"

# Verify required tools
for tool in "$ONNX2C" "$C2RVV" "$CC" "$SPIKE" "$PK"; do
    if [ ! -f "$tool" ]; then
        echo "Error: Required tool not found: $tool"
        exit 1
    fi
done

# ==============================================================================
# 4. DISCOVER ONNX MODELS
# ==============================================================================

MODELS=()

if [ -n "${MODEL:-}" ]; then

    target_model="${MODEL%.onnx}"

    if [ -f "$WORK_DIR/${target_model}.onnx" ]; then
        MODELS+=("$target_model")
    else
        echo "Error: Model '${target_model}.onnx' not found!"
        exit 1
    fi

else

    for onnx_path in "$WORK_DIR"/*.onnx; do
        if [ -f "$onnx_path" ]; then
            MODELS+=("$(basename "$onnx_path" .onnx)")
        fi
    done

fi

if [ "${#MODELS[@]}" -eq 0 ]; then
    echo "Error: No ONNX models found!"
    exit 1
fi

# ==============================================================================
# 5. RVV OPERATION ISOLATION MODES
# ==============================================================================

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

# ==============================================================================
# 6. SPIKE EXECUTION AND REPORT LOGGING
# ==============================================================================

run_spike() {

    local binary="$1"
    local mode="$2"
    local report="$3"

    echo "  -> Executing on Spike [$mode]..."

    {
        echo "## Mode: \`$mode\`"
        echo '```text'

        if [ -f "$WORK_DIR/cifar10_classes.csv" ]; then

            "$SPIKE" --isa=rv64gcv_zvfh \
                "$PK" \
                "$binary" \
                "$WORK_DIR/cifar10_classes.csv"

        else

            "$SPIKE" --isa=rv64gcv_zvfh \
                "$PK" \
                "$binary"

        fi

        echo '```'
        echo ""

    } 2>&1 | tee -a "$report"
}

# ==============================================================================
# 7. RUN DIAGNOSTICS FOR EACH MODEL
# ==============================================================================

echo "=========================================================="
echo "Starting c2rvv Diagnostic Test Suite"
echo "Target Models: ${MODELS[*]}"
echo "=========================================================="

for model in "${MODELS[@]}"; do

    ONNX_FILE="$WORK_DIR/${model}.onnx"
    MODEL_OUT="$OUT_BASE/$model"

    mkdir -p "$MODEL_OUT"

    # Normalize model name for C identifiers
    model_safe=$(echo "$model" \
        | tr '[:upper:]' '[:lower:]' \
        | sed 's/[^a-z0-9_]/_/g')

    # --------------------------------------------------------------------------
    # Automatically detect model-specific test harness
    # --------------------------------------------------------------------------

    TEST_C=""

    for candidate in \
        "$WORK_DIR/test_${model_safe}.c" \
        "$WORK_DIR/test_${model}.c"; do

        if [ -f "$candidate" ]; then
            TEST_C="$candidate"
            break
        fi

    done

    if [ -z "$TEST_C" ]; then

        echo "Error: No test harness found for model '$model'!"
        echo "Expected one of:"
        echo "  test_${model_safe}.c"
        echo "  test_${model}.c"

        exit 1
    fi

    # --------------------------------------------------------------------------
    # Prepare model-specific output files
    # --------------------------------------------------------------------------

    SCALAR_C="$WORK_DIR/${model}_c.c"
    RVV_C="$WORK_DIR/${model}_rvv.c"

    SCALAR_OBJ="$MODEL_OUT/scalar.o"
    RVV_OBJ="$MODEL_OUT/rvv.o"

    REPORT_MD="$OUT_BASE/${model}_evaluation_report.md"

    if [ -f "$RVV_MATH_H" ]; then
        cp "$RVV_MATH_H" "$MODEL_OUT/"
    fi

    echo ""
    echo "----------------------------------------------------------"
    echo "Processing Model: $model"
    echo "Test Harness: $(basename "$TEST_C")"
    echo "----------------------------------------------------------"

    # --------------------------------------------------------------------------
    # Step 1: Generate scalar C
    # --------------------------------------------------------------------------

    echo "[1/4] Converting ONNX to Scalar C..."

    "$ONNX2C" "$ONNX_FILE" > "$SCALAR_C"

    # --------------------------------------------------------------------------
    # Step 2: Compile scalar object
    # --------------------------------------------------------------------------

    echo "[2/4] Compiling Scalar Object..."

    "$CC" "${CFLAGS[@]}" \
        -c "$SCALAR_C" \
        -Dentry="${model_safe}_scalar_entry" \
        -o "$SCALAR_OBJ"

    # --------------------------------------------------------------------------
    # Initialize Markdown report
    # --------------------------------------------------------------------------

    {
        echo "# c2rvv Evaluation Report: $model"
        echo ""
        echo "**ONNX File:** \`${model}.onnx\`"
        echo "**Test Harness:** \`$(basename "$TEST_C")\`"
        echo "**Execution Timestamp:** $(date)"
        echo ""
        echo "---"
        echo ""

    } > "$REPORT_MD"

    # --------------------------------------------------------------------------
    # Step 3: Run individual RVV operation sweeps
    # --------------------------------------------------------------------------

    echo "[3/4] Running RVV Operation Isolation Sweeps..."

    for mode in "${OP_ORDER[@]}"; do

        OUT_BIN="$MODEL_OUT/test_file_${mode}.out"

        echo ""
        echo "  -> Mode [Sweep]: $mode"

        # Convert scalar C to RVV C
        read -r -a mode_flags <<< "${OP_MODES[$mode]}"

        "$C2RVV" "$SCALAR_C" \
            -o "$RVV_C" \
            "${mode_flags[@]}"

        # Compile RVV object
        "$CC" "${CFLAGS[@]}" \
            -c "$RVV_C" \
            -Dentry="${model_safe}_rvv_entry" \
            -o "$RVV_OBJ"

        # Link scalar + RVV + model-specific harness
        "$CC" "${CFLAGS[@]}" \
            -DMODEL_NAME="$model_safe" \
            -DUSE_RVV \
            "$TEST_C" \
            "$SCALAR_OBJ" \
            "$RVV_OBJ" \
            -lm \
            -o "$OUT_BIN"

        # Execute once and log to terminal + report
        run_spike "$OUT_BIN" "$mode" "$REPORT_MD"

    done

    # --------------------------------------------------------------------------
    # Step 4: Final standard RVV conversion
    # --------------------------------------------------------------------------

    echo ""
    echo "[4/4] Running Final Standard RVV Conversion..."

    STANDARD_BIN="$MODEL_OUT/${model}_standard.out"

    "$C2RVV" "$SCALAR_C" -o "$RVV_C"

    "$CC" "${CFLAGS[@]}" \
        -c "$RVV_C" \
        -Dentry="${model_safe}_rvv_entry" \
        -o "$RVV_OBJ"

    "$CC" "${CFLAGS[@]}" \
        -DMODEL_NAME="$model_safe" \
        -DUSE_RVV \
        "$TEST_C" \
        "$SCALAR_OBJ" \
        "$RVV_OBJ" \
        -lm \
        -o "$STANDARD_BIN"

    run_spike "$STANDARD_BIN" "standard" "$REPORT_MD"

    echo ""
    echo "  Report saved to: $REPORT_MD"

done

# ==============================================================================
# 8. COMPLETION
# ==============================================================================

echo ""
echo "=========================================================="
echo "All RVV isolation sweeps and standard builds completed!"
echo "=========================================================="
