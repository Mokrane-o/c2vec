#!/bin/bash
# ==============================================================================
# End-to-End ONNX to ARM SVE Test Suite (Fully General with Logging)
# Usage: ./diagnosis_sve.sh
#     or: MODEL=my_custom_model ./diagnosis_sve.sh
# ==============================================================================
set -e

WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2VEC_ROOT="$WORK_DIR/../.."

if [ -z "$DOCKER_CONTAINER" ]; then
    cd "$C2VEC_ROOT" && git submodule update --init --recursive && cd "$WORK_DIR"
    docker run --rm -it \
        -v "$C2VEC_ROOT:/workspace" \
        -w "/workspace/$(realpath --relative-to="$C2VEC_ROOT" "$WORK_DIR")" \
        -e DOCKER_CONTAINER=1 \
        -e MODEL="$MODEL" \
        -e QEMU_CPU="${QEMU_CPU:-max}" \
        25om25/sve-toolchain-env:latest \
        bash ./$(basename "${BASH_SOURCE[0]}")
    exit 0
fi

echo "[Container] Building tools..."
cd /workspace/third_party/onnx2c && rm -rf build && mkdir -p build && cd build
cmake .. -DTONNX2C_BUILD_TESTS=OFF && make onnx2c -j$(nproc)

cd /workspace && rm -rf build_sve
cmake -S . -B build_sve -DVECTOR_BACKEND=SVE
make -C build_sve -j"$(nproc)"

cd "$WORK_DIR"

ONNX2C="/workspace/third_party/onnx2c/build/onnx2c"
C2SVE="/workspace/build_sve/c2sve"
if [ ! -f "$C2SVE" ] && [ -f "/workspace/build_sve/c2rvv" ]; then
    C2SVE="/workspace/build_sve/c2rvv"
fi

CC="aarch64-linux-gnu-gcc"
QEMU="qemu-aarch64"
QEMU_CPU="${QEMU_CPU:-max}"
SVE_MATH_H="/workspace/include/utils/sve_math.h"

CFLAGS="-march=armv8.2-a+sve -O3 -std=c99"
LDFLAGS="-static"
OUT_BASE="$WORK_DIR/test_results_sve"
mkdir -p "$OUT_BASE"

# Dynamically discover all models or target the requested one via MODEL=...
MODELS=()
if [ -n "$MODEL" ]; then
    target_model="${MODEL%.onnx}"
    if [ -f "$WORK_DIR/${target_model}.onnx" ]; then
        MODELS+=("$target_model")
    else
        echo "Error: Specified model '${target_model}.onnx' not found in $WORK_DIR!"
        exit 1
    fi
else
    for onnx_path in "$WORK_DIR"/*.onnx; do
        if [ -f "$onnx_path" ]; then
            MODELS+=($(basename "$onnx_path" .onnx))
        fi
    done
fi

if [ ${#MODELS[@]} -eq 0 ]; then
    echo "Error: No .onnx models found to test!"
    exit 1
fi

echo "=========================================================="
echo "Starting General ARM SVE Test Suite"
echo "Target Models: ${MODELS[*]}"
echo "QEMU CPU Model: $QEMU_CPU"
echo "=========================================================="

for model in "${MODELS[@]}"; do
    ONNX_FILE="$WORK_DIR/${model}.onnx"
    MODEL_OUT="$OUT_BASE/$model"
    mkdir -p "$MODEL_OUT"

    if [ -f "$SVE_MATH_H" ]; then
        cp "$SVE_MATH_H" "$WORK_DIR/"
    fi

    model_safe=$(echo "$model" | tr '[:upper:]' '[:lower:]' | tr '-' '_')

    # Automatically detect model-specific test harness (e.g., test_vit_layer6.c or test_vit_layer6)
    TEST_C=""
    for candidate in "$WORK_DIR/test_${model_safe}.c" "$WORK_DIR/test_${model}.c" "$WORK_DIR/test_${model_safe}" "$WORK_DIR/test_${model}"; do
        if [ -f "$candidate" ]; then
            TEST_C="$candidate"
            break
        fi
    done

    if [ -z "$TEST_C" ]; then
        echo "Error: Could not find a test file matching test_${model_safe}.c or test_${model}.c in $WORK_DIR!"
        exit 1
    fi

    REPORT_MD="$OUT_BASE/${model}_sve_test_report.md"

    echo "----------------------------------------------------------"
    echo "Processing Model: $model"
    echo "----------------------------------------------------------"

    # 1. Generate Scalar C code -> [model]_c.c
    SCALAR_C="$WORK_DIR/${model}_c.c"
    echo "[1/4] Running onnx2c -> saving to ${model}_c.c..."
    "$ONNX2C" "$ONNX_FILE" > "$SCALAR_C"

    # 2. Generate SVE C code -> [model]_sve.c
    SVE_C="$WORK_DIR/${model}_sve.c"
    echo "[2/4] Running SVE vectorizer -> saving to ${model}_sve.c..."
    "$C2SVE" "$SCALAR_C" -o "$SVE_C"

    # 3. Compile Scalar and SVE objects independently with unique entry remapping
    echo "[3/4] Compiling Scalar and SVE Objects..."
    $CC $CFLAGS -c "$SCALAR_C" -Dentry=${model_safe}_scalar_entry -o "$MODEL_OUT/scalar.o"
    $CC $CFLAGS -c "$SVE_C" -Dentry=${model_safe}_sve_entry -o "$MODEL_OUT/sve.o"

    # 4. Link test harness with BOTH object files into a single static comparison binary
    OUT_BIN="$MODEL_OUT/test_file.out"
    echo "[4/4] Linking Test Binary using $(basename "$TEST_C")..."
    $CC $CFLAGS \
        -DMODEL_NAME=${model_safe} \
        "$TEST_C" \
        "$MODEL_OUT/scalar.o" \
        "$MODEL_OUT/sve.o" \
        -lm $LDFLAGS -o "$OUT_BIN"

    # Execute on QEMU user-mode and save output cleanly to Markdown report
    echo "  -> Executing on QEMU ($QEMU_CPU) and saving logs..."

    {
        echo "# ARM SVE Evaluation Report: $model"
        echo "**ONNX File:** \`${model}.onnx\`"
        echo "**Test Harness:** \`$(basename "$TEST_C")\`"
        echo "**QEMU CPU:** \`$QEMU_CPU\`"
        echo "**Execution Timestamp:** $(date)"
        echo ""
        echo "---"
        echo ""
        echo "## Model Benchmark Output"
        echo "\`\`\`text"

        # Run QEMU user-mode while capturing output live to both console and report
        if [ -f "$WORK_DIR/cifar10_classes.csv" ]; then
            "$QEMU" -cpu "$QEMU_CPU" "$OUT_BIN" "$WORK_DIR/cifar10_classes.csv"
        else
            "$QEMU" -cpu "$QEMU_CPU" "$OUT_BIN"
        fi

        echo "\`\`\`"
    } > "$REPORT_MD"

    echo "  ✓ Report saved to: $REPORT_MD"
done

echo "=========================================================="
echo "All general SVE model tests executed successfully!"
echo "=========================================================="