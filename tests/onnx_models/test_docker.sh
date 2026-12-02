#!/bin/bash
# ==============================================================================
# End-to-End ONNX to RISC-V Vector (RVV) Test Suite (Fully General with Logging)
# Usage: ./diagnosis.sh
#     or: MODEL=my_custom_model ./diagnosis.sh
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
        25om25/riscv-toolchain-env:latest \
        bash ./$(basename "${BASH_SOURCE[0]}")
    exit 0
fi

echo "[Container] Building tools..."
cd /workspace/third_party/onnx2c && rm -rf build && mkdir -p build && cd build
cmake .. -DTONNX2C_BUILD_TESTS=OFF && make onnx2c -j$(nproc)

cd /workspace && rm -rf build && mkdir -p build && cd build
cmake .. && make -j$(nproc)

cd "$WORK_DIR"

ONNX2C="/workspace/third_party/onnx2c/build/onnx2c"
C2RVV="/workspace/build/c2rvv"
CC="/opt/riscv/bin/riscv64-unknown-elf-gcc"
SPIKE="/opt/riscv/bin/spike"
PK="/opt/riscv/riscv64-unknown-elf/bin/pk"
RVV_MATH_H="/workspace/include/utils/rvv_math.h"

CFLAGS="-march=rv64gcv_zvfh -mabi=lp64d -O3 -std=c99"
OUT_BASE="$WORK_DIR/test_results"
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
echo "Starting General c2rvv Test Suite"
echo "Target Models: ${MODELS[*]}"
echo "=========================================================="

for model in "${MODELS[@]}"; do
    ONNX_FILE="$WORK_DIR/${model}.onnx"
    MODEL_OUT="$OUT_BASE/$model"
    mkdir -p "$MODEL_OUT"
    
    if [ -f "$RVV_MATH_H" ]; then
        cp "$RVV_MATH_H" "$WORK_DIR/"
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
    
    REPORT_MD="$OUT_BASE/${model}_test_report.md"
    
    echo "----------------------------------------------------------"
    echo "Processing Model: $model"
    echo "----------------------------------------------------------"
    
    # 1. Generate Scalar C code -> [model]_c.c
    SCALAR_C="$WORK_DIR/${model}_c.c"
    echo "[1/4] Running onnx2c -> saving to ${model}_c.c..."
    "$ONNX2C" "$ONNX_FILE" > "$SCALAR_C"
    
    # 2. Generate RVV C code -> [model]_rvv.c
    RVV_C="$WORK_DIR/${model}_rvv.c"
    echo "[2/4] Running c2rvv -> saving to ${model}_rvv.c..."
    "$C2RVV" "$SCALAR_C" -o "$RVV_C"
    
    # 3. Compile Scalar and RVV objects independently with unique entry remapping
    echo "[3/4] Compiling Scalar and RVV Objects..."
    $CC $CFLAGS -c "$SCALAR_C" -Dentry=${model_safe}_scalar_entry -o "$MODEL_OUT/scalar.o"
    $CC $CFLAGS -c "$RVV_C" -Dentry=${model_safe}_rvv_entry -o "$MODEL_OUT/rvv.o"
    
    # 4. Link test harness with BOTH object files into a single comparison binary
    OUT_BIN="$MODEL_OUT/test_file.out"
    echo "[4/4] Linking Test Binary using $(basename "$TEST_C")..."
    $CC $CFLAGS \
        -DMODEL_NAME=${model_safe} \
        -DUSE_RVV \
        "$TEST_C" \
        "$MODEL_OUT/scalar.o" \
        "$MODEL_OUT/rvv.o" \
        -lm -o "$OUT_BIN"
        
    # Execute on Spike + PK and save output cleanly to Markdown report
    echo "  -> Executing on Spike Simulator and saving logs..."
    
    {
        echo "# c2rvv Evaluation Report: $model"
        echo "**ONNX File:** \`${model}.onnx\`"
        echo "**Test Harness:** \`$(basename "$TEST_C")\`"
        echo "**Execution Timestamp:** $(date)"
        echo ""
        echo "---"
        echo ""
        echo "## Model Benchmark Output"
        echo "\`\`\`text"
        
        # Run simulation while capturing output live to both console and report
        if [ -f "$WORK_DIR/cifar10_classes.csv" ]; then
            "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$OUT_BIN" "$WORK_DIR/cifar10_classes.csv"
        else
            "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$OUT_BIN"
        fi
        
        echo "\`\`\`"
    } > "$REPORT_MD"
    
    echo "  ✓ Report saved to: $REPORT_MD"
done

echo "=========================================================="
echo "All general model tests executed successfully!"
echo "=========================================================="