#!/bin/bash
# ==============================================================================
# End-to-End ONNX to RISC-V Vector (RVV) Test Suite (Fully General)
# Uses container-compiled tools and container-side Spike/PK execution.
# Usage: ./diagnosis.sh
#     or: MODEL=my_custom_model ./diagnosis.sh
# ==============================================================================
set -e

# Base Directories & Paths
WORK_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
C2VEC_ROOT="$WORK_DIR/../.."

# If we are not already inside the Docker container, handle setup and re-launch
if [ -z "$DOCKER_CONTAINER" ]; then
    echo "=========================================================="
    echo "[1/3] Initializing Git Submodules..."
    echo "=========================================================="
    cd "$C2VEC_ROOT"
    git submodule update --init --recursive
    cd "$WORK_DIR"

    echo ""
    echo "=========================================================="
    echo "[2/3] Launching Test Suite Inside Docker Container..."
    echo "=========================================================="
    docker run --rm -it \
        -v "$C2VEC_ROOT:/workspace" \
        -w "/workspace/$(realpath --relative-to="$C2VEC_ROOT" "$WORK_DIR")" \
        -e DOCKER_CONTAINER=1 \
        -e MODEL="$MODEL" \
        25om25/riscv-toolchain-env:latest \
        bash ./$(basename "${BASH_SOURCE[0]}")
        
    echo ""
    echo "=========================================================="
    echo "[3/3] Host Execution Complete!"
    echo "=========================================================="
    exit 0
fi

# ==============================================================================
# CONTAINER-SIDE EXECUTION (Build Tools + Runtime: Spike & PK)
# ==============================================================================

echo "=========================================================="
echo "[Container] Cleaning stale build artifacts and building tools..."
echo "=========================================================="

# 1. Clean and build onnx2c (disabling tests to avoid FP16 target errors)
cd /workspace/third_party/onnx2c
rm -rf build
mkdir -p build && cd build
cmake .. -DTONNX2C_BUILD_TESTS=OFF
make onnx2c -j$(nproc)

# 2. Clean and build c2rvv
cd /workspace
rm -rf build
mkdir -p build && cd build
cmake ..
make -j$(nproc)

cd "$WORK_DIR"

# Point directly to the container-built binaries
ONNX2C="/workspace/third_party/onnx2c/build/onnx2c"
C2RVV="/workspace/build/c2rvv"
CC="/opt/riscv/bin/riscv64-unknown-elf-gcc"
SPIKE="/opt/riscv/bin/spike"
PK="/opt/riscv/riscv64-unknown-elf/bin/pk"
RVV_MATH_H="/workspace/include/utils/rvv_math.h"

# Verify that binaries exist before running
if [ ! -f "$ONNX2C" ] || [ ! -f "$C2RVV" ]; then
    echo "Error: Binaries failed to build!"
    exit 1
fi

# Compilation Flags
CFLAGS="-march=rv64gcv_zvfh -mabi=lp64d -O3 -std=c99"
OUT_BASE="$WORK_DIR/test_results"
mkdir -p "$OUT_BASE"

# Determine Models to Test Dynamically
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

# Comprehensive Operation Modes (Isolation sweeps)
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

echo "=========================================================="
echo "Starting c2rvv General Test Suite (Per-Model .md Reports)"
echo "Target Models: ${MODELS[*]}"
echo "=========================================================="
echo ""

for model in "${MODELS[@]}"; do
    ONNX_FILE="$WORK_DIR/${model}.onnx"
    MODEL_OUT="$OUT_BASE/$model"
    mkdir -p "$MODEL_OUT"
    
    # Copy rvv_math.h into the model output directory
    if [ -f "$RVV_MATH_H" ]; then
        cp "$RVV_MATH_H" "$MODEL_OUT/"
    fi
    
    # Normalize model name for C identifiers (replace '-' with '_')
    model_safe=$(echo "$model" | tr '[:upper:]' '[:lower:]' | tr '-' '_')
    
    # Universal general test harness (single file used for all models)
    TEST_C="$WORK_DIR/harness.c"
    if [ ! -f "$TEST_C" ]; then
        echo "Error: Universal test harness not found at $TEST_C!"
        exit 1
    fi
    
    # Initialize model-specific Markdown report
    REPORT_MD="$OUT_BASE/${model}_evaluation_report.md"
    
    echo "----------------------------------------------------------"
    echo "Processing Model: $model"
    echo "----------------------------------------------------------"
    
    # Step 1: Generate Scalar C code -> [model]_c.c
    SCALAR_C="$WORK_DIR/${model}_c.c"
    echo "[1/4] Running onnx2c -> saving to ${model}_c.c..."
    "$ONNX2C" "$ONNX_FILE" > "$SCALAR_C"
    
    # Step 2: Compile Scalar Object independently with symbol remapping
    echo "[2/4] Compiling Scalar Object..."
    $CC $CFLAGS -c "$SCALAR_C" -Dentry=${model_safe}_scalar_entry -o "$MODEL_OUT/scalar.o"
    
    # Initialize report file header
    {
        echo "# c2rvv Evaluation Report: $model"
        echo "**ONNX File:** \`${model}.onnx\`"
        echo "**Test Harness:** \`$(basename "$TEST_C")\`"
        echo "**Execution Timestamp:** $(date)"
        echo ""
        echo "---"
        echo ""
    } > "$REPORT_MD"

    # Step 3: Loop through each isolation sweep mode
    for mode in "${!OP_MODES[@]}"; do
        RVV_C="$WORK_DIR/${model}_rvv.c"
        OUT_BIN="$MODEL_OUT/test_file_$mode.out"
        
        echo "  -> Mode [Sweep]: $mode"
        
        # Transpile C to RVV C
        "$C2RVV" "$SCALAR_C" -o "$RVV_C" ${OP_MODES[$mode]}
        
        # Compile RVV Object independently with symbol remapping
        $CC $CFLAGS -c "$RVV_C" -Dentry=${model_safe}_rvv_entry -o "$MODEL_OUT/rvv.o"
        
        # Link universal harness with both isolated object files
        $CC $CFLAGS \
            -DMODEL_NAME=${model_safe} \
            -DMODEL_NAME_STR="\"${model} [$mode]\"" \
            "$TEST_C" \
            "$MODEL_OUT/scalar.o" \
            "$MODEL_OUT/rvv.o" \
            -lm -o "$OUT_BIN"
        
        # Run on Spike + PK, stream live to terminal, and log to report
        echo "  -> Executing on Spike [$mode]:"
        {
            echo "## Mode: \`$mode\`"
            echo "\`\`\`text"
            if [ -f "$WORK_DIR/cifar10_classes.csv" ]; then
                "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$OUT_BIN" "$WORK_DIR/cifar10_classes.csv"
            else
                "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$OUT_BIN"
            fi
            echo "\`\`\`"
            echo ""
        } >> "$REPORT_MD"
        
        # Also mirror live output to console
        tail -n +2 <( {
            echo "## Mode: \`$mode\`"
            echo "\`\`\`text"
            if [ -f "$WORK_DIR/cifar10_classes.csv" ]; then
                "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$OUT_BIN" "$WORK_DIR/cifar10_classes.csv"
            else
                "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$OUT_BIN"
            fi
            echo "\`\`\`"
            echo ""
        } )
    done
    
    # Step 4: Run Final Standard Mode (Full conversion)
    STANDARD_RVV="$WORK_DIR/${model}_rvv.c"
    STANDARD_BIN="$MODEL_OUT/${model}_standard.out"
    
    echo "  -> Mode [Final Standard]: standard (full conversion)"
    "$C2RVV" "$SCALAR_C" -o "$STANDARD_RVV"
    
    if [ -f "$RVV_MATH_H" ]; then
        cp "$RVV_MATH_H" "$WORK_DIR/"
    fi
    
    $CC $CFLAGS -c "$STANDARD_RVV" -Dentry=${model_safe}_rvv_entry -o "$MODEL_OUT/rvv.o"
    $CC $CFLAGS \
        -DMODEL_NAME=${model_safe} \
        -DMODEL_NAME_STR="\"${model} [Standard]\"" \
        "$TEST_C" \
        "$MODEL_OUT/scalar.o" \
        "$MODEL_OUT/rvv.o" \
        -lm -o "$STANDARD_BIN"
    
    echo "  -> Executing Standard Build on Spike:"
    {
        echo "## Mode: \`standard\` (Full Conversion)"
        echo "\`\`\`text"
        if [ -f "$WORK_DIR/cifar10_classes.csv" ]; then
            "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$STANDARD_BIN" "$WORK_DIR/cifar10_classes.csv"
        else
            "$SPIKE" --isa=rv64gcv_zvfh "$PK" "$STANDARD_BIN"
        fi
        echo "\`\`\`"
        echo ""
    } >> "$REPORT_MD"
    
    echo "  ✓ Report saved to: $REPORT_MD"
done

echo "=========================================================="
echo "All sweep modes and standard builds executed successfully!"
echo "=========================================================="