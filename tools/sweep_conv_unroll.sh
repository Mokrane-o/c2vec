#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  tools/sweep_conv_unroll.sh \
    --input <input.c> \
    --out-dir <output_dir> \
    [--c2rvv <path_to_c2rvv>] \
    [--budgets "0 4 8 12 16 20 24 28 32"] \
    [--csv <results.csv>] \
    [--run-cmd "command with {OUT} {BUDGET} {INPUT}"] \
    [-- <extra c2rvv args>...]

Examples:
  tools/sweep_conv_unroll.sh \
    --input .samples/yolo.c \
    --out-dir .samples/sweep \
    --budgets "8 12 16 20 24" \
    -- --disable-all-rvv=true --enable-conv=true

  tools/sweep_conv_unroll.sh \
    --input .samples/yolo.c \
    --out-dir .samples/sweep \
    --run-cmd "make rvv_compilation DIR={OUT}" \
    -- --disable-all-rvv=true --enable-conv=true

Notes:
  - --run-cmd is optional. If omitted, only code generation time is measured.
  - Placeholders for --run-cmd: {OUT}, {BUDGET}, {INPUT}
  - Output CSV columns:
      budget,gen_exit,gen_seconds,out_file,run_exit,run_seconds
EOF
}

now_ns() {
    date +%s%N
}

elapsed_seconds() {
    local start_ns="$1"
    local end_ns="$2"
    awk -v s="$start_ns" -v e="$end_ns" 'BEGIN { printf "%.6f", (e - s) / 1000000000.0 }'
}

C2RVV="./build/c2rvv"
INPUT=""
OUT_DIR=""
CSV_PATH=""
RUN_CMD=""
BUDGETS=(0 4 8 12 16 20 24 28 32)
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --input)
            INPUT="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --c2rvv)
            C2RVV="$2"
            shift 2
            ;;
        --budgets)
            read -r -a BUDGETS <<< "$2"
            shift 2
            ;;
        --csv)
            CSV_PATH="$2"
            shift 2
            ;;
        --run-cmd)
            RUN_CMD="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_ARGS=("$@")
            break
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage
            exit 1
            ;;
    esac
done

if [[ -z "$INPUT" || -z "$OUT_DIR" ]]; then
    echo "Error: --input and --out-dir are required." >&2
    usage
    exit 1
fi

if [[ ! -f "$INPUT" ]]; then
    echo "Error: input file not found: $INPUT" >&2
    exit 1
fi

if [[ ! -x "$C2RVV" ]]; then
    echo "Error: c2rvv executable not found or not executable: $C2RVV" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

if [[ -z "$CSV_PATH" ]]; then
    CSV_PATH="$OUT_DIR/sweep_results.csv"
fi

input_base="$(basename "$INPUT")"
input_stem="${input_base%.*}"

printf 'budget,gen_exit,gen_seconds,out_file,run_exit,run_seconds\n' > "$CSV_PATH"

echo "Running sweep for budgets: ${BUDGETS[*]}"
echo "Input: $INPUT"
echo "Output dir: $OUT_DIR"
echo "CSV: $CSV_PATH"
if [[ -n "$RUN_CMD" ]]; then
    echo "Run command template: $RUN_CMD"
fi

for budget in "${BUDGETS[@]}"; do
    out_file="$OUT_DIR/${input_stem}_rvv_b${budget}.c"

    echo
    echo "=== budget=$budget ==="
    gen_start_ns="$(now_ns)"
    gen_exit=0
    if ! "$C2RVV" "$INPUT" -o "$out_file" --conv-unroll-budget="$budget" "${EXTRA_ARGS[@]}"; then
        gen_exit=$?
    fi
    gen_end_ns="$(now_ns)"
    gen_seconds="$(elapsed_seconds "$gen_start_ns" "$gen_end_ns")"

    run_exit="NA"
    run_seconds="NA"

    if [[ "$gen_exit" -eq 0 && -n "$RUN_CMD" ]]; then
        cmd="$RUN_CMD"
        cmd="${cmd//\{OUT\}/$out_file}"
        cmd="${cmd//\{BUDGET\}/$budget}"
        cmd="${cmd//\{INPUT\}/$INPUT}"

        run_start_ns="$(now_ns)"
        run_exit=0
        if ! bash -lc "$cmd"; then
            run_exit=$?
        fi
        run_end_ns="$(now_ns)"
        run_seconds="$(elapsed_seconds "$run_start_ns" "$run_end_ns")"
    fi

    printf '%s,%s,%s,"%s",%s,%s\n' \
        "$budget" "$gen_exit" "$gen_seconds" "$out_file" "$run_exit" "$run_seconds" >> "$CSV_PATH"

    echo "gen_exit=$gen_exit gen_seconds=$gen_seconds run_exit=$run_exit run_seconds=$run_seconds"
done

echo
echo "Sweep complete. Results written to: $CSV_PATH"
