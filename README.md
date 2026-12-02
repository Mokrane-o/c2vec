# c2rvv

c2vec is a Clang-based tool that transforms C code into RISC-V Vector (RVV) or Arm SVE intrinsics code, built as `c2rvv` or `c2sve`. It is designed as a component of the [onnx2c](https://github.com/kraiskil/onnx2c) project, which converts ONNX neural network models to efficient C code for embedded systems.

## Functionality

c2rvv analyzes C source code using Clang's AST (Abstract Syntax Tree) and identifies patterns that can be vectorized using RISC-V Vector extensions. It supports transformation of:

- **Matrix Multiplication**: Optimizes nested loops for matrix operations using RVV intrinsics
- **Convolution Operations**: Transforms convolution kernels into vectorized RVV code
- **Element-wise Operations**: Vectorizes element-wise arithmetic and mathematical functions
- **General Loops**: Applies RVV optimizations to suitable loop constructs

The tool uses pattern detection to identify computational kernels and generates corresponding RVV intrinsic calls, significantly improving performance on RISC-V processors with vector extensions.

## Features

- Automatic detection of vectorizable patterns in C code
- Generation of RISC-V Vector (RVV) intrinsics
- **Configurable RVV Support**: Supports all SEW/LMUL combinations (16m1, 32m8, 64m2, etc.)
- Modular generator architecture with specialized intrinsic classes
- Support for multiple operation types (matmul, conv, elementwise)
- Integration with Clang toolchain for robust AST analysis
- Command-line interface for easy integration into build systems

## Build-time backend selection

Choose the backend when configuring CMake. Both executables use the same AST
analysis, operation detectors, factory, operation generators, filters, and output
options. RVV remains the default.

```bash
# RISC-V Vector
cmake -S . -B build-rvv -DVECTOR_BACKEND=RVV -DSEW=32 -DLMUL=1
cmake --build build-rvv -j2
./build-rvv/c2rvv input.c -o output_rvv.c -- -std=c11

# Arm SVE
cmake -S . -B build-sve -DVECTOR_BACKEND=SVE -DSEW=32 -DLMUL=1
cmake --build build-sve -j2
./build-sve/c2sve input.c -o output_sve.c -- -std=c11
```

There is no runtime `--target` option. Use separate build directories to keep
both executables. The converter builds and runs on the host; compiling its
output requires the corresponding target compiler.

`MatMulGenerator` and the other operation generators inherit `VectorGenerator`,
an alias selected at build time for `RVVGenerator` or `SVEGenerator`. The original
RVV generator stays intact; SVE has its own independent support base. The SVE
helpers emit native [Arm ACLE SVE intrinsics](https://arm-software.github.io/acle/main/acle.html#sve-intrinsics),
including predicated loads/stores, multiply-accumulate, reductions, and
vector-length-independent loops. The output boundary also lowers intrinsic
strings still constructed directly by specialized generators and function
transformers. Missing intrinsic mappings produce an error.

The SVE build uses the same `SEW` choices (16, 32, 64) as RVV. Configure `LMUL=1`:
SVE has no RVV-style register groups and gets its lane count at runtime. The
RVV-specific doubled-LMUL convolution optimization uses the generic convolution
path in the SVE build. Operation recognition and its existing limitations are
shared between both builds.

FP32/FP64 matmul emits ACLE intrinsics directly, including strided loads, and
does not need a custom support header. Generated files include `sve_math.h`
only when they use runtime helpers (for example, transcendental functions or
FP16 support). That header is copied into the SVE build directory. For files
that use it:

```bash
aarch64-linux-gnu-gcc -O2 -march=armv8-a+sve -I build-sve -c output_sve.c
```

Link with `-lm` when using mathematical helpers. SVE transcendental helpers
(exp, sigmoid, SiLU, trigonometric functions, etc.) call scalar libm for active
lanes; they do not yet provide RVV's vector approximations. Arithmetic and
matrix kernels emit SVE directly; performance and floating-point rounding can
differ between architectures.

Run the shared-pipeline SVE regression test with:

```bash
python3 tests/sve/test_sve.py --tool ./build-sve/c2sve --rvv-tool ./build-rvv/c2rvv --clang clang-14
```

The test compiles against real Clang ACLE headers and compares generated matmul,
convolution, arithmetic, activation, softmax, transpose, and slice kernels with
scalar references using a portable lane model at 128-, 256-, 512-, and 2048-bit
vector widths. It also checks operation filters and backend-specific output.
The lane model does not replace execution or performance testing on SVE hardware.

## Installation of necessary compilers
```bash
sudo apt update
sudo apt install -y build-essential cmake pkg-config wget gnupg lsb-release

wget -qO- https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor | sudo tee /usr/share/keyrings/llvm.gpg >/dev/null
echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] http://apt.llvm.org/$(lsb_release -cs)/ llvm-toolchain-$(lsb_release -cs)-14 main" | sudo tee /etc/apt/sources.list.d/llvm-14.list >/dev/null
sudo apt update
sudo apt install -y clang-14 libclang-14-dev llvm-14-dev
```


## RVV Configuration

c2rvv supports all RISC-V Vector (RVV) configurations through CMake:

```bash
cd build
cmake .. -DSEW=32 -DLMUL=4  # Example: 32-bit elements, 4x vector length
make -j"$(nproc)"
```

Note: `SEW`/`LMUL` configure the RVV intrinsics that c2rvv emits. They do not
change the host Clang frontend target used to parse the input C file.
For source files that contain `_Float16` (for example fp16 onnx2c outputs),
you must pass frontend flags via `--extra-arg` so Clang accepts `_Float16`.

**Supported Configurations:**
- **SEW** (Selected Element Width): 16, 32, 64 bits
- **LMUL** (Length Multiplier): 1, 2, 4, 8
- **All combinations supported**: 16m1, 16m2, 32m1, 32m2, 32m4, 32m8, 64m1, 64m2, 64m4, 64m8

**Default Configuration:**
```bash
cmake ..  # Uses SEW=32 and LMUL=1
```

## Requirements

- Clang and LLVM (version 12+ recommended)
- CMake (3.13+)
- RISC-V toolchain (for compilation of generated code)

## Building

```bash
mkdir build
cd build
cmake ..  # Uses the default RVV configuration: SEW=32, LMUL=1
make
```

**Alternative: Pre-configured build**
```bash
cmake .. -DSEW=32 -DLMUL=2  # 32-bit elements, 2x vector length
make
```

**Configuration Options:**
- `SEW`: Selected Element Width (16, 32, 64)
- `LMUL`: Length Multiplier (1, 2, 4, 8)

This will produce the `c2rvv` executable configured for your target RVV implementation.

**Check the current confeguration:**
grep -E 'SEW|LMUL|RVV' /home/humble/onnx2c/c2rvv/build/CMakeCache.txt

## Usage

```bash
c2rvv input.c -o output.c
```

Pass `--verbose` to print conversion progress and status messages. When no
output file is specified, generated C is still written to stdout.

```bash
./c2rvv ../.samples/c_codes/*.c -o ../.samples/rvv_codes/%_rvv.c
```

Where:
- `input.c`: Input C source file to transform
- `output.c`: Output file with RVV-optimized code

Optional operation toggles (all default to enabled):

```bash
c2rvv input.c -o output.c \
	--enable-conv=true \
	--enable-matmul=true \
	--enable-elementwise=true \
	--enable-maxpool=true \
	--enable-relu=true \
	--enable-sigmoid=true \
	--enable-silu=true \
	--enable-reshape=true \
	--enable-resize=true \
	--enable-slice=true \
	--enable-transpose=true \
	--enable-softmax=true \
	--enable-concat=true \
	--enable-split=true
```

Convolution unroll tuning:

```bash
# Default register-budget target (current default)
--conv-unroll-budget=16

# Adaptive budget (8 for stride-heavy conv, 16 otherwise)
--conv-unroll-budget=0
```

Automatic unroll sweep helper:

```bash
tools/sweep_conv_unroll.sh \
	--input .samples/yolo.c \
	--out-dir .samples/sweep \
	--budgets "8 12 16 20 24" \
	-- --disable-all-rvv=true --enable-conv=true
```

Optional benchmark command integration (placeholders: `{OUT}`, `{BUDGET}`, `{INPUT}`):

```bash
tools/sweep_conv_unroll.sh \
	--input .samples/yolo.c \
	--out-dir .samples/sweep \
	--run-cmd "make rvv_compilation DIR={OUT}" \
	-- --disable-all-rvv=true --enable-conv=true
```

```bash
for b in 8 12 16 20 24; do
  ./c2rvv /home/humble/onnx2c/c2rvv/.samples/yolo.c \
    -o /home/humble/onnx2c/c2rvv/.samples/yolo_rvv_32_b${b}.c \
    --disable-all-rvv=true --enable-conv=true \
    --conv-unroll-budget=$b
done
```

You can disable any specific conversion by setting the flag to `false`, for example:

```bash
c2rvv input.c -o output.c --enable-sigmoid=false
```

To disable everything and test one operation at a time:

```bash
# Disable all RVV rewrites
c2rvv input.c -o output.c --disable-all-rvv=true
```
# Re-enable only one operation (example: conv)
```bash
c2rvv input.c -o output.c --disable-all-rvv=true --enable-conv=true
```
## Arguments for fp16 (_Float16) inputs
When converting C sources that contain `_Float16`, use the following arguments:

```bash
--extra-arg="-mavx512fp16" --extra-arg="-I/usr/include/x86_64-linux-gnu"
```

What these arguments do:

- `--extra-arg="..."`: Forwards the option directly to the Clang frontend that c2rvv uses to parse input C code.
- `-mavx512fp16`: Enables frontend support for `_Float16` on common x86_64 host toolchains. Without this, Clang may fail with `_Float16 is not supported on this target`.
- `-I/usr/include/x86_64-linux-gnu`: Adds the distro multiarch include path used by many Linux systems (needed when headers are resolved from that location).

Important:

- These options affect **host-side parsing** of the input C file.
- They do **not** change RVV output configuration. RVV output types are still controlled by CMake `SEW` and `LMUL`.

Example:

```bash
./c2rvv /home/humble/onnx2c/c2rvv/.samples/yolov8n_fp16.c \
	-o /home/humble/onnx2c/c2rvv/.samples/yolo_rvv_16.c \
	--extra-arg="-mavx512fp16" \
	--extra-arg="-I/usr/include/x86_64-linux-gnu"
```

## Integration with onnx2c

c2rvv is designed to work as part of the onnx2c pipeline:

1. onnx2c converts ONNX models to initial C code
2. c2rvv optimizes the generated C code for RISC-V Vector extensions
3. The resulting code can be compiled with a RISC-V toolchain for deployment


# Containerized Development Environment & Workflow
## Automatic testing and diagnosis
### Running Automated Diagnostic Scripts (`diagnosis.sh`)

The automated test suite:

- Runs isolated operation sweeps.
- Links scalar and RVV objects against a universal test harness (`harness.c`).
- Performs simulation validation using Spike.
- Generates per-model Markdown evaluation reports (`*_evaluation_report.md`).

#### Naming Convention

To ensure smooth pattern matching and eliminate lookup errors, model test harnesses use underscore-normalized filenames.

For example:

- ONNX model: `model_name.onnx` or `model-name.onnx`
- Test harness: `test_model_name.c`

#### Run the Entire Test Suite

Execute the complete diagnostic suite and generate evaluation reports:

#### Run Diagnostics for a Single Model

To run diagnostics for a specific target model:
you have to be in the directory of the onnx models

```bash
cd tests/onnx_models/
```
then run the automatic test shell script, it pulls the docker image and runs the test from scratch. It: 

1. deletes the old build folders and builds them from scratch. 
2. initializes the submodules.
3. converts onnx models to c with the submodule onnx2c
4. converts the c code to rvv
5. compiles the rvv code with spike simulator and pk.

```bash
MODEL=vit-layer6 ./tests/onnx_models/diagnosis_docker.sh
```

## Manual compilation using the docker container
To ensure reproducible compilation and execution via **Spike/PK**, development and testing can be run inside the official Docker container environment.

## 0. Pull the docker container

pull the docker container that contains the risc-v toolchain, spike and proxy kernel (pk) necessary to compile the rvv codes.

```bash
docker pull 25om25/riscv-toolchain-env:latest
```

## 1. Run the Docker Container to Use the Compiler

Launch an interactive shell session, mounting your repository root to `/workspace`:

```bash
docker run --rm -it \
    -v "$(pwd):/workspace" \
    -w "/workspace" \
    -e DOCKER_CONTAINER=1 \
    25om25/riscv-toolchain-env:latest \
    bash
```

## 2. Initialize Submodules for `onnx2c`

Ensure Git submodules are fully synced and initialized inside your workspace root:

```bash
git submodule update --init --recursive
```

## 3. Build `onnx2c` and Convert ONNX to C

Build the `onnx2c` compiler tool with tests disabled to avoid target header errors.

The build folder has to be removed in case it was built outside the container, which will create local paths that will make the conversion fail in the container (same with the c2rvv).

```bash
cd /workspace/third_party/onnx2c
rm -rf build && mkdir -p build && cd build
cmake .. -DTONNX2C_BUILD_TESTS=OFF
make onnx2c -j$(nproc)
```
Convert an ONNX model into scalar C code:

```bash
/workspace/third_party/onnx2c/build/onnx2c \
    /workspace/tests/onnx_models/vit-layer6.onnx \
    > /workspace/tests/onnx_models/vit_layer6_c.c
```

## 4. Build `c2rvv` and Compile C Files Individually

Navigate to the repository root, configure CMake, and compile `c2rvv`:

```bash
cd /workspace
rm -rf build && mkdir -p build && cd build
cmake ..
make -j$(nproc)
```

To compile/transpile individual files within the build directory:

```bash
cd /workspace/build
./c2rvv ../tests/onnx_models/vit_layer6_c.c \
    -o ../tests/onnx_models/vit_layer6_rvv.c
```



## Documentation

- **[documentation.md](documentation.md)**: Comprehensive developer documentation including architecture, usage, troubleshooting, and contribution guidelines
- **`riscv_intrinsic_functions/`**: Detailed RISC-V Vector intrinsic specifications and usage examples

## License

This project is licensed under the ONNX2C license. See [LICENSE.txt](LICENSE.txt) for details.

## Contributing

Contributions are welcome! Please see [development.md](development.md) for development guidelines and coding standards.
