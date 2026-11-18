"""Exercise the shared c2sve pipeline and compile against real ACLE headers.

The portable lane model checks generated kernel semantics on any host. It does
not validate hardware execution or performance.
"""
import argparse
import ctypes
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def run(*args):
    result = subprocess.run(args, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args}\n{result.stdout}\n{result.stderr}")
    return result


def freestanding_headers(directory):
    # Only libc declarations are stubbed for cross compilation. arm_sve.h and
    # every SVE intrinsic signature come from the actual Clang installation.
    text = '#define INFINITY (__builtin_inff())\n#define NAN (__builtin_nanf(""))\n'
    for f in ['exp', 'sin', 'cos', 'tan', 'sinh', 'cosh', 'tanh', 'sqrt',
              'log', 'log2', 'log10', 'fabs', 'floor', 'ceil', 'round']:
        text += f'double {f}(double);\nfloat {f}f(float);\n'
    text += 'double fmax(double,double);\nfloat fmaxf(float,float);\n'
    (directory / 'math.h').write_text(text)
    (directory / 'string.h').write_text('#include <stddef.h>\nvoid *memcpy(void *,const void *,size_t);\nvoid *memset(void *,int,size_t);\n')
    (directory / 'stdlib.h').write_text('#include <stddef.h>\nvoid *malloc(size_t);\nvoid free(void *);\n')
    (directory / 'stdio.h').write_text('int printf(const char *,...);\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tool', required=True, help='c2sve executable')
    parser.add_argument('--rvv-tool', help='Optional c2rvv executable for parity checks')
    parser.add_argument('--clang', default='clang-14')
    parser.add_argument('--probe', help='Optional sve_generator_probe executable')
    args = parser.parse_args()
    tool = str(Path(args.tool).resolve())
    here = Path(__file__).resolve().parent
    fixture = here / 'kernels.c'
    support = here.parents[1] / 'include' / 'utils'
    with tempfile.TemporaryDirectory(prefix='c2sve-test-') as folder:
        tmp = Path(folder)
        source = tmp / 'generated.c'
        run(tool, str(fixture), '-o', str(source), '--', '-std=c11')
        text = source.read_text()
        assert '#include <arm_sve.h>' in text
        assert '#include "sve_math.h"' in text
        assert not re.search(r'__riscv_|\bvfloat\d|\brvv_\w+\(', text)
        assert 'svmla_n_f32_m' in text, 'MatMulGenerator must emit native SVE'
        for name in ['MatMul', 'Add', 'Relu', 'Transpose', 'Softmax', 'Conv', 'Sigmoid', 'Silu', 'Sin', 'Slice']:
            body = text.split('void node_' + name + '(')[1].split('\nvoid ')[0]
            assert 'svfloat32_t' in body, f'{name} was not vectorized'
        stubs = tmp / 'libc'
        stubs.mkdir()
        freestanding_headers(stubs)
        run(args.clang, '--target=aarch64-none-elf', '-march=armv8-a+sve',
            '-ffreestanding', '-std=c11', '-Werror', '-I', str(stubs), '-I', str(support),
            '-c', str(source), '-o', str(tmp / 'sve.o'))
        # Contiguous and strided FP32 matmul must compile without our support
        # header or library: all required instructions are available in ACLE.
        matmul_input = tmp / 'matmul_input.c'
        matmul_input.write_text(fixture.read_text().split('void node_Add(')[0] + '''
void strided_matmul(const float A[4][5], const float B[6][5], float C[4][6]) {
    for (int i=0;i<4;i++) for (int j=0;j<6;j++) {
        C[i][j]=0;
        for (int k=0;k<5;k++) C[i][j]+=A[i][k]*B[j][k];
    }
}
''')
        matmul_output = tmp / 'matmul_output.c'
        run(tool, str(matmul_input), '-o', str(matmul_output), '--', '-std=c11')
        matmul_text = matmul_output.read_text()
        assert 'sve_math.h' not in matmul_text
        assert not re.search(r'\bc2sve_\w+\s*\(', matmul_text)
        assert 'svld1_gather_s32offset_f32' in matmul_text
        run(args.clang, '--target=aarch64-none-elf', '-march=armv8-a+sve',
            '-ffreestanding', '-std=c11', '-Werror', '-I', str(stubs),
            '-c', str(matmul_output), '-o', str(tmp / 'matmul.o'))
        if args.probe:
            helpers = tmp / 'helpers.c'
            helpers.write_text(run(str(Path(args.probe).resolve())).stdout)
            assert '__riscv_' not in helpers.read_text()
            run(args.clang, '--target=aarch64-none-elf', '-march=armv8-a+sve',
                '-ffreestanding', '-std=c11', '-Werror', '-I', str(stubs), '-I', str(support),
                '-c', str(helpers), '-o', str(tmp / 'helpers.o'))
        # All operation filters still use the shared frontend and configuration.
        disabled = tmp / 'disabled.c'
        run(tool, '--disable-all-rvv', str(fixture), '-o', str(disabled), '--', '-std=c11')
        assert 'svfloat32_t' not in disabled.read_text()
        if args.rvv_tool:
            rvv = tmp / 'rvv.c'
            run(str(Path(args.rvv_tool).resolve()), str(fixture), '-o', str(rvv), '--', '-std=c11')
            assert '#include <riscv_vector.h>' in rvv.read_text()
            assert '__riscv_vfmacc_vf_f32m1' in rvv.read_text()
            assert '#include <arm_sve.h>' not in rvv.read_text()
        # No runtime backend selector: the executable's backend is fixed.
        invalid = subprocess.run([tool, '--target=rvv', str(fixture), '--'], capture_output=True)
        assert invalid.returncode != 0
        batch_in, batch_out = tmp / 'batch_in', tmp / 'batch_out'
        batch_in.mkdir()
        for name in ['one.c', 'two.c']:
            shutil.copy(fixture, batch_in / name)
        run(tool, '-i', str(batch_in), '--output-dir', str(batch_out), '--extra-arg=-std=c11')
        for name in ['one.c', 'two.c']:
            assert 'svmla_n_f32_m' in (batch_out / name).read_text()

        # The lane model uses standard host libc and a small test-only ACLE
        # implementation; the real support header was checked separately above.
        shutil.copy(here / 'model_arm_sve.h', tmp / 'arm_sve.h')
        shutil.copy(here / 'model_sve_math.h', tmp / 'sve_math.h')
        reference = tmp / 'reference.c'
        reference.write_text(fixture.read_text().replace('void node_', 'void ref_'))
        fptr = ctypes.POINTER(ctypes.c_float)
        for width in [16, 32, 64, 256]:
            library = tmp / f'model{width}.so'
            run('cc', '-shared', '-fPIC', '-O0', '-std=c11', f'-DMODEL_BYTES={width}',
                '-I', str(tmp), str(source), str(reference), '-lm', '-o', str(library))
            lib = ctypes.CDLL(str(library))
            cases = [('MatMul', [21, 133], 57), ('Add', [19, 19], 19),
                     ('Relu', [19], 19), ('Transpose', [57], 57),
                     ('Softmax', [38], 38), ('Conv', [230, 54], 189),
                     ('Sigmoid', [19], 19), ('Silu', [19], 19), ('Sin', [19], 19),
                     ('Slice', [38], 19)]
            for name, sizes, size in cases:
                inputs = [(ctypes.c_float * count)(*[((i * 7 % 31) - 15) / 16 for i in range(count)]) for count in sizes]
                actual = (ctypes.c_float * (size + 8))(*([-123.0] * (size + 8)))
                expected = (ctypes.c_float * (size + 8))(*([-123.0] * (size + 8)))
                generated_fn, scalar_fn = getattr(lib, 'node_' + name), getattr(lib, 'ref_' + name)
                generated_fn.argtypes = scalar_fn.argtypes = [fptr] * (len(inputs) + 1)
                generated_fn(*inputs, actual)
                scalar_fn(*inputs, expected)
                for i, (x, y) in enumerate(zip(actual, expected)):
                    assert math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-6), (name, width, i, x, y)
    print('SVE: shared operation pipeline, real ACLE compilation, filters, and 10 kernels at four vector widths passed')


if __name__ == '__main__':
    main()
