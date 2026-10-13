import re

files = [
    '/home/humble/onnx2c/c2rvv/include/generators/core/rvv_generator.h',
    '/home/humble/onnx2c/c2rvv/include/core/rvv_generator/rvv_type_mapper.h'
]

old_code = """        if (clang_type.find("float") != std::string::npos) {
            info.op_suffix = "f";
            info.type_prefix = "float";
            if (clang_type.find("double") != std::string::npos) {
                info.c_type = "double";
                info.element_size = 8;
                info.load_intrinsic = "vle64";
                info.store_intrinsic = "vse64";
            } else {
                info.c_type = "float";
                info.element_size = 4;
                info.load_intrinsic = "vle32";
                info.store_intrinsic = "vse32";
            }"""

new_code = """        if (clang_type.find("float") != std::string::npos || clang_type.find("f16") != std::string::npos || clang_type.find("f32") != std::string::npos || clang_type.find("f64") != std::string::npos) {
            info.op_suffix = "f";
            info.type_prefix = "float";
            if (clang_type.find("double") != std::string::npos || clang_type.find("f64") != std::string::npos || sew == "64") {
                info.c_type = "double";
                info.element_size = 8;
                info.load_intrinsic = "vle64";
                info.store_intrinsic = "vse64";
            } else if (clang_type.find("16") != std::string::npos || sew == "16") {
                info.c_type = "_Float16";
                info.element_size = 2;
                info.load_intrinsic = "vle16";
                info.store_intrinsic = "vse16";
            } else {
                info.c_type = "float";
                info.element_size = 4;
                info.load_intrinsic = "vle32";
                info.store_intrinsic = "vse32";
            }"""

for file in files:
    try:
        with open(file, 'r') as f:
            content = f.read()
            
        content = content.replace(old_code, new_code)
        
        with open(file, 'w') as f:
            f.write(content)
        print(f"Patched {file}")
    except FileNotFoundError:
        print(f"Skipped {file}")
