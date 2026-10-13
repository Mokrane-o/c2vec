import re

file_path = 'src/core/output_handler.cc'
with open(file_path, 'r') as f:
    content = f.read()

target = """        for (const auto& item : riscv_items) {
            compat << "#define __riscv_" << item << " " << item << "\\n";
        }"""

replacement = """        for (const auto& item : riscv_items) {
            if (item.find("vle32_v_f32m1_m") != std::string::npos || item.find("vle32_v_f32m2_m") != std::string::npos || item.find("vle32_v_f32m4_m") != std::string::npos || item.find("vle32_v_f32m8_m") != std::string::npos) {
                // Determine m_suffix like f32m1
                std::string m_suffix = item.substr(8, 5); // From vle32_v_f32m1_m
                compat << "#define __riscv_" << item << "(mask, base, vl) " << item << "(mask, vfmv_v_f_" << m_suffix << "(0.0f, vl), base, vl)\\n";
            } else if (item.find("vlse32_v_f32") != std::string::npos && item.find("_m") != std::string::npos) {
                // Determine m_suffix like f32m1
                std::string m_suffix = item.substr(9, 5); // From vlse32_v_f32m1_m
                compat << "#define __riscv_" << item << "(mask, base, stride, vl) " << item << "(mask, vfmv_v_f_" << m_suffix << "(0.0f, vl), base, stride, vl)\\n";
            } else if (item.find("vfredmax_vs_f32") != std::string::npos || item.find("vfredusum_vs_f32") != std::string::npos) {
                compat << "#define __riscv_" << item << "(vec, scalar, vl) " << item << "(scalar, vec, scalar, vl)\\n";
            } else {
                compat << "#define __riscv_" << item << " " << item << "\\n";
            }
        }"""

if target in content:
    content = content.replace(target, replacement)
    with open(file_path, 'w') as f:
        f.write(content)
    print("GCC 12 patch applied!")
else:
    print("Patch failed to apply.")
