with open('/home/humble/onnx2c/c2rvv/include/generators/layers/conv_generator.h', 'r') as f:
    text = f.read()

import re

old_str = """                    if (!safeWidthRegion && !preferPackFallback) {
                        line(ss, wd, vuint_t() + " v_i_pre = " + generateVid_v("vl") + ";");
                        if (sX == "1") {
                            line(ss, wd, vint_t() + " v_o_pre = vreinterpret_v_" + getUintTypeSuffix() + "_" + getIntTypeSuffix() + "(v_i_pre);");
                        } else {
                            line(ss, wd, vint_t() + " v_o_pre = " + generateVmul_vx("vreinterpret_v_" + getUintTypeSuffix() + "_" + getIntTypeSuffix() + "(v_i_pre)", sX, "vl") + ";");
                        }
                    }"""

new_str = """                    if (!preferPackFallback) {
                        line(ss, wd, vuint_t() + " v_i_pre = " + generateVid_v("vl") + ";");
                        line(ss, wd, "(void)v_i_pre;");
                        if (sX == "1") {
                            line(ss, wd, vint_t() + " v_o_pre = vreinterpret_v_" + getUintTypeSuffix() + "_" + getIntTypeSuffix() + "(v_i_pre);");
                        } else {
                            line(ss, wd, vint_t() + " v_o_pre = " + generateVmul_vx("vreinterpret_v_" + getUintTypeSuffix() + "_" + getIntTypeSuffix() + "(v_i_pre)", sX, "vl") + ";");
                        }
                        line(ss, wd, "(void)v_o_pre;");
                    }"""

text = text.replace(old_str, new_str)

with open('/home/humble/onnx2c/c2rvv/include/generators/layers/conv_generator.h', 'w') as f:
    f.write(text)

print("Patch applied.")
