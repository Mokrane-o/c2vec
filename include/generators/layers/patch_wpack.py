import re

with open('/home/humble/onnx2c/c2rvv/include/generators/layers/conv_generator.h', 'r') as f:
    orig_content = f.read()

# We will just replace `std::string weightExpr` with a read from `w_pack`
# But we need to insert the w_pack generation just after the `m` loops.

patch_code = """
        auto generateWeightPack = [&](int d_lvl, bool tail, int u_size, const std::string& kH, const std::string& kW) {
            line(ss, d_lvl, m_type_info.c_type + " w_pack[(" + inC + ") * (" + kH + ") * (" + kW + ") * " + std::to_string(u_size) + "];");
            line(ss, d_lvl++, "for (int pc = 0; pc < " + inC + "; pc++) {");
            line(ss, d_lvl++, "for (int pkh = 0; pkh < " + kH + "; pkh++) {");
            line(ss, d_lvl++, "for (int pkw = 0; pkw < " + kW + "; pkw++) {");
            line(ss, d_lvl++, "for (int pu = 0; pu < " + std::to_string(u_size) + "; pu++) {");
            
            line(ss, d_lvl, "int p_idx = pc * (" + kH + " * " + kW + " * " + std::to_string(u_size) + ") + pkh * (" + kW + " * " + std::to_string(u_size) + ") + pkw * " + std::to_string(u_size) + " + pu;");
            if (tail) {
                line(ss, d_lvl, "if (pu < __m_step) {");
            }
            std::string mu = "(" + mV + " + pu)";
            std::string baseExpr = isPointerWeight ? ("*(" + weight + " + " + mu + " * (" + inC + " * " + k0B + " * " + k1B + ") + pc * (" + k0B + " * " + k1B + ") + pkh * " + k1B + " + pkw)") : (weight + "[" + mu + "][pc][pkh][pkw]");
            line(ss, d_lvl + (tail ? 1 : 0), "w_pack[p_idx] = " + (weight.empty() ? getZeroValue() : baseExpr) + ";");
            if (tail) {
                line(ss, d_lvl, "} else { w_pack[p_idx] = 0; }");
            }
            
            line(ss, --d_lvl, "}");
            line(ss, --d_lvl, "}");
            line(ss, --d_lvl, "}");
            line(ss, --d_lvl, "}");
        };
"""

content = orig_content
# Insert the helper lambda just before `auto emitO0Regions`
content = content.replace("auto emitO0Regions", patch_code + "\n        auto emitO0Regions")

# Now inject the calls to `generateWeightPack`
# 1x1 block
# replace `emitMBlock1x1(d, false);` with `generateWeightPack(d, false, unroll, "1", "1"); emitMBlock1x1(d, false);`
content = content.replace('emitMBlock1x1(d, false);', 'generateWeightPack(d, false, unroll, "1", "1");\n            emitMBlock1x1(d, false);')
content = content.replace('emitMBlock1x1(d + 2, true);', 'generateWeightPack(d + 2, true, unroll, "1", "1");\n                emitMBlock1x1(d + 2, true);')

# general block
content = content.replace('emitO0Regions(d, false);', 'generateWeightPack(d, false, unroll, k0B, k1B);\n        emitO0Regions(d, false);')
content = content.replace('emitO0Regions(d + 1, true);', 'generateWeightPack(d + 1, true, unroll, k0B, k1B);\n            emitO0Regions(d + 1, true);')

# Now modify the actual weightExpr in the loops to use w_pack!
content = content.replace('std::string weightExpr = weight.empty() ? getZeroValue() : (isPointerWeight ? ("*(" + weight + " + " + mu + " * (" + inC + " * " + k0B + " * " + k1B + ") + " + cV + " * (" + k0B + " * " + k1B + ") + kh * " + k1B + " + kw)") : (weight + "[" + mu + "][" + cV + "][kh][kw]"));',
                          'std::string weightExpr = "w_pack[" + cV + " * (" + k0B + " * " + k1B + " * " + std::to_string(unroll) + ") + kh * (" + k1B + " * " + std::to_string(unroll) + ") + kw * " + std::to_string(unroll) + " + std::to_string(u)]";')

# 1x1 weightExpr
content = content.replace('std::string weightExpr = weight.empty() ? getZeroValue() : (isPointerWeight ? ("*(" + weight + " + " + mu + " * (" + inC + ") + " + cV + ")") : (weight + "[" + mu + "][" + cV + "][0][0]"));',
                          'std::string weightExpr = "w_pack[" + cV + " * " + std::to_string(unroll) + " + std::to_string(u)]";')

# 3x3 optimized weightExpr
content = content.replace('std::string weightExpr = weight.empty() ? getZeroValue() : (isPointerWeight ? ("*(" + weight + " + " + mu + " * (" + inC + " * 9) + " + cV + " * 9 + " + std::to_string(kh * 3 + kw) + ")") : (weight + "[" + mu + "][" + cV + "][" + std::to_string(kh) + "][" + std::to_string(kw) + "]"));',
                          'std::string weightExpr = "w_pack[" + cV + " * (9 * " + std::to_string(unroll) + ") + " + std::to_string(kh) + " * (3 * " + std::to_string(unroll) + ") + " + std::to_string(kw) + " * " + std::to_string(unroll) + " + std::to_string(u)]";')

with open('/home/humble/onnx2c/c2rvv/include/generators/layers/conv_generator.h', 'w') as f:
    f.write(content)

print("Patched!")
