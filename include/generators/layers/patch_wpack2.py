with open('/home/humble/onnx2c/c2rvv/include/generators/layers/conv_generator.h', 'r') as f:
    content = f.read()

# I will extract auto generateWeightPack block and move it up.
import re
match = re.search(r'(        auto generateWeightPack = \[\&\]\(int d_lvl.*?\} \}\n        \};\n)', content, flags=re.DOTALL)
if match:
    code = match.group(1)
    # Remove it from current place:
    content = content.replace(code, "")
    # Insert it right before `bool is_pointwise_1x1 = `
    content = content.replace('        bool is_pointwise_1x1', code + '\n        bool is_pointwise_1x1')
    
    with open('/home/humble/onnx2c/c2rvv/include/generators/layers/conv_generator.h', 'w') as f:
        f.write(content)
    print("Fixed!")
