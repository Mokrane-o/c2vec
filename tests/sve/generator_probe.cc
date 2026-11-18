#include "generators/core/sve_generator.h"
#include "generators/math/matmul_generator.h"
#include <iostream>
#include <type_traits>

static_assert(std::is_base_of_v<SVEGenerator, MatMulGenerator>);

// Check the native generator interface independently of legacy-string lowering.
class Probe : public SVEGenerator {
public:
    std::string generate(const OperationAnalysis &,
                         const std::map<std::string, std::vector<std::string>> &) override {
        return {};
    }

    std::string emit(const std::string &bits) {
        setConfig(bits, "m1", "float");
        std::stringstream code;
        const std::string scalar = bits == "16" ? "float16_t" : bits == "64" ? "double" : "float";
        code << "void helper_f" << bits << "(" << scalar << " *out, const " << scalar << " *in, size_t n) {\n";
        smLoop(code, 1, "i", "n");
        line(code, 2, vfloat_t() + " v = " + generateVle("in + i", "vl") + ";");
        line(code, 2, vfloat_t() + " acc = " + generateVfmv_v_f("0", "vl") + ";");
        line(code, 2, "acc = " + generateVfmacc_vf("acc", "2", "v", "vl") + ";");
        line(code, 2, "acc = " + generateVfredusum("acc", "v", "vl") + ";");
        line(code, 2, "acc = " + generateVfredmax("acc", "v", "vl") + ";");
        line(code, 2, "v = " + generateVlse("in + i", "sizeof(*in)", "vl") + ";");
        line(code, 2, generateVsse("out + i", "sizeof(*out)", "v", "vl") + ";");
        line(code, 2, generateVse("out + i", "acc", "vl") + ";");
        end(code, 1);
        code << "}\n";
        return code.str();
    }
};

int main() {
    Probe probe;
    std::cout << "#include \"sve_math.h\"\n"
              << probe.emit("16") << probe.emit("32") << probe.emit("64");
}
