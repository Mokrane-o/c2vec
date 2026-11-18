#ifndef C2VEC_SVE_GENERATOR_H
#define C2VEC_SVE_GENERATOR_H

#include "sve_generator_base.h"

// Same generator contract as RVVGenerator. Operation generators inherit the
// build-selected VectorGenerator alias, so their analysis/loop algorithms are
// shared while every intrinsic helper below emits native SVE ACLE calls.
class SVEGenerator : public SVEGeneratorBase {
public:
    using SVEGeneratorBase::SVEGeneratorBase;

    // Some existing specialized generators still construct intrinsic names
    // directly. Lower those legacy expressions at the shared output boundary.
    static std::string lowerLegacyCode(const std::string &code);

protected:
    std::string castLoadPointerForIntrinsic(const std::string &access) const {
        return needsFp16IntrinsicPointerCast() ? "C2SVE_CONST_F16_PTR(" + access + ")" : access;
    }
    std::string castStorePointerForIntrinsic(const std::string &access) const {
        return needsFp16IntrinsicPointerCast() ? "C2SVE_F16_PTR(" + access + ")" : access;
    }
    std::string dataSuffix() const {
        return (m_type_info.op_suffix == "i" ? "s" : m_type_info.op_suffix) + m_sew;
    }
    std::string predicate(const std::string &vl) const {
        return "svwhilelt_b" + m_sew + "_u64((uint64_t)0, (uint64_t)(" + vl + "))";
    }
    std::string lanes() const {
        return m_sew == "8" ? "svcntb()" : m_sew == "16" ? "svcnth()" :
               m_sew == "64" ? "svcntd()" : "svcntw()";
    }
    std::string setvl(const std::string &remaining) const {
        return "svcntp_b" + m_sew + "(svptrue_b" + m_sew + "(), " + predicate(remaining) + ")";
    }
    std::string vfloat_t() const override {
        return "sv" + std::string(m_type_info.op_suffix == "f" ? "float" :
                                  m_type_info.op_suffix == "u" ? "uint" : "int") + m_sew + "_t";
    }
    std::string vint_t() const override { return "svint" + m_sew + "_t"; }
    std::string vuint_t() const override { return "svuint" + m_sew + "_t"; }
    std::string vbool_t() const override { return "svbool_t"; }
    std::string getMaskType() const override { return "svbool_t"; }

    void smLoopRange(std::stringstream &ss, int d, const std::string &v,
                     const std::string &start, const std::string &lim) const override {
        line(ss, d, "for (size_t " + v + "_rvv = " + start + "; " + v + "_rvv < " + lim + "; ) {");
        line(ss, d + 1, "size_t vl = " + setvl(lim + " - " + v + "_rvv") + ";");
        line(ss, d + 1, "uint32_t " + v + " = " + v + "_rvv;");
        loopSmStack.push_back(v);
    }
    void smLoop(std::stringstream &ss, int d, const std::string &v, const std::string &lim) const override {
        smLoopRange(ss, d, v, "0", lim);
    }
    void smLoopNoAlias(std::stringstream &ss, int d, const std::string &v, const std::string &lim) const override {
        line(ss, d, "for (size_t " + v + "_rvv = 0; " + v + "_rvv < " + lim + "; ) {");
        line(ss, d + 1, "size_t vl = " + setvl(lim + " - " + v + "_rvv") + ";");
        loopSmStack.push_back(v);
    }
    std::string generateVsetvl(size_t limit) override { return setvl(std::to_string(limit) + " - i"); }
    std::string generateVsetvlmax() override { return lanes(); }
    std::string generateVsetvlLoopHeader(const std::string &var, const std::string &limit,
                                        const std::string &indent) override {
        return indent + "for (size_t " + var + "_rvv = 0; " + var + "_rvv < " + limit + "; ) {\n" +
               indent + "    size_t vl = " + setvl(limit + " - " + var + "_rvv") + ";\n" +
               indent + "    uint32_t " + var + " = " + var + "_rvv;\n";
    }
    std::string generateVle(const std::string &access, const std::string &vl) override {
        return "svld1_" + dataSuffix() + "(" + predicate(vl) + ", " + castLoadPointerForIntrinsic(access) + ")";
    }
    std::string generateVse(const std::string &access, const std::string &value, const std::string &vl) override {
        return "svst1_" + dataSuffix() + "(" + predicate(vl) + ", " + castStorePointerForIntrinsic(access) + ", " + value + ")";
    }
    std::string generateVlse(const std::string &access, const std::string &stride, const std::string &vl) override {
        if (m_sew == "32" || m_sew == "64")
            return "svld1_gather_s" + m_sew + "offset_" + dataSuffix() + "(" + predicate(vl) + ", " + access + ", svindex_s" + m_sew + "(0, " + stride + "))";
        return "c2sve_load_strided_" + dataSuffix() + "(" + castLoadPointerForIntrinsic(access) + ", " + stride + ", " + vl + ")";
    }
    std::string generateVsse(const std::string &access, const std::string &stride,
                             const std::string &value, const std::string &vl) override {
        if (m_sew == "32" || m_sew == "64")
            return "svst1_scatter_s" + m_sew + "offset_" + dataSuffix() + "(" + predicate(vl) + ", " + access + ", svindex_s" + m_sew + "(0, " + stride + "), " + value + ")";
        return "c2sve_store_strided_" + dataSuffix() + "(" + castStorePointerForIntrinsic(access) + ", " + stride + ", " + value + ", " + vl + ")";
    }
    std::string binary(const std::string &op, const std::string &a, const std::string &b,
                       const std::string &vl, bool scalar = false) const {
        return "sv" + op + (scalar ? "_n_" : "_") + dataSuffix() + "_x(" + predicate(vl) + ", " + a + ", " + b + ")";
    }
    std::string generateVfmul(const std::string &a, const std::string &b, const std::string &vl) override { return binary("mul", a, b, vl); }
    std::string generateVfadd(const std::string &a, const std::string &b, const std::string &vl) override { return binary("add", a, b, vl); }
    std::string generateVfsub(const std::string &a, const std::string &b, const std::string &vl) override { return binary("sub", a, b, vl); }
    std::string generateVfmax(const std::string &a, const std::string &b, const std::string &vl) override { return binary("maxnm", a, b, vl); }
    std::string generateVfadd_vf(const std::string &a, const std::string &b, const std::string &vl) override { return binary("add", a, b, vl, true); }
    std::string generateVfsub_vf(const std::string &a, const std::string &b, const std::string &vl) override { return binary("sub", a, b, vl, true); }
    std::string generateVfdiv_vf(const std::string &a, const std::string &b, const std::string &vl) override { return binary("div", a, b, vl, true); }
    std::string generateVfmax_vf(const std::string &a, const std::string &b, const std::string &vl) override { return binary("maxnm", a, b, vl, true); }
    std::string generateScalarMul(const std::string &a, const std::string &b, const std::string &vl) override { return binary("mul", a, b, vl, true); }
    std::string generateScalarAdd(const std::string &a, const std::string &b, const std::string &vl) override { return binary("add", a, b, vl, true); }
    std::string generateVfneg(const std::string &a, const std::string &vl) override {
        return "svneg_" + dataSuffix() + "_x(" + predicate(vl) + ", " + a + ")";
    }
    std::string generateVfrdiv_vf(const std::string &a, const std::string &scalar, const std::string &vl) override {
        return binary("div", "svdup_n_" + dataSuffix() + "(" + scalar + ")", a, vl);
    }
    std::string generateVfmv_v_f(const std::string &scalar, const std::string &) override {
        return "svdup_n_" + dataSuffix() + "(" + scalar + ")";
    }
    std::string generateVfmacc_vf(const std::string &acc, const std::string &scalar,
                                  const std::string &vector, const std::string &vl) override {
        return "svmla_n_" + dataSuffix() + "_m(" + predicate(vl) + ", " + acc + ", " + vector + ", " + scalar + ")";
    }
    std::string generateMacKernel(const std::string &acc, const std::string &scalar,
                                  const std::string &vector, const std::string &vl) const override {
        return acc + " = svmla_n_" + dataSuffix() + "_m(" + predicate(vl) + ", " + acc + ", " + vector + ", " + scalar + ");\n";
    }
    std::string generateVfmv_f_s(const std::string &value) override {
        return "svlastb_" + dataSuffix() + "(" + predicate("1") + ", " + value + ")";
    }
    std::string generateVfredmax(const std::string &value, const std::string &seed, const std::string &vl) override {
        return "c2sve_reduce_max_" + dataSuffix() + "(" + value + ", " + seed + ", " + vl + ")";
    }
    std::string generateVfredusum(const std::string &value, const std::string &seed, const std::string &vl) override {
        return "svdup_n_" + dataSuffix() + "(" + generateVfmv_f_s(seed) + " + svaddv_" + dataSuffix() + "(" + predicate(vl) + ", " + value + "))";
    }
    std::string generateManualSum(const std::string &value, const std::string &vl) override {
        return m_type_info.c_type + " sum = svaddv_" + dataSuffix() + "(" + predicate(vl) + ", " + value + ");\n";
    }
    std::string integerOp(const std::string &op, const std::string &a, const std::string &scalar,
                          const std::string &vl, bool isUnsigned = false) const {
        return "sv" + op + "_n_" + (isUnsigned ? "u" : "s") + m_sew + "_x(" + predicate(vl) + ", " + a + ", " + scalar + ")";
    }
    std::string generateVadd_vx(const std::string &a, const std::string &s, const std::string &vl) override { return integerOp("add", a, s, vl); }
    std::string generateVsub_vx(const std::string &a, const std::string &s, const std::string &vl) override { return integerOp("sub", a, s, vl); }
    std::string generateVmul_vx(const std::string &a, const std::string &s, const std::string &vl) override { return integerOp("mul", a, s, vl); }
    std::string generateVadd_vx_u(const std::string &a, const std::string &s, const std::string &vl) override { return integerOp("add", a, s, vl, true); }
    std::string generateVmul_vx_u(const std::string &a, const std::string &s, const std::string &vl) override { return integerOp("mul", a, s, vl, true); }
    std::string generateVmv_v_x(const std::string &s, const std::string &) override { return "svdup_n_s" + m_sew + "(" + s + ")"; }
    std::string generateVmv_v_f(const std::string &s, const std::string &vl) override { return generateVfmv_v_f(s, vl); }
    std::string generateVid_v(const std::string &) override { return "svindex_u" + m_sew + "(0, 1)"; }
    std::string generateVluxei(const std::string &base, const std::string &offsets, const std::string &vl) override {
        return "c2sve_gather_" + dataSuffix() + "(" + castLoadPointerForIntrinsic(base) + ", " + offsets + ", " + vl + ")";
    }
    std::string generateVsuxei(const std::string &base, const std::string &offsets,
                               const std::string &value, const std::string &vl) override {
        return "c2sve_scatter_" + dataSuffix() + "(" + castStorePointerForIntrinsic(base) + ", " + offsets + ", " + value + ", " + vl + ")";
    }
    std::string generateVreinterpret(const std::string &from, const std::string &to, const std::string &value) override {
        auto native = [](const std::string &s) {
            const size_t pos = s.find('m');
            std::string result = s.substr(0, pos);
            if (!result.empty() && result[0] == 'i') result[0] = 's';
            return result;
        };
        return "svreinterpret_" + native(to) + "_" + native(from) + "(" + value + ")";
    }
    std::string generateVmslt_vx(const std::string &a, const std::string &s, const std::string &vl) override {
        return "svcmplt_n_s" + m_sew + "(" + predicate(vl) + ", " + a + ", " + s + ")";
    }
    std::string generateVmsgt_vx(const std::string &a, const std::string &s, const std::string &vl) override {
        return "svcmpgt_n_s" + m_sew + "(" + predicate(vl) + ", " + a + ", " + s + ")";
    }
};

#endif
