#ifndef FUNCTION_TRANSFORMERS_H
#define FUNCTION_TRANSFORMERS_H

#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include "clang/AST/Type.h"
#include "clang/AST/ASTContext.h"
#include <llvm/Support/Casting.h>
#include <vector>
#include <string>
#include <sstream>
#include <numeric>
#include <cstddef>
#include <cfloat>
#include <iostream>
#include "utils/codegen_config.h"

class SoftmaxFunctionTransformer : public clang::ast_matchers::MatchFinder::MatchCallback {
public:
    explicit SoftmaxFunctionTransformer(clang::Rewriter &R) : TheRewriter(R) {}

    void run(const clang::ast_matchers::MatchFinder::MatchResult &Result) override {
        const auto *FD = Result.Nodes.getNodeAs<clang::FunctionDecl>("softmaxFunc");
        if (!FD || !FD->hasBody() || FD->param_size() < 2) {
            return;
        }

        std::vector<uint64_t> inputDims;
        if (!extractArrayDims(FD->getParamDecl(0), Result.Context, inputDims) || inputDims.size() < 2) {
            return;
        }

        size_t axis = CodegenConfig::softmaxAxis();
        std::string bodyText = TheRewriter.getRewrittenText(FD->getBody()->getSourceRange());
        
        // 1. Try to extract from onnx2c comments directly
        bool foundAxis = false;
        size_t axisPos = bodyText.find("axis = ");
        if (axisPos != std::string::npos) {
            size_t endPos = bodyText.find("\n", axisPos);
            if (endPos != std::string::npos) {
                std::string axisStr = bodyText.substr(axisPos + 7, endPos - axisPos - 7);
                try {
                    int parsedAxis = std::stoi(axisStr);
                    if (parsedAxis < 0) {
                        axis = inputDims.size() + parsedAxis;
                    } else {
                        axis = parsedAxis;
                    }
                    foundAxis = true;
                } catch (...) {}
            }
        }
        
        // 2. Fallback: Parse the structure of the C code itself (looks for max = -INFINITY loop)
        if (!foundAxis) {
            size_t infPos = bodyText.find("-INFINITY");
            if (infPos != std::string::npos) {
                size_t forPos = bodyText.find("for", infPos);
                if (forPos != std::string::npos) {
                    size_t eqPos = bodyText.find("=", forPos);
                    if (eqPos != std::string::npos) {
                        size_t iPos = bodyText.rfind("i", eqPos);
                        if (iPos != std::string::npos && iPos > forPos) {
                            std::string numStr = bodyText.substr(iPos + 1, eqPos - iPos - 1);
                            try {
                                axis = std::stoul(numStr);
                            } catch (...) {}
                        }
                    }
                }
            }
        }
        
        if (axis >= inputDims.size()) {

            axis = inputDims.size() - 1;
        }
        const uint64_t axisSize = inputDims[axis];
        
        uint64_t outerDim = 1;
        for (size_t i = 0; i < axis; ++i) outerDim *= inputDims[i];
        
        uint64_t innerDim = 1;
        for (size_t i = axis + 1; i < inputDims.size(); ++i) innerDim *= inputDims[i];

        const std::string inputName = FD->getParamDecl(0)->getNameAsString();
        const std::string outputName = FD->getParamDecl(1)->getNameAsString();

        std::string sew = CodegenConfig::sew();
        std::string lmul = CodegenConfig::lmul();
        const bool isFp16 = (sew == "16");
        const bool isFp64 = (sew == "64");
        const std::string scalarType = isFp16 ? "_Float16" : (isFp64 ? "double" : "float");
        const std::string scalarNegMax = isFp16 ? "(_Float16)-65504.0f" : (isFp64 ? "-DBL_MAX" : "-FLT_MAX");
        const std::string scalarZero = isFp16 ? "(_Float16)0.0f" : (isFp64 ? "0.0" : "0.0f");
        const std::string scalarOne = isFp16 ? "(_Float16)1.0f" : (isFp64 ? "1.0" : "1.0f");
        const std::string loadPtrCast = isFp16 ? "C2RVV_CONST_F16_PTR" : "";
        const std::string storePtrCast = isFp16 ? "C2RVV_F16_PTR" : "";

        std::stringstream ss;
        ss << "{\n";
        ss << "    const " << scalarType << " *in_base = (const " << scalarType << " *)" << inputName << ";\n";
        ss << "    " << scalarType << " *out_base = (" << scalarType << " *)" << outputName << ";\n";
        ss << "    const uint32_t outer_dim = " << outerDim << ";\n";
        ss << "    const uint32_t inner_dim = " << innerDim << ";\n";
        ss << "    const uint32_t axis_size = " << axisSize << ";\n";
        ss << "    const ptrdiff_t stride = inner_dim * sizeof(" << scalarType << ");\n";
        std::string float_type = "vfloat" + sew + lmul + "_t";
        std::string load_suffix = "__riscv_vlse" + sew + "_v_f" + sew + lmul;
        std::string store_suffix = "__riscv_vsse" + sew + "_v_f" + sew + lmul;
        std::string vsetvl_suffix = "__riscv_vsetvl_e" + sew + lmul;
        std::string fmv_f_s_suffix = "__riscv_vfmv_f_s_f" + sew + "m1_f" + sew;
        std::string fmv_m1_suffix = "__riscv_vfmv_v_f_f" + sew + "m1";
        std::string float_m1_type = "vfloat" + sew + "m1_t";
        std::string fmax_suffix = "__riscv_vfredmax_vs_f" + sew + lmul + "_f" + sew + "m1";
        std::string fsub_suffix = "__riscv_vfsub_vf_f" + sew + lmul;
        std::string exp_func = "rvv_exp_f" + sew + lmul;
        std::string fsum_suffix = "__riscv_vfredusum_vs_f" + sew + lmul + "_f" + sew + "m1";
        std::string fmul_suffix = "__riscv_vfmul_vf_f" + sew + lmul;

        ss << "\n";
        ss << "    for (uint32_t i_out = 0; i_out < outer_dim; ++i_out) {\n";
        ss << "        for (uint32_t i_in = 0; i_in < inner_dim; ++i_in) {\n";
        ss << "            const " << scalarType << " *row_in = in_base + (i_out * axis_size * inner_dim) + i_in;\n";
        ss << "            " << scalarType << " *row_out = out_base + (i_out * axis_size * inner_dim) + i_in;\n";
        ss << "\n";
        ss << "            " << scalarType << " row_max = " << scalarNegMax << ";\n";
        ss << "            for (uint32_t k = 0; k < axis_size; ) {\n";
        ss << "                size_t vl = " << vsetvl_suffix << "(axis_size - k);\n";
        ss << "                " << float_type << " v_in = " << load_suffix << "(" << loadPtrCast << "(row_in + k * inner_dim), stride, vl);\n";
        ss << "                " << float_m1_type << " v_max_seed = " << fmv_m1_suffix << "(row_max, vl);\n";
        ss << "                " << float_m1_type << " v_res = " << fmax_suffix << "(v_in, v_max_seed, vl);\n";
        ss << "                row_max = " << fmv_f_s_suffix << "(v_res);\n";
        ss << "                k += vl;\n";
        ss << "            }\n";
        ss << "\n";
        ss << "            " << scalarType << " row_sum = " << scalarZero << ";\n";
        ss << "            for (uint32_t k = 0; k < axis_size; ) {\n";
        ss << "                size_t vl = " << vsetvl_suffix << "(axis_size - k);\n";
        ss << "                " << float_type << " v_in = " << load_suffix << "(" << loadPtrCast << "(row_in + k * inner_dim), stride, vl);\n";
        ss << "                " << float_type << " v_x = " << fsub_suffix << "(v_in, row_max, vl);\n";
        ss << "                " << float_type << " v_exp = " << exp_func << "(v_x, vl);\n";
        ss << "                " << store_suffix << "(" << storePtrCast << "(row_out + k * inner_dim), stride, v_exp, vl);\n";
        ss << "\n";
        ss << "                " << float_m1_type << " v_sum_seed = " << fmv_m1_suffix << "(row_sum, vl);\n";
        ss << "                " << float_m1_type << " v_res = " << fsum_suffix << "(v_exp, v_sum_seed, vl);\n";
        ss << "                row_sum = " << fmv_f_s_suffix << "(v_res);\n";
        ss << "                k += vl;\n";
        ss << "            }\n";
        ss << "\n";
        ss << "            " << scalarType << " inv_sum = " << scalarOne << " / row_sum;\n";
        ss << "            for (uint32_t k = 0; k < axis_size; ) {\n";
        ss << "                size_t vl = " << vsetvl_suffix << "(axis_size - k);\n";
        ss << "                " << float_type << " v_exp = " << load_suffix << "(" << loadPtrCast << "(row_out + k * inner_dim), stride, vl);\n";
        ss << "                " << float_type << " v_norm = " << fmul_suffix << "(v_exp, inv_sum, vl);\n";
        ss << "                " << store_suffix << "(" << storePtrCast << "(row_out + k * inner_dim), stride, v_norm, vl);\n";
        ss << "                k += vl;\n";
        ss << "            }\n";
        ss << "        }\n";
        ss << "    }\n";
        ss << "}\n";

        TheRewriter.ReplaceText(FD->getBody()->getSourceRange(), ss.str());
    }

private:
    static bool extractArrayDims(const clang::ParmVarDecl *param,
                                 const clang::ASTContext *ctx,
                                 std::vector<uint64_t> &dims) {
        if (!ctx) {
            return false;
        }
        clang::QualType qType = param->getOriginalType();
        while (true) {
            qType = qType.getDesugaredType(*ctx);
            if (const auto *arr = ctx->getAsConstantArrayType(qType)) {
                dims.push_back(arr->getSize().getZExtValue());
                qType = arr->getElementType();
                continue;
            }
            if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                qType = ptr->getPointeeType();
                continue;
            }
            break;
        }
        return !dims.empty();
    }

    clang::Rewriter &TheRewriter;
};

class ConcatFunctionTransformer : public clang::ast_matchers::MatchFinder::MatchCallback {
public:
    explicit ConcatFunctionTransformer(clang::Rewriter &R) : TheRewriter(R) {}

    void run(const clang::ast_matchers::MatchFinder::MatchResult &Result) override {
        const auto *FD = Result.Nodes.getNodeAs<clang::FunctionDecl>("concatFunc");
        if (!FD || !FD->hasBody() || FD->param_size() < 2) {
            return;
        }

        std::vector<uint64_t> outputDims;
        if (!extractArrayDims(FD->getParamDecl(FD->param_size() - 1), Result.Context, outputDims)) {
            return;
        }

        std::vector<std::vector<uint64_t>> inDimsList;
        int axis = -1;
        for (unsigned idx = 0; idx + 1 < FD->param_size(); ++idx) {
            std::vector<uint64_t> dims;
            if (extractArrayDims(FD->getParamDecl(idx), Result.Context, dims)) {
                inDimsList.push_back(dims);
                for (size_t i = 0; i < dims.size(); ++i) {
                    if (i < outputDims.size() && dims[i] != outputDims[i]) {
                        axis = i;
                    }
                }
            } else {
                inDimsList.push_back({});
            }
        }
        
        if (axis == -1) {
            for (size_t i = 0; i < outputDims.size(); ++i) {
                uint64_t sum = 0;
                for (const auto& dims : inDimsList) {
                    if (i < dims.size()) sum += dims[i];
                }
                if (sum == outputDims[i]) {
                    axis = i;
                    break;
                }
            }
        }
        if (axis == -1) axis = 0;

        uint64_t outer_size = 1;
        for (int i = 0; i < axis; ++i) {
            outer_size *= (i < outputDims.size() ? outputDims[i] : 1);
        }
        
        uint64_t out_axis_size = (axis < outputDims.size()) ? outputDims[axis] : 1;
        
        uint64_t inner_size = 1;
        for (size_t i = axis + 1; i < outputDims.size(); ++i) {
            inner_size *= outputDims[i];
        }

        auto getElementTypeString = [&](const clang::ParmVarDecl *param) -> std::string {
            if (!param || !Result.Context) {
                return "float";
            }

            clang::QualType qType = param->getOriginalType();
            while (true) {
                qType = qType.getDesugaredType(*Result.Context);
                if (const auto *arr = Result.Context->getAsConstantArrayType(qType)) {
                    qType = arr->getElementType();
                    continue;
                }
                if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                    qType = ptr->getPointeeType();
                    continue;
                }
                break;
            }

            const std::string typeName = qType.getAsString();
            if (qType->isFloat16Type() || qType->isHalfType() ||
                typeName.find("_Float16") != std::string::npos ||
                typeName.find("__fp16") != std::string::npos) {
                return "_Float16";
            }
            if (qType->isSpecificBuiltinType(clang::BuiltinType::Double)) {
                return "double";
            }
            return "float";
        };

        const std::string elemType = getElementTypeString(FD->getParamDecl(FD->param_size() - 1));

        std::stringstream ss;
        ss << "{\n";
        ss << "    " << elemType << " *dst = (" << elemType << "*)" << FD->getParamDecl(FD->param_size() - 1)->getNameAsString() << ";\n";
        
        if (outer_size > 1) {
            ss << "    for (size_t o = 0; o < " << outer_size << "; ++o) {\n";
        }

        uint64_t dst_offset = 0;
        for (unsigned idx = 0; idx + 1 < FD->param_size(); ++idx) {
            const auto *param = FD->getParamDecl(idx);
            if (param->getName().empty() || inDimsList[idx].empty()) continue;
            
            uint64_t in_axis_size = (axis < inDimsList[idx].size()) ? inDimsList[idx][axis] : 1;
            if (in_axis_size == 0) continue;
            
            uint64_t chunk_size = in_axis_size * inner_size;
            if (chunk_size == 0) continue;
            
            ss << "        {\n";
            ss << "            const " << elemType << " *src = (const " << elemType << "*)" << param->getNameAsString() << ";\n";
            if (outer_size > 1) {
                ss << "            size_t src_offset = o * " << chunk_size << ";\n";
                ss << "            size_t dst_idx = o * (" << (out_axis_size * inner_size) << ") + " << (dst_offset * inner_size) << ";\n";
            } else {
                ss << "            size_t src_offset = 0;\n";
                ss << "            size_t dst_idx = " << (dst_offset * inner_size) << ";\n";
            }
            ss << "            memmove(dst + dst_idx, src + src_offset, (size_t)" << chunk_size << " * sizeof(" << elemType << "));\n";
            ss << "        }\n";
            
            dst_offset += in_axis_size;
        }

        if (outer_size > 1) {
            ss << "    }\n";
        }
        ss << "}\n";

        TheRewriter.ReplaceText(FD->getBody()->getSourceRange(), ss.str());
    }

private:
    static bool extractArrayDims(const clang::ParmVarDecl *param,
                                 const clang::ASTContext *ctx,
                                 std::vector<uint64_t> &dims) {
        if (!ctx) {
            return false;
        }
        clang::QualType qType = param->getOriginalType();
        while (true) {
            qType = qType.getDesugaredType(*ctx);
            if (const auto *arr = ctx->getAsConstantArrayType(qType)) {
                dims.push_back(arr->getSize().getZExtValue());
                qType = arr->getElementType();
                continue;
            }
            if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                qType = ptr->getPointeeType();
                continue;
            }
            break;
        }
        return !dims.empty();
    }

    clang::Rewriter &TheRewriter;
};

class SplitFunctionTransformer : public clang::ast_matchers::MatchFinder::MatchCallback {
public:
    explicit SplitFunctionTransformer(clang::Rewriter &R) : TheRewriter(R) {}

    void run(const clang::ast_matchers::MatchFinder::MatchResult &Result) override {
        const auto *FD = Result.Nodes.getNodeAs<clang::FunctionDecl>("splitFunc");
        if (!FD || !FD->hasBody() || FD->param_size() < 2) {
            return;
        }

        std::stringstream ss;
        ss << "{\n";
        ss << "    // Optimized Split (axis=1): contiguous channel blocks\n";
        
        // Find all pointer/array parameters
        std::vector<const clang::ParmVarDecl*> arrayParams;
        auto isFloatTensorParam = [&](const clang::ParmVarDecl *param) -> bool {
            if (!param || !Result.Context) return false;
            clang::QualType qType = param->getOriginalType();
            while (true) {
                qType = qType.getDesugaredType(*Result.Context);
                if (const auto *arr = Result.Context->getAsConstantArrayType(qType)) {
                    qType = arr->getElementType();
                    continue;
                }
                if (const auto *arr = qType->getAsArrayTypeUnsafe()) {
                    qType = arr->getElementType();
                    continue;
                }
                if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                    qType = ptr->getPointeeType();
                    continue;
                }
                break;
            }
            return qType->isFloatingType();
        };

        for (unsigned i = 0; i < FD->param_size(); ++i) {
            const auto *P = FD->getParamDecl(i);
            clang::QualType QT = P->getOriginalType().getDesugaredType(*Result.Context);
            if ((QT->isPointerType() || QT->isArrayType()) && isFloatTensorParam(P)) {
                arrayParams.push_back(P);
            }
        }

        if (arrayParams.size() < 2) return;

        auto getElementTypeString = [&](const clang::ParmVarDecl *param) -> std::string {
            if (!param || !Result.Context) {
                return "float";
            }

            clang::QualType qType = param->getOriginalType();
            while (true) {
                qType = qType.getDesugaredType(*Result.Context);
                if (const auto *arr = Result.Context->getAsConstantArrayType(qType)) {
                    qType = arr->getElementType();
                    continue;
                }
                if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                    qType = ptr->getPointeeType();
                    continue;
                }
                break;
            }

            const std::string typeName = qType.getAsString();
            if (qType->isFloat16Type() || qType->isHalfType() ||
                typeName.find("_Float16") != std::string::npos ||
                typeName.find("__fp16") != std::string::npos) {
                return "_Float16";
            }
            if (qType->isSpecificBuiltinType(clang::BuiltinType::Double)) {
                return "double";
            }
            return "float";
        };

        const std::string inName = arrayParams[0]->getNameAsString();
        const std::string elemType = getElementTypeString(arrayParams[0]);
        ss << "    const " << elemType << " *src = (const " << elemType << "*)" << inName << ";\n";
        ss << "    size_t src_off = 0;\n";

        for (size_t i = 1; i < arrayParams.size(); ++i) {
            const auto *P = arrayParams[i];
            std::string outName = P->getNameAsString();
            
            std::vector<uint64_t> dims;
            uint64_t total = 1;
            if (extractArrayDims(P, Result.Context, dims)) {
                for (uint64_t d : dims) total *= d;
            } else {
                // Fallback or skip if dims cannot be determined
                continue;
            }

            ss << "    {\n";
            ss << "        " << elemType << " *dst = (" << elemType << "*)" << outName << ";\n";
            ss << "        size_t n = " << total << ";\n";
            ss << "        memmove(dst, src + src_off, n * sizeof(" << elemType << "));\n";
            ss << "        src_off += n;\n";
            ss << "    }\n";
        }
        ss << "}\n";

        TheRewriter.ReplaceText(FD->getBody()->getSourceRange(), ss.str());
    }

private:
    static bool extractArrayDims(const clang::ParmVarDecl *param,
                                 const clang::ASTContext *ctx,
                                 std::vector<uint64_t> &dims) {
        if (!ctx) return false;
        clang::QualType qType = param->getOriginalType();
        while (true) {
            qType = qType.getDesugaredType(*ctx);
            if (const auto *arr = ctx->getAsConstantArrayType(qType)) {
                dims.push_back(arr->getSize().getZExtValue());
                qType = arr->getElementType();
                continue;
            }
            if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                qType = ptr->getPointeeType();
                continue;
            }
            break;
        }
        return !dims.empty();
    }

    clang::Rewriter &TheRewriter;
};

class SigmoidFunctionTransformer : public clang::ast_matchers::MatchFinder::MatchCallback {
public:
    explicit SigmoidFunctionTransformer(clang::Rewriter &R) : TheRewriter(R) {}

    void run(const clang::ast_matchers::MatchFinder::MatchResult &Result) override {
        const auto *FD = Result.Nodes.getNodeAs<clang::FunctionDecl>("mySigmoidFunc");
        if (!FD || !FD->hasBody()) return;

        std::string FuncName = FD->getNameAsString();
        bool isSiLU = (FuncName.find("SiLU") != std::string::npos);
        
        auto Params = FD->parameters();
        if (Params.size() < 2) return;

        const clang::ASTContext *ctx = Result.Context;
        if (!ctx) return;

        auto isConstFloatTensorParam = [&](const clang::ParmVarDecl *param) -> bool {
            if (!param) return false;
            clang::QualType qt = param->getOriginalType();
            // Peel arrays/pointers to element type
            while (true) {
                qt = qt.getDesugaredType(*ctx);
                if (const auto *arr = ctx->getAsConstantArrayType(qt)) {
                    qt = arr->getElementType();
                    continue;
                }
                if (const auto *ptr = qt->getAs<clang::PointerType>()) {
                    qt = ptr->getPointeeType();
                    continue;
                }
                break;
            }
            if (!qt->isRealFloatingType()) return false;
            // "const float X[...]" becomes a const-qualified element type
            return qt.isConstQualified();
        };

        auto extractArrayDimsLocal = [&](const clang::ParmVarDecl *param,
                                         std::vector<uint64_t> &dims) -> bool {
            if (!param) return false;
            clang::QualType qType = param->getOriginalType();
            while (true) {
                qType = qType.getDesugaredType(*ctx);
                if (const auto *arr = ctx->getAsConstantArrayType(qType)) {
                    dims.push_back(arr->getSize().getZExtValue());
                    qType = arr->getElementType();
                    continue;
                }
                if (const auto *ptr = qType->getAs<clang::PointerType>()) {
                    qType = ptr->getPointeeType();
                    continue;
                }
                break;
            }
            return !dims.empty();
        };

        // Identify input/output by constness: Sigmoid is Y = f(X)
        const clang::ParmVarDecl *inputParam = nullptr;
        const clang::ParmVarDecl *outputParam = nullptr;
        for (auto *P : Params) {
            if (isConstFloatTensorParam(P)) {
                if (!inputParam) inputParam = P;
            } else {
                if (!outputParam) outputParam = P;
            }
        }
        if (!inputParam || !outputParam) return;

        std::vector<uint64_t> dims;
        bool dimsExtracted = extractArrayDimsLocal(inputParam, dims);
        
        uint64_t total = 0;
        if (dimsExtracted && !dims.empty()) {
            // Static array dimensions available
            total = 1;
            for (uint64_t d : dims) total *= d;
        } else {
            // For SiLU, use the size parameter
            if (Params.size() >= 3 && Params[2]->getNameAsString() == "size") {
                // Assume the third parameter is the size
                // We can't determine the size at compile time, so we'll generate code that uses the size parameter
                total = 0; // Special value indicating runtime size
            } else {
                return;
            }
        }

        std::string InName = inputParam->getNameAsString();
        std::string OutName = outputParam->getNameAsString();

        std::string sew = CodegenConfig::sew();
        std::string lmul = CodegenConfig::lmul();
        std::string scalar_type = (sew == "64") ? "double" : ((sew == "16") ? "_Float16" : "float");
        std::string scalar_one = (sew == "64") ? "1.0" : ((sew == "16") ? "(_Float16)1.0f" : "1.0f");
        std::string float_type = "vfloat" + sew + lmul + "_t";
        std::string load_suffix = "__riscv_vle" + sew + "_v_f" + sew + lmul;
        std::string store_suffix = "vse" + sew + "_v_f" + sew + lmul;
        std::string vsetvl_suffix = "__riscv_vsetvl_e" + sew + lmul;
        std::string neg_suffix = "vfneg_v_f" + sew + lmul;
        std::string add_suffix = "vfadd_vf_f" + sew + lmul;
        std::string rdiv_suffix = "vfrdiv_vf_f" + sew + lmul;
        std::string mul_suffix = "__riscv_vfmul_vv_f" + sew + lmul;
        std::string exp_func = "rvv_exp_f" + sew + lmul;

        std::ostringstream builder;
        auto emit = [&](int indent, const std::string &line) {
            builder << std::string(indent * 4, ' ') << line << "\n";
        };
        std::string NewBody;

        if (dimsExtracted && dims.size() > 1) {
            builder << "{\n";
            int indent = 1;
            std::vector<std::string> outerVars;
            for (size_t i = 0; i < dims.size() - 1; ++i) {
                std::string var = "idx" + std::to_string(i);
                outerVars.push_back(var);
                emit(indent, "for (size_t " + var + " = 0; " + var + " < " + std::to_string(dims[i]) + "; ++" + var + ") {");
                ++indent;
            }
            std::string baseIndices;
            for (const auto &var : outerVars) baseIndices += "[" + var + "]";
            emit(indent, "const " + scalar_type + "* in_base = &" + InName + baseIndices + "[0];");
            emit(indent, scalar_type + "* out_base = &" + OutName + baseIndices + "[0];");
            std::string lastVar = "idx" + std::to_string(dims.size() - 1);
            emit(indent, "for (size_t " + lastVar + "_rvv = 0; " + lastVar + "_rvv < " + std::to_string(dims.back()) + "; ) {");
            ++indent;
            emit(indent, "size_t vl = " + vsetvl_suffix + "(" + std::to_string(dims.back()) + " - " + lastVar + "_rvv);");
            emit(indent, float_type + " v_x = " + load_suffix + "(in_base + " + lastVar + "_rvv, vl);");
            emit(indent, float_type + " v_neg_x = " + neg_suffix + "(v_x, vl);");
            emit(indent, float_type + " v_exp = " + exp_func + "(v_neg_x, vl);");
            emit(indent, float_type + " v_denom = " + add_suffix + "(v_exp, " + scalar_one + ", vl);");
            emit(indent, float_type + " v_res = " + rdiv_suffix + "(v_denom, " + scalar_one + ", vl);");
            if (isSiLU) {
                emit(indent, "v_res = " + mul_suffix + "(v_res, v_x, vl);");
            }
            emit(indent, store_suffix + "(out_base + " + lastVar + "_rvv, v_res, vl);");
            emit(indent, lastVar + "_rvv += vl;");
            --indent;
            emit(indent, "}");
            for (size_t i = 0; i < outerVars.size(); ++i) {
                --indent;
                emit(indent, "}");
            }
            builder << "}\n";
            NewBody = builder.str();
        } else {
            builder << "{\n";
            int indent = 1;
            emit(indent, "const " + scalar_type + "* in_ptr = (const " + scalar_type + "*)" + InName + ";");
            emit(indent, scalar_type + "* out_ptr = (" + scalar_type + "*)" + OutName + ";");
            if (total > 0) {
                emit(indent, "size_t n = " + std::to_string(total) + ";");
            } else {
                emit(indent, "size_t n = size;");
            }
            emit(indent, "size_t i = 0;");
            emit(indent, "for (; i < n; ) {");
            ++indent;
            emit(indent, "size_t vl = " + vsetvl_suffix + "(n - i);");
            emit(indent, float_type + " v_x = " + load_suffix + "(in_ptr + i, vl);");
            emit(indent, float_type + " v_neg_x = " + neg_suffix + "(v_x, vl);");
            emit(indent, float_type + " v_exp = " + exp_func + "(v_neg_x, vl);");
            emit(indent, float_type + " v_denom = " + add_suffix + "(v_exp, " + scalar_one + ", vl);");
            emit(indent, float_type + " v_res = " + rdiv_suffix + "(v_denom, " + scalar_one + ", vl);");
            if (isSiLU) {
                emit(indent, "v_res = " + mul_suffix + "(v_res, v_x, vl);");
            }
            emit(indent, store_suffix + "(out_ptr + i, v_res, vl);");
            emit(indent, "i += vl;");
            --indent;
            emit(indent, "}");
            builder << "}\n";
            NewBody = builder.str();
        }

        TheRewriter.ReplaceText(clang::SourceRange(FD->getBody()->getBeginLoc(), FD->getBody()->getEndLoc()), NewBody);
    }

private:
    clang::Rewriter &TheRewriter;
};

#endif // FUNCTION_TRANSFORMERS_H
