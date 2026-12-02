#include "core/rvv_action.h"
#include "core/output_handler.h"
#include "core/rvv_transformer.h"
#include "core/cli_options.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include <iostream>
#include <fstream>
#include <string>
#include <exception>

namespace {

bool modelUsesFloat16(clang::Rewriter &rewriter) {
    clang::SourceManager &sm = rewriter.getSourceMgr();
    clang::FileID mainFileId = sm.getMainFileID();
    const clang::RewriteBuffer *rewriteBuf = rewriter.getRewriteBufferFor(mainFileId);

    std::string sourceContent;
    if (rewriteBuf) {
        sourceContent.assign(rewriteBuf->begin(), rewriteBuf->end());
    } else {
        bool invalid = false;
        sourceContent = sm.getBufferData(mainFileId, &invalid).str();
    }

    // Detect model dtype from rewritten model/body content only.
    // Do not use post-processed output because it includes helper macros
    // that may mention _Float16 for compatibility even for FP32 models.
    return sourceContent.find("_Float16 tensor_") != std::string::npos ||
           sourceContent.find("_Float16 input") != std::string::npos ||
           sourceContent.find("_Float16 output") != std::string::npos ||
           sourceContent.find("entry(const _Float16") != std::string::npos;
}

} // namespace

extern llvm::cl::opt<std::string> OutputFile;
extern llvm::cl::opt<std::string> OutputFolder;
extern std::string InvocationCwd;

Action::Action() : Transformer(TheRewriter) {}

void Action::EndSourceFileAction() {
    const bool isModelFp16 = modelUsesFloat16(TheRewriter);

    std::string FinalCode;
    try {
        FinalCode = processAndFormatOutput(TheRewriter, getCompilerInstance());
    } catch (const std::exception &error) {
        auto &diagnostics = getCompilerInstance().getDiagnostics();
        const unsigned id = diagnostics.getCustomDiagID(clang::DiagnosticsEngine::Error, "%0");
        diagnostics.Report(id) << error.what();
        return;
    }
    if (isModelFp16) {
#ifdef C2VEC_TARGET_SVE
        FinalCode = "#define C2SVE_MODEL_IS_FP16 1\n" + FinalCode;
#else
        FinalCode = "#define C2RVV_MODEL_IS_FP16 1\n" + FinalCode;
#endif
    }


    // Output logic: handle full-path output or pattern-based output
    if (!OutputFile.empty() || std::string(OutputFile).find('%') != std::string::npos) {
        std::string OutPath = OutputFile;

        // If output file contains %, replace it with the input filename (without extension)
        if (std::string(OutputFile).find('%') != std::string::npos) {
            // This should be handled by the batch processor, but keeping for compatibility
            OutPath = OutputFile;
        }

        // Ensure output directory exists
        llvm::StringRef ParentDir = llvm::sys::path::parent_path(OutPath);
        if (!ParentDir.empty()) {
            std::error_code EC = llvm::sys::fs::create_directories(ParentDir.str());
            if (EC) {
                llvm::errs() << "Error creating output directory: " << EC.message() << "\n";
                return;
            }
        }

        // Handle relative paths using InvocationCwd
        if (!llvm::sys::path::is_absolute(OutPath) && !InvocationCwd.empty()) {
            llvm::SmallString<256> Abs(InvocationCwd);
            llvm::sys::path::append(Abs, OutPath);
            OutPath = std::string(Abs.str());
        }

        // Write to file
        if (!writeOutputToFile(FinalCode, OutPath)) {
            return;
        }

        if (Verbose) std::cout << "Successfully converted to: " << OutPath << "\n";
    } else {
        // Output to stdout
        std::cout << FinalCode;
    }
}

std::unique_ptr<clang::ASTConsumer> Action::CreateASTConsumer(clang::CompilerInstance &CI, llvm::StringRef file) {
    TheRewriter.setSourceMgr(CI.getSourceManager(), CI.getLangOpts());
    return Transformer.createASTConsumer();
}
