#include "clang/Tooling/ArgumentsAdjusters.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendActions.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "core/rvv_action.h"
#include "core/batch_processor.h"
#include "core/output_handler.h"
#include "core/operation_controls.h"
#include <iostream>
#include <fstream>
#include <string>
#include <regex>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <set>
#include <memory>
#include <vector>
#include <filesystem>
#include <optional>

using namespace clang;
using namespace clang::ast_matchers;
using namespace clang::tooling;

namespace fs = std::filesystem;

llvm::cl::opt<std::string> OutputFile("o", llvm::cl::desc("Output file"), llvm::cl::value_desc("filename"));
llvm::cl::opt<std::string> InputFolder("i", llvm::cl::desc("Input folder to process"), llvm::cl::value_desc("folder"));
llvm::cl::opt<std::string> OutputFolder("output-dir", llvm::cl::desc("Output folder for converted files"), llvm::cl::value_desc("folder"));
std::string InvocationCwd;

static std::string normalizePathForCompare(const std::string &path) {
    if (path.empty()) return {};
    std::error_code ec;
    fs::path p(path);
    if (p.is_relative()) {
        p = fs::path(InvocationCwd.empty() ? fs::current_path(ec) : fs::path(InvocationCwd)) / p;
    }
    fs::path canonical = fs::weakly_canonical(p, ec);
    if (!ec) return canonical.lexically_normal().string();
    return p.lexically_normal().string();
}

static std::optional<std::string> findCompilationDatabaseDir() {
    std::error_code ec;
    fs::path start = InvocationCwd.empty() ? fs::current_path(ec) : fs::path(InvocationCwd);
    if (ec) return std::nullopt;

    for (fs::path dir = start; !dir.empty(); dir = dir.parent_path()) {
        if (fs::exists(dir / "compile_commands.json")) {
            return dir.string();
        }

        fs::path buildDir = dir / "build";
        if (fs::exists(buildDir / "compile_commands.json")) {
            return buildDir.string();
        }

        if (dir == dir.parent_path()) {
            break;
        }
    }

    return std::nullopt;
}

static std::vector<const char*> buildArgvWithCompilationDatabase(int argc, const char **argv,
                                                                 std::vector<std::string> &storage) {
    storage.reserve(static_cast<size_t>(argc) + 2);
    bool hasCompilationDbPath = false;

    for (int i = 0; i < argc; ++i) {
        storage.emplace_back(argv[i]);
        if (storage.back() == "-p" || storage.back().rfind("-p=", 0) == 0) {
            hasCompilationDbPath = true;
        }
    }

    if (!hasCompilationDbPath) {
        if (auto dbDir = findCompilationDatabaseDir()) {
            storage.emplace_back("-p");
            storage.emplace_back(*dbDir);
        }
    }

    std::vector<const char*> adjustedArgv;
    adjustedArgv.reserve(storage.size());
    for (const auto &arg : storage) {
        adjustedArgv.push_back(arg.c_str());
    }
    return adjustedArgv;
}

int main(int argc, const char **argv) {
    {
        llvm::SmallString<256> Cwd;
        if (!llvm::sys::fs::current_path(Cwd)) {
            InvocationCwd = std::string(Cwd.str());
        }
    }

    std::vector<std::string> argvStorage;
    std::vector<const char*> adjustedArgv = buildArgvWithCompilationDatabase(argc, argv, argvStorage);
    int adjustedArgc = static_cast<int>(adjustedArgv.size());

    // Check for batch mode
    std::string inputFolderArg, outputFolderArg, outputPattern;
    bool folderBatchMode = false;
    bool multiFileBatchMode = false;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "-i" && i + 1 < argc) {
            inputFolderArg = argv[i + 1];
            folderBatchMode = true;
        } else if (arg.find("-i=") == 0) {
            inputFolderArg = arg.substr(3);
            folderBatchMode = true;
        } else if (arg == "--output-dir" && i + 1 < argc) {
            outputFolderArg = argv[i + 1];
        } else if (arg.find("--output-dir=") == 0) {
            outputFolderArg = arg.substr(13);
        } else if (arg == "-o" && i + 1 < argc) {
            outputPattern = argv[i + 1];
        } else if (arg.find("-o=") == 0) {
            outputPattern = arg.substr(3);
        } else if (arg.find(".c") != std::string::npos && arg.find("-") != 0) {
            multiFileBatchMode = true;
        }
    }
    
    if (folderBatchMode) {
        if (outputFolderArg.empty()) {
            fprintf(stderr, "Error: --output-dir must be specified when using -i (input folder)\n");
            return 1;
        }
        return processBatchFolder(inputFolderArg, outputFolderArg, adjustedArgc, adjustedArgv.data());
    } else if (multiFileBatchMode && outputPattern.find('%') != std::string::npos) {
        // Multi-file pattern mode
        static llvm::cl::OptionCategory Opts(C2VEC_TOOL_NAME "-tool");
        auto ParserCheck = CommonOptionsParser::create(adjustedArgc, adjustedArgv.data(), Opts, llvm::cl::OneOrMore);
        if (!ParserCheck) return 1;
        
        std::vector<std::string> sourceFiles = ParserCheck.get().getSourcePathList();
        return processBatchFiles(sourceFiles, outputPattern, adjustedArgc, adjustedArgv.data());
    } else {
        // Single file mode
        static llvm::cl::OptionCategory Opts(C2VEC_TOOL_NAME "-tool");
        auto Parser = CommonOptionsParser::create(adjustedArgc, adjustedArgv.data(), Opts);
        if (!Parser) return 1;

        auto sourceFiles = Parser.get().getSourcePathList();
        if (!OutputFile.empty() && sourceFiles.size() == 1) {
            std::string inPath = normalizePathForCompare(sourceFiles.front());
            std::string outPath = normalizePathForCompare(OutputFile);
            if (!inPath.empty() && !outPath.empty() && inPath == outPath) {
                fprintf(stderr, "Error: output path must be different from input path.\n");
                fprintf(stderr, "Input : %s\n", sourceFiles.front().c_str());
                fprintf(stderr, "Output: %s\n", OutputFile.getValue().c_str());
                fprintf(stderr, "Use a different -o file (example: output.c).\n");
                return 1;
            }
        }
        
        ClangTool Tool(Parser.get().getCompilations(), Parser.get().getSourcePathList());
        
        // Parse C sources as C and allow host clang front-ends that reject _Float16.
        ArgumentsAdjuster Adjuster = getInsertArgumentAdjuster(
            {"-x", "c", "-D_Float16=__fp16"},
            ArgumentInsertPosition::BEGIN);
        Tool.appendArgumentsAdjuster(Adjuster);
        
        applyOperationFilters();
        return Tool.run(newFrontendActionFactory<Action>().get());
    }
}