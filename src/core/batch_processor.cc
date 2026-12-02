#include "core/output_handler.h"
#include "core/operation_controls.h"
#include "core/cli_options.h"
#include "core/rvv_action.h"
#include "core/batch_processor.h"
#include "../utils/helper_functions.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/Support/CommandLine.h"
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>

namespace fs = std::filesystem;

int processBatchFolder(const std::string& inputFolder, const std::string& outputFolder,
                      int argc, const char** argv) {
    // Find all .c files in the input folder
    std::vector<std::string> cFiles = findCFiles(inputFolder);

    if (cFiles.empty()) {
        std::cerr << "No .c files found in " << inputFolder << std::endl;
        return 0;
    }

    if (Verbose) std::cout << "Found " << cFiles.size() << " .c file(s) to process..." << std::endl;

    // Create output folder
    try {
        fs::create_directories(outputFolder);
    } catch (const std::exception& e) {
        std::cerr << "Error creating output folder: " << e.what() << std::endl;
        return 1;
    }

    // Process each file
    int successCount = 0;
    int failureCount = 0;

    for (const auto& cFile : cFiles) {
        if (Verbose) {
            std::cout << "Processing: " << cFile << std::endl;
            std::flush(std::cout);
        }

        // Compute output path maintaining folder structure
        std::string outPath = getOutputPath(cFile, inputFolder, outputFolder);

        // Create argv for this file, excluding -i and --output-dir options
        std::vector<const char*> argv_temp;
        argv_temp.push_back(argv[0]); // Program name
        argv_temp.push_back(cFile.c_str());

        bool skipNext = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            if (skipNext) {
                skipNext = false;
                continue;
            }
            if (arg == "-i" || arg == "--output-dir" || arg == "-o") {
                skipNext = true;
                continue;
            }
            if (arg.find("-i=") == 0 || arg.find("--output-dir=") == 0) {
                continue;
            }
            argv_temp.push_back(argv[i]);
        }

        // Add output file option
        argv_temp.push_back("-o");
        argv_temp.push_back(outPath.c_str());

        int argc_temp = static_cast<int>(argv_temp.size());

        auto Parser = clang::tooling::CommonOptionsParser::create(argc_temp, const_cast<const char**>(argv_temp.data()), C2vecToolCategory, llvm::cl::OneOrMore);
        if (!Parser) {
            std::cerr << "  -> Failed to parse arguments" << std::endl;
            failureCount++;
            continue;
        }

        applyOperationFilters();

        // Create a new ClangTool for this file
        clang::tooling::ClangTool Tool(Parser.get().getCompilations(), {cFile});
        clang::tooling::ArgumentsAdjuster Adjuster = clang::tooling::getInsertArgumentAdjuster(
            {"-x", "c", "-D_Float16=__fp16"},
            clang::tooling::ArgumentInsertPosition::BEGIN);
        Tool.appendArgumentsAdjuster(Adjuster);

        int result = Tool.run(clang::tooling::newFrontendActionFactory<Action>().get());
        if (result == 0) {
            if (Verbose) std::cout << "  -> Successfully converted to: " << outPath << std::endl;
            successCount++;
        } else {
            std::cerr << "  -> Failed to convert" << std::endl;
            failureCount++;
        }
    }

    if (Verbose) {
        std::cout << "\nBatch processing complete:" << std::endl;
        std::cout << "  Success: " << successCount << std::endl;
        std::cout << "  Failed: " << failureCount << std::endl;
    }

    return failureCount == 0 ? 0 : 1;
}

int processBatchFiles(const std::vector<std::string>& files, const std::string& outputPattern,
                     int argc, const char** argv) {
    int successCount = 0;
    int failureCount = 0;

    for (const auto& file : files) {
        if (Verbose) {
            std::cout << "Processing: " << file << std::endl;
            std::flush(std::cout);
        }

        // Apply output pattern
        std::string outPath = applyOutputPattern(file, outputPattern);

        // Create argv for this file
        std::vector<const char*> argv_temp;
        argv_temp.push_back(argv[0]); // Program name
        argv_temp.push_back(file.c_str());

        // Add all other arguments except -o
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            if (arg == "-o" && i + 1 < argc) {
                i++; // Skip the next argument (output file)
                continue;
            }
            if (arg.find("-o=") == 0) {
                continue;
            }
            argv_temp.push_back(argv[i]);
        }

        // Add output file option
        argv_temp.push_back("-o");
        argv_temp.push_back(outPath.c_str());

        int argc_temp = static_cast<int>(argv_temp.size());

        auto Parser = clang::tooling::CommonOptionsParser::create(argc_temp, const_cast<const char**>(argv_temp.data()), C2vecToolCategory, llvm::cl::OneOrMore);
        if (!Parser) {
            std::cerr << "  -> Failed to parse arguments" << std::endl;
            failureCount++;
            continue;
        }

        applyOperationFilters();

        // Create a new ClangTool for this file
        clang::tooling::ClangTool Tool(Parser.get().getCompilations(), {file});
        clang::tooling::ArgumentsAdjuster Adjuster = clang::tooling::getInsertArgumentAdjuster(
            {"-x", "c", "-D_Float16=__fp16"},
            clang::tooling::ArgumentInsertPosition::BEGIN);
        Tool.appendArgumentsAdjuster(Adjuster);

        int result = Tool.run(clang::tooling::newFrontendActionFactory<Action>().get());
        if (result == 0) {
            if (Verbose) std::cout << "  -> Successfully converted to: " << outPath << std::endl;
            successCount++;
        } else {
            std::cerr << "  -> Failed to convert" << std::endl;
            failureCount++;
        }
    }

    if (Verbose) {
        std::cout << "\nBatch processing complete:" << std::endl;
        std::cout << "  Success: " << successCount << std::endl;
        std::cout << "  Failed: " << failureCount << std::endl;
    }

    return failureCount == 0 ? 0 : 1;
}