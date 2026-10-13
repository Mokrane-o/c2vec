#include "helper_functions.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// Helper function to create output directory structure mirroring input
std::string getOutputPath(const std::string& inputFile, const std::string& inputFolder, const std::string& outputFolder) {
    // Get relative path from input folder
    fs::path inPath(inputFile);
    fs::path inFolder(inputFolder);
    fs::path outFolder(outputFolder);

    try {
        // Calculate relative path
        fs::path relPath = fs::relative(inPath, inFolder);
        // Build output path
        fs::path outPath = outFolder / relPath;

        // Ensure output directory exists
        fs::create_directories(outPath.parent_path());

        return outPath.string();
    } catch (const std::exception& e) {
        llvm::errs() << "Error computing output path: " << e.what() << "\n";
        return inputFile; // Fallback
    }
}

// Helper function to apply output pattern substitution
// Replaces '%' in the output pattern with the input filename (without extension)
std::string applyOutputPattern(const std::string& inputFile, const std::string& outputPattern) {
    fs::path inPath(inputFile);
    std::string filename = inPath.stem().string(); // Get filename without extension
    std::string extension = inPath.extension().string();

    // Replace '%' with the input filename (without extension)
    std::string result = outputPattern;
    size_t pos = result.find('%');
    if (pos != std::string::npos) {
        result.replace(pos, 1, filename);
    }

    // Ensure output directory exists
    fs::path outPath(result);
    try {
        fs::create_directories(outPath.parent_path());
    } catch (const std::exception& e) {
        llvm::errs() << "Warning: Could not create output directory: " << e.what() << "\n";
    }

    return result;
}

// Helper function to recursively find all .c files in a folder
std::vector<std::string> findCFiles(const std::string& folderPath) {
    std::vector<std::string> cFiles;

    if (!fs::exists(folderPath) || !fs::is_directory(folderPath)) {
        llvm::errs() << "Error: Input folder does not exist or is not a directory: " << folderPath << "\n";
        return cFiles;
    }

    try {
        for (const auto& entry : fs::recursive_directory_iterator(folderPath)) {
            if (entry.is_regular_file() && entry.path().extension() == ".c") {
                cFiles.push_back(entry.path().string());
            }
        }
    } catch (const std::exception& e) {
        llvm::errs() << "Error scanning folder: " << e.what() << "\n";
    }

    return cFiles;
}