#ifndef OUTPUT_HANDLER_H
#define OUTPUT_HANDLER_H

#include <string>

namespace clang {
class Rewriter;
class CompilerInstance;
}

std::string processAndFormatOutput(clang::Rewriter &TheRewriter, clang::CompilerInstance &CI);
bool writeOutputToFile(const std::string& content, const std::string& outputPath);

#endif // OUTPUT_HANDLER_H