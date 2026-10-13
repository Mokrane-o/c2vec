#ifndef HELPER_FUNCTIONS_H
#define HELPER_FUNCTIONS_H

#include <string>
#include <vector>

std::string getOutputPath(const std::string& inputFile, const std::string& inputFolder, const std::string& outputFolder);
std::string applyOutputPattern(const std::string& inputFile, const std::string& outputPattern);
std::vector<std::string> findCFiles(const std::string& folderPath);

#endif // HELPER_FUNCTIONS_H