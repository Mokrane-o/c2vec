#ifndef BATCH_PROCESSOR_H
#define BATCH_PROCESSOR_H

#include <string>
#include <vector>

int processBatchFolder(const std::string& inputFolder, const std::string& outputFolder,
                      int argc, const char** argv);
int processBatchFiles(const std::vector<std::string>& files, const std::string& outputPattern,
                     int argc, const char** argv);

#endif // BATCH_PROCESSOR_H