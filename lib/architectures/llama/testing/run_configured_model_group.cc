// Copyright 2026 AMD ROCm™ Software
// SPDX-License-Identifier: MIT

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <unistd.h>

int main(int argc, char **argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s DRIVER GTEST_FILTER\n", argv[0]);
    return 2;
  }
  std::vector<std::string> arguments = {argv[1], argv[2]};
  if (const char *xml = std::getenv("XML_OUTPUT_FILE"))
    arguments.emplace_back("--gtest_output=xml:" + std::string(xml));
  std::vector<char *> raw;
  for (auto &argument : arguments)
    raw.push_back(argument.data());
  raw.push_back(nullptr);
  execv(argv[1], raw.data());
  std::fprintf(stderr, "failed to execute %s: errno %d\n", argv[1], errno);
  return 127;
}
