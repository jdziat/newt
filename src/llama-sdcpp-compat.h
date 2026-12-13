#pragma once

#include <string>

// Detect if a GGUF file is in sd.cpp format (PyTorch tensor names, no diffusion metadata)
bool llama_is_sdcpp_gguf(const char * path);

// Convert sd.cpp GGUF to llama unified format
// Returns path to converted file, or empty string on failure
// Caches result as <original_path>.llama.gguf
std::string llama_convert_sdcpp_gguf(const std::string & path);
