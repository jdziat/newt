#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace newt {

struct chat_message {
    std::string role;      // "system", "user", "assistant"
    std::string content;   // final visible response (or user/system text)
    std::string thinking;  // optional reasoning/thinking content
    double tok_per_sec = 0.0;
    int completion_tokens = 0;
    double elapsed_sec = 0.0;
};

struct chat_stream_request {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string system_prompt;
    std::vector<chat_message> history;
    double temperature = 0.7;
    int max_tokens = 2048;
};

struct chat_stream_result {
    bool ok = false;
    bool cancelled = false;
    std::string content;
    std::string thinking;
    double tok_per_sec = 0.0;
    double prompt_tps = 0.0;
    int completion_tokens = 0;
    double elapsed_sec = 0.0;
    std::string error;
};

struct sse_chunk_delta {
    bool is_done = false;
    bool valid = false;
    std::string content;
    std::string reasoning;
    double predicted_per_second = 0.0;
    double prompt_per_second = 0.0;
    int predicted_n = 0;
};

// Parse a single SSE `data: ...` line from OpenAI-compatible / llama-server streaming responses.
sse_chunk_delta parse_sse_chat_line(const std::string & line);

// Separate inline `<think>...</think>` blocks from a streamed response string.
void split_inline_think_tags(const std::string & raw, std::string & thinking_out, std::string & answer_out);

// Stream a chat completion from a running llama-server instance.
chat_stream_result stream_chat_completion(
    const chat_stream_request & req,
    const std::atomic<bool> & cancel_flag,
    const std::function<void(const std::string & content_delta, const std::string & reasoning_delta)> & on_delta);

} // namespace newt
