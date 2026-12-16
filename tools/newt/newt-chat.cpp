#include "newt-chat.h"

#include <nlohmann/json.hpp>

#ifdef LLAMA_USE_HTTPLIB
#include <cpp-httplib/httplib.h>
#endif

#include <chrono>
#include <string>

using json = nlohmann::json;

namespace newt {

sse_chunk_delta parse_sse_chat_line(const std::string & line) {
    sse_chunk_delta out;
    if (line.size() < 5 || line.compare(0, 5, "data:") != 0) {
        return out;
    }
    size_t start = 5;
    while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
        ++start;
    }
    std::string payload = line.substr(start);
    while (!payload.empty() && (payload.back() == '\r' || payload.back() == '\n' || payload.back() == ' ')) {
        payload.pop_back();
    }
    if (payload == "[DONE]") {
        out.is_done = true;
        out.valid = true;
        return out;
    }
    if (payload.empty() || payload[0] != '{') {
        return out;
    }

    try {
        const json j = json::parse(payload);
        out.valid = true;
        if (j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
            const auto & c0 = j["choices"][0];
            if (c0.contains("delta") && c0["delta"].is_object()) {
                const auto & d = c0["delta"];
                if (d.contains("content") && d["content"].is_string()) {
                    out.content = d["content"].get<std::string>();
                }
                if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) {
                    out.reasoning = d["reasoning_content"].get<std::string>();
                }
            }
        }
        if (j.contains("timings") && j["timings"].is_object()) {
            const auto & t = j["timings"];
            out.predicted_per_second = t.value("predicted_per_second", 0.0);
            out.prompt_per_second    = t.value("prompt_per_second", 0.0);
            out.predicted_n          = t.value("predicted_n", 0);
        }
    } catch (...) {
        out.valid = false;
    }
    return out;
}

void split_inline_think_tags(const std::string & raw, std::string & thinking_out, std::string & answer_out) {
    thinking_out.clear();
    answer_out.clear();

    const std::string open_tag  = "<think>";
    const std::string close_tag = "</think>";

    size_t pos = 0;
    bool in_think = false;

    // Some reasoning models emit reasoning immediately and close with </think> without an opening <think>.
    const size_t first_open  = raw.find(open_tag);
    const size_t first_close = raw.find(close_tag);
    if (first_close != std::string::npos && (first_open == std::string::npos || first_close < first_open)) {
        in_think = true;
    }

    while (pos < raw.size()) {
        if (!in_think) {
            const size_t idx = raw.find(open_tag, pos);
            if (idx == std::string::npos) {
                answer_out.append(raw, pos, raw.size() - pos);
                break;
            }
            answer_out.append(raw, pos, idx - pos);
            pos = idx + open_tag.size();
            in_think = true;
        } else {
            const size_t idx = raw.find(close_tag, pos);
            if (idx == std::string::npos) {
                thinking_out.append(raw, pos, raw.size() - pos);
                break;
            }
            thinking_out.append(raw, pos, idx - pos);
            pos = idx + close_tag.size();
            in_think = false;
        }
    }

    // Trim leading newlines from answer after closing </think>
    while (!answer_out.empty() && (answer_out.front() == '\n' || answer_out.front() == '\r')) {
        answer_out.erase(answer_out.begin());
    }
}

chat_stream_result stream_chat_completion(
    const chat_stream_request & req,
    const std::atomic<bool> & cancel_flag,
    const std::function<void(const std::string & content_delta, const std::string & reasoning_delta)> & on_delta) {

    chat_stream_result res;
#ifndef LLAMA_USE_HTTPLIB
    (void) req;
    (void) cancel_flag;
    (void) on_delta;
    res.error = "Built without HTTP client support (LLAMA_HTTPLIB=OFF). Use [Enter] on Models tab for llama-cli chat.";
    return res;
#else
    const auto t0 = std::chrono::steady_clock::now();
    const std::string host = (req.host.empty() || req.host == "0.0.0.0" || req.host == "::")
        ? "127.0.0.1"
        : req.host;

    json messages = json::array();
    if (!req.system_prompt.empty()) {
        messages.push_back({ { "role", "system" }, { "content", req.system_prompt } });
    }
    for (const auto & m : req.history) {
        if (m.role == "user" || m.role == "assistant") {
            messages.push_back({ { "role", m.role }, { "content", m.content } });
        }
    }

    json body = {
        { "model", "local" },
        { "messages", messages },
        { "temperature", req.temperature },
        { "stream", true },
        { "timings_per_token", false },
    };
    if (req.max_tokens > 0) {
        body["max_tokens"] = req.max_tokens;
    }

    httplib::Client cli(host, req.port);
    cli.set_connection_timeout(5, 0);
    cli.set_read_timeout(300, 0);
    cli.set_write_timeout(30, 0);

    std::string line_buf;
    std::string raw_content;
    std::string explicit_reasoning;
    int chunk_count = 0;

    httplib::Request http_req;
    http_req.method = "POST";
    http_req.path = "/v1/chat/completions";
    http_req.set_header("Content-Type", "application/json");
    http_req.set_header("Accept", "text/event-stream");
    http_req.body = body.dump();

    http_req.content_receiver = [&](const char * data, size_t data_length, uint64_t, uint64_t) -> bool {
        if (cancel_flag.load()) {
            res.cancelled = true;
            return false;
        }
        line_buf.append(data, data_length);
        size_t nl = 0;
        while ((nl = line_buf.find('\n')) != std::string::npos) {
            std::string line = line_buf.substr(0, nl);
            line_buf.erase(0, nl + 1);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty()) {
                continue;
            }
            const sse_chunk_delta d = parse_sse_chat_line(line);
            if (!d.valid) {
                continue;
            }
            if (d.predicted_per_second > 0.0) {
                res.tok_per_sec = d.predicted_per_second;
            }
            if (d.prompt_per_second > 0.0) {
                res.prompt_tps = d.prompt_per_second;
            }
            if (d.predicted_n > 0) {
                res.completion_tokens = d.predicted_n;
            }
            if (!d.content.empty() || !d.reasoning.empty()) {
                raw_content += d.content;
                explicit_reasoning += d.reasoning;
                ++chunk_count;
                if (on_delta) {
                    on_delta(d.content, d.reasoning);
                }
            }
            if (d.is_done) {
                break;
            }
        }
        return !cancel_flag.load();
    };

    httplib::Response http_res;
    httplib::Error err = httplib::Error::Success;
    const bool sent = cli.send(http_req, http_res, err);

    const auto t1 = std::chrono::steady_clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    if (res.cancelled || cancel_flag.load()) {
        res.cancelled = true;
    } else if (!sent) {
        res.error = "Cannot reach llama-server at http://" + host + ":" + std::to_string(req.port) +
                    " (" + httplib::to_string(err) + ")";
        return res;
    } else if (http_res.status != 200) {
        res.error = "Server returned HTTP " + std::to_string(http_res.status) +
                    (http_res.body.empty() ? "" : (": " + http_res.body.substr(0, 140)));
        return res;
    }

    // Separate inline <think>...</think> if reasoning_content wasn't already split by server.
    if (explicit_reasoning.empty()) {
        split_inline_think_tags(raw_content, res.thinking, res.content);
    } else {
        res.thinking = explicit_reasoning;
        res.content = raw_content;
    }

    if (res.completion_tokens == 0) {
        res.completion_tokens = chunk_count;
    }
    if (res.tok_per_sec <= 0.0 && res.elapsed_sec > 0.05 && res.completion_tokens > 0) {
        res.tok_per_sec = static_cast<double>(res.completion_tokens) / res.elapsed_sec;
    }
    res.ok = true;
    return res;
#endif
}

} // namespace newt
