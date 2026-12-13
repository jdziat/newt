// CLIP Tokenizer Implementation
//
// Implements GPT-2 style BPE tokenization for CLIP text encoders.
// Based on the OpenAI CLIP tokenizer and HuggingFace transformers.

#include "llama-clip-tokenizer.h"
#include "gguf.h"

#include <algorithm>
#include <cassert>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

//
// Internal structures
//

struct llama_clip_tokenizer {
    // Token to ID mapping
    std::unordered_map<std::string, int32_t> encoder;

    // ID to token mapping
    std::vector<std::string> decoder;

    // BPE merge rules: pair -> merged token
    std::map<std::pair<std::string, std::string>, int> bpe_ranks;

    // Byte encoder/decoder for handling UTF-8
    std::unordered_map<uint8_t, char> byte_encoder;
    std::unordered_map<char, uint8_t> byte_decoder;

    // Parameters
    int max_length;
    bool add_bos;
    bool add_eos;
    bool pad_to_max;

    // Pre-tokenization regex pattern
    std::regex pat;
};

//
// UTF-8 utilities
//

static std::vector<uint8_t> utf8_to_bytes(const std::string & text) {
    std::vector<uint8_t> bytes;
    for (unsigned char c : text) {
        bytes.push_back(c);
    }
    return bytes;
}

static std::string bytes_to_utf8(const std::vector<uint8_t> & bytes) {
    std::string result;
    for (uint8_t b : bytes) {
        result += static_cast<char>(b);
    }
    return result;
}

//
// Byte-level BPE encoding (GPT-2 style)
//

static void init_byte_encoder(llama_clip_tokenizer * tok) {
    // GPT-2 byte encoder: maps bytes to unicode characters
    // This avoids issues with control characters
    std::vector<int> bs;
    std::vector<int> cs;

    // Printable ASCII characters
    for (int i = '!'; i <= '~'; i++) {
        bs.push_back(i);
        cs.push_back(i);
    }
    // Extended Latin characters
    for (int i = 161; i <= 172; i++) {
        bs.push_back(i);
        cs.push_back(i);
    }
    for (int i = 174; i <= 255; i++) {
        bs.push_back(i);
        cs.push_back(i);
    }

    // Map remaining bytes to higher unicode points
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n);
            n++;
        }
    }

    for (size_t i = 0; i < bs.size(); i++) {
        tok->byte_encoder[static_cast<uint8_t>(bs[i])] = static_cast<char>(cs[i]);
        tok->byte_decoder[static_cast<char>(cs[i])] = static_cast<uint8_t>(bs[i]);
    }
}

static std::string encode_bytes(llama_clip_tokenizer * tok, const std::string & text) {
    std::string result;
    for (unsigned char c : text) {
        result += tok->byte_encoder[c];
    }
    return result;
}

static std::string decode_bytes(llama_clip_tokenizer * tok, const std::string & text) {
    std::string result;
    for (char c : text) {
        if (tok->byte_decoder.count(c)) {
            result += static_cast<char>(tok->byte_decoder[c]);
        } else {
            result += c;
        }
    }
    return result;
}

//
// BPE algorithm
//

static std::set<std::pair<std::string, std::string>> get_pairs(const std::vector<std::string> & word) {
    std::set<std::pair<std::string, std::string>> pairs;
    if (word.size() < 2) return pairs;

    std::string prev = word[0];
    for (size_t i = 1; i < word.size(); i++) {
        pairs.insert({prev, word[i]});
        prev = word[i];
    }
    return pairs;
}

static std::vector<std::string> bpe(
    llama_clip_tokenizer * tok,
    const std::string & token
) {
    // Convert token to a list of characters (each as a string)
    // CLIP BPE: append </w> to the LAST character, not as a separate token
    // This matches the Python CLIP tokenizer: word = tuple(token[:-1]) + (token[-1] + "</w>",)
    // The merges file references tokens with </w> attached (e.g., "e n</w>" merges "e" with "n</w>")
    std::vector<std::string> word;
    size_t len = token.size();
    bool has_eow = (len >= 4 && token.substr(len - 4) == "</w>");
    size_t char_end = has_eow ? len - 4 : len;
    for (size_t i = 0; i < char_end; i++) {
        if (i == char_end - 1 && has_eow) {
            // Attach </w> to the last character
            word.push_back(std::string(1, token[i]) + "</w>");
        } else {
            word.push_back(std::string(1, token[i]));
        }
    }
    if (!has_eow) {
        // No end-of-word marker, just split into characters
    } else if (char_end == 0) {
        // Token is just "</w>"
        word.push_back("</w>");
    }

    if (word.empty()) return word;

    // Iteratively merge the most frequent pairs
    while (true) {
        auto pairs = get_pairs(word);
        if (pairs.empty()) break;

        // Find the pair with the lowest rank (highest priority)
        std::pair<std::string, std::string> best_pair;
        int best_rank = INT_MAX;

        for (const auto & pair : pairs) {
            auto it = tok->bpe_ranks.find(pair);
            if (it != tok->bpe_ranks.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pair = pair;
            }
        }

        if (best_rank == INT_MAX) break;

        // Merge the best pair
        std::vector<std::string> new_word;
        size_t i = 0;
        while (i < word.size()) {
            // Find the next occurrence of best_pair.first
            size_t j = i;
            while (j < word.size() && word[j] != best_pair.first) {
                new_word.push_back(word[j]);
                j++;
            }

            if (j == word.size()) break;

            // Check if this is followed by best_pair.second
            if (j + 1 < word.size() && word[j + 1] == best_pair.second) {
                new_word.push_back(best_pair.first + best_pair.second);
                i = j + 2;
            } else {
                new_word.push_back(word[j]);
                i = j + 1;
            }
        }

        word = new_word;
        if (word.size() == 1) break;
    }

    return word;
}

//
// Loading functions
//

static bool load_vocab_json(llama_clip_tokenizer * tok, const char * path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        fprintf(stderr, "%s: failed to open vocab file: %s\n", __func__, path);
        return false;
    }

    // Simple JSON parser for vocab.json format: {"token": id, ...}
    std::string content((std::istreambuf_iterator<char>(file)),
                         std::istreambuf_iterator<char>());

    // Parse JSON manually (simple key-value pairs)
    size_t pos = content.find('{');
    if (pos == std::string::npos) return false;

    pos++;
    while (pos < content.size()) {
        // Skip whitespace
        while (pos < content.size() && std::isspace(content[pos])) pos++;
        if (pos >= content.size() || content[pos] == '}') break;

        // Parse key (token string)
        if (content[pos] != '"') {
            pos++;
            continue;
        }
        pos++;

        std::string token;
        while (pos < content.size() && content[pos] != '"') {
            if (content[pos] == '\\' && pos + 1 < content.size()) {
                pos++;
                switch (content[pos]) {
                    case 'n': token += '\n'; break;
                    case 'r': token += '\r'; break;
                    case 't': token += '\t'; break;
                    case '\\': token += '\\'; break;
                    case '"': token += '"'; break;
                    case 'u': {
                        // Unicode escape \uXXXX
                        if (pos + 4 < content.size()) {
                            std::string hex = content.substr(pos + 1, 4);
                            int codepoint = std::stoi(hex, nullptr, 16);
                            if (codepoint < 0x80) {
                                token += static_cast<char>(codepoint);
                            } else if (codepoint < 0x800) {
                                token += static_cast<char>(0xC0 | (codepoint >> 6));
                                token += static_cast<char>(0x80 | (codepoint & 0x3F));
                            } else {
                                token += static_cast<char>(0xE0 | (codepoint >> 12));
                                token += static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
                                token += static_cast<char>(0x80 | (codepoint & 0x3F));
                            }
                            pos += 4;
                        }
                        break;
                    }
                    default: token += content[pos]; break;
                }
            } else {
                token += content[pos];
            }
            pos++;
        }
        pos++; // Skip closing quote

        // Skip to colon
        while (pos < content.size() && content[pos] != ':') pos++;
        pos++;

        // Skip whitespace
        while (pos < content.size() && std::isspace(content[pos])) pos++;

        // Parse ID
        std::string id_str;
        while (pos < content.size() && (std::isdigit(content[pos]) || content[pos] == '-')) {
            id_str += content[pos];
            pos++;
        }

        if (!id_str.empty()) {
            int32_t id = std::stoi(id_str);
            tok->encoder[token] = id;

            // Ensure decoder is large enough
            if (id >= 0) {
                if (static_cast<size_t>(id) >= tok->decoder.size()) {
                    tok->decoder.resize(id + 1);
                }
                tok->decoder[id] = token;
            }
        }

        // Skip to next entry
        while (pos < content.size() && content[pos] != ',' && content[pos] != '}') pos++;
        if (content[pos] == ',') pos++;
    }

    return tok->encoder.size() > 0;
}

static bool load_merges_txt(llama_clip_tokenizer * tok, const char * path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        fprintf(stderr, "%s: failed to open merges file: %s\n", __func__, path);
        return false;
    }

    std::string line;
    int rank = 0;

    // Skip header line if present
    if (std::getline(file, line)) {
        if (line.find("#version") != std::string::npos) {
            // Skip version header
        } else {
            // Not a header, process as merge
            std::istringstream iss(line);
            std::string first, second;
            if (iss >> first >> second) {
                tok->bpe_ranks[{first, second}] = rank++;
            }
        }
    }

    while (std::getline(file, line)) {
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string first, second;
        if (iss >> first >> second) {
            tok->bpe_ranks[{first, second}] = rank++;
        }
    }

    return tok->bpe_ranks.size() > 0;
}

//
// Public API implementation
//

struct llama_clip_tokenizer_params llama_clip_tokenizer_default_params(void) {
    struct llama_clip_tokenizer_params params = {};
    params.vocab_path = nullptr;
    params.merges_path = nullptr;
    params.gguf_path = nullptr;
    params.max_length = CLIP_MAX_LENGTH;
    params.add_bos = true;
    params.add_eos = true;
    params.pad_to_max = true;
    return params;
}

struct llama_clip_tokenizer * llama_clip_tokenizer_create(
    struct llama_clip_tokenizer_params params
) {
    llama_clip_tokenizer * tok = new (std::nothrow) llama_clip_tokenizer();
    if (!tok) return nullptr;

    tok->max_length = params.max_length > 0 ? params.max_length : CLIP_MAX_LENGTH;
    tok->add_bos = params.add_bos;
    tok->add_eos = params.add_eos;
    tok->pad_to_max = params.pad_to_max;

    // Initialize byte encoder
    init_byte_encoder(tok);

    // CLIP pre-tokenization pattern (GPT-2 style)
    // Matches: contractions, words, numbers, non-whitespace
    try {
        tok->pat = std::regex(
            R"(<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]+|[^\s\w]+)",
            std::regex::optimize
        );
    } catch (const std::regex_error & e) {
        fprintf(stderr, "%s: regex error: %s\n", __func__, e.what());
        delete tok;
        return nullptr;
    }

    // Load vocab and merges
    if (params.vocab_path && params.merges_path) {
        if (!load_vocab_json(tok, params.vocab_path)) {
            fprintf(stderr, "%s: failed to load vocab from %s\n", __func__, params.vocab_path);
            delete tok;
            return nullptr;
        }
        if (!load_merges_txt(tok, params.merges_path)) {
            fprintf(stderr, "%s: failed to load merges from %s\n", __func__, params.merges_path);
            delete tok;
            return nullptr;
        }
    } else if (params.gguf_path) {
        // Try loading from GGUF
        llama_clip_tokenizer * loaded = llama_clip_tokenizer_from_gguf(params.gguf_path);
        if (loaded) {
            delete tok;
            return loaded;
        }
        fprintf(stderr, "%s: GGUF does not contain tokenizer data\n", __func__);
        delete tok;
        return nullptr;
    } else {
        fprintf(stderr, "%s: no vocab/merges path or GGUF path provided\n", __func__);
        delete tok;
        return nullptr;
    }

    return tok;
}

struct llama_clip_tokenizer * llama_clip_tokenizer_from_gguf(const char * gguf_path) {
    if (!gguf_path) return nullptr;

    // Open GGUF file
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ nullptr,
    };

    struct gguf_context * gguf_ctx = gguf_init_from_file(gguf_path, params);
    if (!gguf_ctx) {
        return nullptr;
    }

    // Check for tokenizer metadata
    int vocab_key = gguf_find_key(gguf_ctx, "tokenizer.ggml.tokens");
    int merges_key = gguf_find_key(gguf_ctx, "tokenizer.ggml.merges");

    if (vocab_key < 0 || merges_key < 0) {
        gguf_free(gguf_ctx);
        return nullptr;
    }

    llama_clip_tokenizer * tok = new (std::nothrow) llama_clip_tokenizer();
    if (!tok) {
        gguf_free(gguf_ctx);
        return nullptr;
    }

    tok->max_length = CLIP_MAX_LENGTH;
    tok->add_bos = true;
    tok->add_eos = true;
    tok->pad_to_max = true;

    init_byte_encoder(tok);

    try {
        tok->pat = std::regex(
            R"(<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]+|[^\s\w]+)",
            std::regex::optimize
        );
    } catch (const std::regex_error & e) {
        delete tok;
        gguf_free(gguf_ctx);
        return nullptr;
    }

    // Load tokens
    int n_vocab = gguf_get_arr_n(gguf_ctx, vocab_key);
    tok->decoder.resize(n_vocab);

    for (int i = 0; i < n_vocab; i++) {
        const char * token = gguf_get_arr_str(gguf_ctx, vocab_key, i);
        if (token) {
            tok->encoder[token] = i;
            tok->decoder[i] = token;
        }
    }

    // Load merges
    int n_merges = gguf_get_arr_n(gguf_ctx, merges_key);
    for (int i = 0; i < n_merges; i++) {
        const char * merge = gguf_get_arr_str(gguf_ctx, merges_key, i);
        if (merge) {
            std::string merge_str(merge);
            size_t space_pos = merge_str.find(' ');
            if (space_pos != std::string::npos) {
                std::string first = merge_str.substr(0, space_pos);
                std::string second = merge_str.substr(space_pos + 1);
                tok->bpe_ranks[{first, second}] = i;
            }
        }
    }

    gguf_free(gguf_ctx);

    if (tok->encoder.empty() || tok->bpe_ranks.empty()) {
        delete tok;
        return nullptr;
    }

    return tok;
}

void llama_clip_tokenizer_free(struct llama_clip_tokenizer * tokenizer) {
    delete tokenizer;
}

int llama_clip_tokenize(
    struct llama_clip_tokenizer * tokenizer,
    const char * text,
    int32_t * output_ids,
    int max_output_len
) {
    if (!tokenizer || !text || !output_ids || max_output_len <= 0) {
        return 0;
    }

    std::vector<int32_t> tokens;

    // Add BOS token
    if (tokenizer->add_bos) {
        tokens.push_back(CLIP_BOS_TOKEN_ID);
    }

    // Convert text to lowercase (CLIP normalizes to lowercase)
    std::string input(text);
    std::transform(input.begin(), input.end(), input.begin(),
        [](unsigned char c) { return std::tolower(c); });

    // Pre-tokenization: split text using regex
    std::sregex_iterator iter(input.begin(), input.end(), tokenizer->pat);
    std::sregex_iterator end;

    while (iter != end) {
        std::string word = iter->str();

        // Encode to byte-level representation
        std::string encoded = encode_bytes(tokenizer, word);

        // Add end-of-word marker (</w>)
        encoded += "</w>";

        // Apply BPE
        std::vector<std::string> bpe_tokens = bpe(tokenizer, encoded);

        // Convert to token IDs
        for (const auto & tok_str : bpe_tokens) {
            auto it = tokenizer->encoder.find(tok_str);
            if (it != tokenizer->encoder.end()) {
                tokens.push_back(it->second);
            } else {
                // Unknown token - skip or use special handling
                // CLIP doesn't have an UNK token, tokens should always be found
            }
        }

        ++iter;
    }

    // Add EOS token
    if (tokenizer->add_eos) {
        tokens.push_back(CLIP_EOS_TOKEN_ID);
    }

    // Truncate if necessary
    int effective_max = std::min(max_output_len, tokenizer->max_length);
    if (static_cast<int>(tokens.size()) > effective_max) {
        tokens.resize(effective_max);
        // Ensure EOS is present
        if (tokenizer->add_eos && tokens.back() != CLIP_EOS_TOKEN_ID) {
            tokens.back() = CLIP_EOS_TOKEN_ID;
        }
    }

    // Pad if requested
    if (tokenizer->pad_to_max) {
        while (static_cast<int>(tokens.size()) < effective_max) {
            tokens.push_back(CLIP_PAD_TOKEN_ID);
        }
    }

    // Copy to output
    int n_tokens = std::min(static_cast<int>(tokens.size()), max_output_len);
    for (int i = 0; i < n_tokens; i++) {
        output_ids[i] = tokens[i];
    }

    return n_tokens;
}

// Parse emphasis markers in text and return segments with weights
// Returns vector of {text_segment, weight}
static std::vector<std::pair<std::string, float>> parse_emphasis(const char * text) {
    std::vector<std::pair<std::string, float>> segments;
    if (!text) return segments;

    std::string input(text);
    std::string current;
    std::vector<float> weight_stack;
    weight_stack.push_back(1.0f);

    for (size_t i = 0; i < input.size(); i++) {
        char c = input[i];

        // Handle escape sequences
        if (c == '\\' && i + 1 < input.size()) {
            char next = input[i + 1];
            if (next == '(' || next == ')' || next == '[' || next == ']') {
                current += next;
                i++;
                continue;
            }
        }

        if (c == '(') {
            // Flush current segment
            if (!current.empty()) {
                segments.push_back({current, weight_stack.back()});
                current.clear();
            }
            // Push new weight level (1.1x by default, may be overridden by :weight)
            weight_stack.push_back(weight_stack.back() * 1.1f);
        } else if (c == ')') {
            if (weight_stack.size() > 1) {
                // Check for explicit weight :N.N before closing paren
                size_t colon_pos = current.rfind(':');
                float explicit_weight = 0.0f;
                std::string text_part = current;

                if (colon_pos != std::string::npos) {
                    std::string weight_str = current.substr(colon_pos + 1);
                    char * end = nullptr;
                    explicit_weight = strtof(weight_str.c_str(), &end);
                    if (end != weight_str.c_str() && *end == '\0' && explicit_weight > 0.0f) {
                        text_part = current.substr(0, colon_pos);
                        // Replace the auto-computed weight with explicit
                        float parent = (weight_stack.size() > 2) ? weight_stack[weight_stack.size() - 2] : 1.0f;
                        weight_stack.back() = parent * explicit_weight;
                    }
                }

                if (!text_part.empty()) {
                    segments.push_back({text_part, weight_stack.back()});
                }
                current.clear();
                weight_stack.pop_back();
            } else {
                current += c;
            }
        } else if (c == '[') {
            // Flush current segment
            if (!current.empty()) {
                segments.push_back({current, weight_stack.back()});
                current.clear();
            }
            // Push de-emphasis (1/1.1)
            weight_stack.push_back(weight_stack.back() / 1.1f);
        } else if (c == ']') {
            if (weight_stack.size() > 1) {
                if (!current.empty()) {
                    segments.push_back({current, weight_stack.back()});
                    current.clear();
                }
                weight_stack.pop_back();
            } else {
                current += c;
            }
        } else {
            current += c;
        }
    }

    // Flush remaining text
    if (!current.empty()) {
        segments.push_back({current, weight_stack.back()});
    }

    return segments;
}

int llama_clip_tokenize_weighted(
    struct llama_clip_tokenizer * tokenizer,
    const char * text,
    int32_t * output_ids,
    float * output_weights,
    int max_output_len
) {
    if (!tokenizer || !text || !output_ids || !output_weights || max_output_len <= 0) {
        return 0;
    }

    // Parse emphasis markers
    auto segments = parse_emphasis(text);

    std::vector<int32_t> tokens;
    std::vector<float> weights;

    // Add BOS token
    if (tokenizer->add_bos) {
        tokens.push_back(CLIP_BOS_TOKEN_ID);
        weights.push_back(1.0f);
    }

    // Tokenize each segment and assign its weight
    for (const auto & seg : segments) {
        std::string input = seg.first;
        float weight = seg.second;

        // Convert to lowercase
        std::transform(input.begin(), input.end(), input.begin(),
            [](unsigned char c) { return std::tolower(c); });

        // Pre-tokenization with regex
        std::sregex_iterator iter(input.begin(), input.end(), tokenizer->pat);
        std::sregex_iterator end;

        while (iter != end) {
            std::string word = iter->str();
            std::string encoded = encode_bytes(tokenizer, word);
            encoded += "</w>";

            std::vector<std::string> bpe_tokens = bpe(tokenizer, encoded);

            for (const auto & tok_str : bpe_tokens) {
                auto it = tokenizer->encoder.find(tok_str);
                if (it != tokenizer->encoder.end()) {
                    tokens.push_back(it->second);
                    weights.push_back(weight);
                }
            }
            ++iter;
        }
    }

    // Add EOS token
    if (tokenizer->add_eos) {
        tokens.push_back(CLIP_EOS_TOKEN_ID);
        weights.push_back(1.0f);
    }

    // Truncate
    int effective_max = std::min(max_output_len, tokenizer->max_length);
    if (static_cast<int>(tokens.size()) > effective_max) {
        tokens.resize(effective_max);
        weights.resize(effective_max);
        if (tokenizer->add_eos && tokens.back() != CLIP_EOS_TOKEN_ID) {
            tokens.back() = CLIP_EOS_TOKEN_ID;
            weights.back() = 1.0f;
        }
    }

    // Pad
    if (tokenizer->pad_to_max) {
        while (static_cast<int>(tokens.size()) < effective_max) {
            tokens.push_back(CLIP_PAD_TOKEN_ID);
            weights.push_back(1.0f);
        }
    }

    // Copy to output
    int n_tokens = std::min(static_cast<int>(tokens.size()), max_output_len);
    for (int i = 0; i < n_tokens; i++) {
        output_ids[i] = tokens[i];
        output_weights[i] = weights[i];
    }

    return n_tokens;
}

char * llama_clip_decode(
    struct llama_clip_tokenizer * tokenizer,
    const int32_t * token_ids,
    int n_tokens
) {
    if (!tokenizer || !token_ids || n_tokens <= 0) {
        return nullptr;
    }

    std::string result;

    for (int i = 0; i < n_tokens; i++) {
        int32_t id = token_ids[i];

        // Skip special tokens
        if (id == CLIP_BOS_TOKEN_ID || id == CLIP_EOS_TOKEN_ID || id == CLIP_PAD_TOKEN_ID) {
            continue;
        }

        if (id >= 0 && static_cast<size_t>(id) < tokenizer->decoder.size()) {
            std::string token = tokenizer->decoder[id];

            // Remove end-of-word marker
            size_t pos = token.find("</w>");
            if (pos != std::string::npos) {
                token = token.substr(0, pos) + " ";
            }

            // Decode byte-level encoding
            result += decode_bytes(tokenizer, token);
        }
    }

    // Trim trailing space
    while (!result.empty() && result.back() == ' ') {
        result.pop_back();
    }

    char * output = static_cast<char *>(malloc(result.size() + 1));
    if (output) {
        memcpy(output, result.c_str(), result.size() + 1);
    }
    return output;
}

void llama_clip_decode_free(char * text) {
    free(text);
}

int llama_clip_tokenizer_vocab_size(struct llama_clip_tokenizer * tokenizer) {
    return tokenizer ? static_cast<int>(tokenizer->decoder.size()) : 0;
}

const char * llama_clip_tokenizer_token_text(
    struct llama_clip_tokenizer * tokenizer,
    int32_t token_id
) {
    if (!tokenizer || token_id < 0 || static_cast<size_t>(token_id) >= tokenizer->decoder.size()) {
        return nullptr;
    }
    return tokenizer->decoder[token_id].c_str();
}

int32_t llama_clip_tokenizer_token_id(
    struct llama_clip_tokenizer * tokenizer,
    const char * text
) {
    if (!tokenizer || !text) {
        return -1;
    }
    auto it = tokenizer->encoder.find(text);
    if (it != tokenizer->encoder.end()) {
        return it->second;
    }
    return -1;
}
