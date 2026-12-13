#include "llama-io.h"

#include <stdexcept>

void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read_to(&str_size, sizeof(str_size));

    // State archives are untrusted input, and allocators do not need a
    // multi-gigabyte temporary just because the stream contains one bad length.
    static constexpr uint32_t MAX_STATE_STRING_BYTES = 16u * 1024u * 1024u;
    if (str_size > MAX_STATE_STRING_BYTES) {
        throw std::runtime_error("state string length exceeds limit");
    }

    str.assign((const char *) read(str_size), str_size);
}
