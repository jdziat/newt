#include "llama-io.h"

#include <stdexcept>
#include <vector>
void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read(&str_size, sizeof(str_size));

    // State archives are untrusted input, and allocators do not need a
    // multi-gigabyte temporary just because the stream contains one bad length.
    static constexpr uint32_t MAX_STATE_STRING_BYTES = 16u * 1024u * 1024u;
    if (str_size > MAX_STATE_STRING_BYTES) {
        throw std::runtime_error("state string length exceeds limit");
    }

    std::vector<char> buf(str_size);
    read(buf.data(), str_size);

    str.assign(buf.data(), str_size);
}
