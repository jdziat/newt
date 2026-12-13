#pragma once

// Self-contained digests for checkpointing and the S3 uploader: SHA-256 (FIPS 180-4), HMAC-SHA256 (RFC 2104), MD5 (RFC 1321, only for the S3 Content-MD5
// header, never as a security primitive), hex and base64. No OpenSSL dependency, so the checkpoint code builds everywhere the trainer does.

#include <cstddef>
#include <cstdint>
#include <string>

class sal_sha256 {
public:
    sal_sha256() { reset(); }
    void reset();
    void update(const void * data, size_t n);
    void final(uint8_t out[32]);   // the object is reset afterwards
    std::string final_hex();
private:
    void block(const uint8_t * p);
    uint32_t h_[8];
    uint8_t  buf_[64];
    uint64_t len_ = 0;
    size_t   fill_ = 0;
};

class sal_md5 {
public:
    sal_md5() { reset(); }
    void reset();
    void update(const void * data, size_t n);
    void final(uint8_t out[16]);
private:
    void block(const uint8_t * p);
    uint32_t h_[4];
    uint8_t  buf_[64];
    uint64_t len_ = 0;
    size_t   fill_ = 0;
};

std::string sal_sha256_hex(const void * data, size_t n);
std::string sal_sha256_hex(const std::string & s);
std::string sal_sha256_raw(const std::string & s);                        // 32 raw bytes
std::string sal_hmac_sha256(const std::string & key, const std::string & msg);   // 32 raw bytes
std::string sal_md5_raw(const void * data, size_t n);                     // 16 raw bytes
std::string sal_hex(const void * data, size_t n);                         // lowercase
std::string sal_base64(const void * data, size_t n);
bool        sal_sha256_file(const std::string & path, std::string * hex, uint64_t * size, std::string * err);   // streamed, 1 MiB reads
