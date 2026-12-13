#include "llama-hash.h"

#include <cstdio>
#include <algorithm>
#include <cstring>
#include <vector>

namespace {
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2 };
}

void sal_sha256::reset() {
    static const uint32_t iv[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    memcpy(h_, iv, sizeof h_);
    len_ = 0; fill_ = 0;
}
void sal_sha256::block(const uint8_t * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) w[i] = ((uint32_t) p[4 * i] << 24) | ((uint32_t) p[4 * i + 1] << 16) | ((uint32_t) p[4 * i + 2] << 8) | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
}
void sal_sha256::update(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    len_ += n;
    if (fill_) {
        const size_t take = std::min(n, 64 - fill_);
        memcpy(buf_ + fill_, p, take);
        fill_ += take; p += take; n -= take;
        if (fill_ == 64) { block(buf_); fill_ = 0; }
    }
    while (n >= 64) { block(p); p += 64; n -= 64; }
    if (n) { memcpy(buf_, p, n); fill_ = n; }
}
void sal_sha256::final(uint8_t out[32]) {
    const uint64_t bits = len_ * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    pad = 0;
    while (fill_ != 56) update(&pad, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = (uint8_t) (bits >> (56 - 8 * i));
    update(lb, 8);
    for (int i = 0; i < 8; ++i) { out[4 * i] = (uint8_t) (h_[i] >> 24); out[4 * i + 1] = (uint8_t) (h_[i] >> 16); out[4 * i + 2] = (uint8_t) (h_[i] >> 8); out[4 * i + 3] = (uint8_t) h_[i]; }
    reset();
}
std::string sal_sha256::final_hex() { uint8_t o[32]; final(o); return sal_hex(o, 32); }

void sal_md5::reset() { h_[0] = 0x67452301; h_[1] = 0xefcdab89; h_[2] = 0x98badcfe; h_[3] = 0x10325476; len_ = 0; fill_ = 0; }
void sal_md5::block(const uint8_t * p) {
    static const int S[64] = { 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
                               4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21 };
    // K[i] = floor(2^32 * |sin(i + 1)|) written out: a table, not a libm call, so the digest never depends on the platform's sin
    static const uint32_t K[64] = {
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391 };
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = (uint32_t) p[4 * i] | ((uint32_t) p[4 * i + 1] << 8) | ((uint32_t) p[4 * i + 2] << 16) | ((uint32_t) p[4 * i + 3] << 24);
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    for (int i = 0; i < 64; ++i) {
        uint32_t f; int g;
        if (i < 16)      { f = (b & c) | (~b & d); g = i; }
        else if (i < 32) { f = (d & b) | (~d & c); g = (5 * i + 1) % 16; }
        else if (i < 48) { f = b ^ c ^ d;          g = (3 * i + 5) % 16; }
        else             { f = c ^ (b | ~d);       g = (7 * i) % 16; }
        const uint32_t tmp = d; d = c; c = b;
        b = b + rotl(a + f + K[i] + m[g], S[i]);
        a = tmp;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
}
void sal_md5::update(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    len_ += n;
    if (fill_) {
        const size_t take = std::min(n, 64 - fill_);
        memcpy(buf_ + fill_, p, take);
        fill_ += take; p += take; n -= take;
        if (fill_ == 64) { block(buf_); fill_ = 0; }
    }
    while (n >= 64) { block(p); p += 64; n -= 64; }
    if (n) { memcpy(buf_, p, n); fill_ = n; }
}
void sal_md5::final(uint8_t out[16]) {
    const uint64_t bits = len_ * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    pad = 0;
    while (fill_ != 56) update(&pad, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = (uint8_t) (bits >> (8 * i));
    update(lb, 8);
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) out[4 * i + j] = (uint8_t) (h_[i] >> (8 * j));
    reset();
}

std::string sal_hex(const void * data, size_t n) {
    static const char * d = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) { const uint8_t b = ((const uint8_t *) data)[i]; s[2 * i] = d[b >> 4]; s[2 * i + 1] = d[b & 15]; }
    return s;
}
std::string sal_sha256_raw(const std::string & s) {
    sal_sha256 h; h.update(s.data(), s.size());
    uint8_t o[32]; h.final(o);
    return std::string((const char *) o, 32);
}
std::string sal_sha256_hex(const void * data, size_t n) { sal_sha256 h; h.update(data, n); return h.final_hex(); }
std::string sal_sha256_hex(const std::string & s) { return sal_sha256_hex(s.data(), s.size()); }
std::string sal_hmac_sha256(const std::string & key_in, const std::string & msg) {
    std::string key = key_in.size() > 64 ? sal_sha256_raw(key_in) : key_in;
    key.resize(64, '\0');
    std::string ipad(64, 0), opad(64, 0);
    for (int i = 0; i < 64; ++i) { ipad[i] = (char) (key[i] ^ 0x36); opad[i] = (char) (key[i] ^ 0x5c); }
    return sal_sha256_raw(opad + sal_sha256_raw(ipad + msg));
}
std::string sal_md5_raw(const void * data, size_t n) {
    sal_md5 h; h.update(data, n);
    uint8_t o[16]; h.final(o);
    return std::string((const char *) o, 16);
}
std::string sal_base64(const void * data, size_t n) {
    static const char * t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t * p = (const uint8_t *) data;
    std::string s;
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = ((uint32_t) p[i] << 16) | (i + 1 < n ? (uint32_t) p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        s += t[(v >> 18) & 63]; s += t[(v >> 12) & 63];
        s += i + 1 < n ? t[(v >> 6) & 63] : '=';
        s += i + 2 < n ? t[v & 63] : '=';
    }
    return s;
}
bool sal_sha256_file(const std::string & path, std::string * hex, uint64_t * size, std::string * err) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    sal_sha256 h;
    std::vector<uint8_t> buf(1 << 20);
    uint64_t total = 0;
    for (;;) {
        const size_t n = fread(buf.data(), 1, buf.size(), f);
        if (n) { h.update(buf.data(), n); total += n; }
        if (n < buf.size()) {
            if (ferror(f)) { fclose(f); if (err) *err = "read error on " + path; return false; }
            break;
        }
    }
    fclose(f);
    if (hex) *hex = h.final_hex();
    if (size) *size = total;
    return true;
}
