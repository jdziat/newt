#include "llama-ckpt.h"
#include "llama-hash.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <sys/types.h>
#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <process.h>
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
using ssize_t = ptrdiff_t;
static inline int sckp_mkdir(const char * p) { return _mkdir(p); }
static inline int sckp_unlink(const char * p) { return _unlink(p); }
static inline int sckp_fsync(int fd) { return _commit(fd); }
static inline long sckp_getpid() { return (long) _getpid(); }
static inline int sckp_open_wr(const char * p) { return _open(p, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE); }
static inline int sckp_open_rd(const char * p) { return _open(p, _O_RDONLY | _O_BINARY); }
static inline int sckp_close(int fd) { return _close(fd); }
static inline ssize_t sckp_write(int fd, const void * b, size_t n) { return (ssize_t) _write(fd, b, (unsigned int) std::min<size_t>(n, 1u << 30)); }
static inline ssize_t sckp_pread(int fd, void * b, size_t n, uint64_t off) {
    if (_lseeki64(fd, (__int64) off, SEEK_SET) < 0) return -1;
    return (ssize_t) _read(fd, b, (unsigned int) std::min<size_t>(n, 1u << 30));
}
#else
#include <dirent.h>
#include <unistd.h>
static inline int sckp_mkdir(const char * p) { return mkdir(p, 0755); }
static inline int sckp_unlink(const char * p) { return unlink(p); }
static inline int sckp_fsync(int fd) { return fsync(fd); }
static inline long sckp_getpid() { return (long) getpid(); }
static inline int sckp_open_wr(const char * p) { return ::open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644); }
static inline int sckp_open_rd(const char * p) { return ::open(p, O_RDONLY); }
static inline int sckp_close(int fd) { return ::close(fd); }
static inline ssize_t sckp_write(int fd, const void * b, size_t n) { return ::write(fd, b, n); }
static inline ssize_t sckp_pread(int fd, void * b, size_t n, uint64_t off) { return ::pread(fd, b, n, (off_t) off); }
#endif

namespace {

const char   MAGIC[8]     = { 'S', 'C', 'K', 'P', '0', '0', '0', '1' };
const char   END_MAGIC[8] = { 'S', 'C', 'K', 'P', 'E', 'N', 'D', '1' };
const char * TRAILER      = "\nsha256 ";

std::string errno_str() { return strerror(errno); }

// ---------------------------------------------------------------------------------------------------------------------------------
// a strict little JSON reader / writer for the manifest (objects of strings, numbers, arrays, nested objects; no unicode escapes beyond \uXXXX < 0x80)
// ---------------------------------------------------------------------------------------------------------------------------------
std::string jstr(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\t': o += "\\t"; break;
            case '\r': o += "\\r"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o += (char) c;
        }
    }
    return o + "\"";
}

struct jval {
    enum kind_t { NUL, NUM, STR, ARR, OBJ } kind = NUL;
    double num = 0; std::string i64s;   // numbers keep their text so a 64-bit step is not rounded through double
    std::string str;
    std::vector<jval> arr;
    std::vector<std::pair<std::string, jval>> obj;
    const jval * get(const std::string & k) const { for (auto & kv : obj) if (kv.first == k) return &kv.second; return nullptr; }
};

struct jparser {
    const std::string & s; size_t i = 0; bool bad = false; int depth = 0;
    explicit jparser(const std::string & t) : s(t) {}
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) ++i; }
    bool lit(char c) { ws(); if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
    std::string str_() {
        std::string o;
        if (!lit('"')) { bad = true; return o; }
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c == '\\') {
                if (i >= s.size()) { bad = true; return o; }
                const char e = s[i++];
                switch (e) {
                    case 'n': o += '\n'; break; case 't': o += '\t'; break; case 'r': o += '\r'; break;
                    case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break;
                    case 'u': { if (i + 4 > s.size()) { bad = true; return o; } o += (char) strtol(s.substr(i, 4).c_str(), nullptr, 16); i += 4; break; }
                    default: bad = true; return o;
                }
            } else o += c;
        }
        if (i >= s.size()) { bad = true; return o; }
        ++i;
        return o;
    }
    jval val() {
        jval v; ws();
        if (bad || i >= s.size() || ++depth > 32) { bad = true; return v; }
        if (s[i] == '"') { v.kind = jval::STR; v.str = str_(); }
        else if (s[i] == '{') {
            ++i; v.kind = jval::OBJ;
            if (!lit('}')) {
                do { std::string k = str_(); if (!lit(':')) { bad = true; break; } jval x = val(); v.obj.push_back({ k, std::move(x) }); } while (!bad && lit(','));
                if (!bad && !lit('}')) bad = true;
            }
        } else if (s[i] == '[') {
            ++i; v.kind = jval::ARR;
            if (!lit(']')) {
                do { v.arr.push_back(val()); } while (!bad && lit(','));
                if (!bad && !lit(']')) bad = true;
            }
        } else if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
            size_t j = i; while (j < s.size() && (s[j] == '-' || s[j] == '+' || s[j] == '.' || s[j] == 'e' || s[j] == 'E' || (s[j] >= '0' && s[j] <= '9'))) ++j;
            v.kind = jval::NUM; v.i64s = s.substr(i, j - i); v.num = atof(v.i64s.c_str()); i = j;
        } else bad = true;
        --depth;
        return v;
    }
};

bool as_i64(const jval * v, int64_t * o) {
    if (!v || v->kind != jval::NUM || v->i64s.empty() || v->i64s.find_first_of(".eE") != std::string::npos) return false;
    errno = 0; char * e = nullptr;
    const long long x = strtoll(v->i64s.c_str(), &e, 10);
    if (errno || *e) return false;
    *o = x; return true;
}
bool as_u64(const jval * v, uint64_t * o) { int64_t x; if (!as_i64(v, &x) || x < 0) return false; *o = (uint64_t) x; return true; }

std::string utc_now() {
    time_t t = time(nullptr); struct tm g;
#ifdef _WIN32
    gmtime_s(&g, &t);
#else
    gmtime_r(&t, &g);
#endif
    char b[32]; strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &g);
    return b;
}

std::string manifest_body(const sckp_manifest & m) {
    std::string o = "{\n";
    o += "  \"version\": " + std::to_string(m.version) + ",\n";
    o += "  \"step\": " + std::to_string(m.step) + ",\n";
    o += "  \"created_utc\": " + jstr(m.created_utc) + ",\n";
    o += "  \"identity\": {\"model_id\": " + jstr(m.id.model_id) + ", \"config_hash\": " + jstr(m.id.config_hash) + ", \"world_size\": " + std::to_string(m.id.world_size) +
         ", \"layout\": " + jstr(m.id.layout) + "},\n";
    o += "  \"meta\": {";
    bool first = true;
    for (const auto & kv : m.meta) { o += (first ? "" : ", ") + jstr(kv.first) + ": " + jstr(kv.second); first = false; }
    o += "},\n  \"files\": [";
    first = true;
    for (const auto & f : m.files) {
        o += std::string(first ? "\n    " : ",\n    ") + "{\"name\": " + jstr(f.name) + ", \"size\": " + std::to_string(f.size) + ", \"sha256\": " + jstr(f.sha256) + ", \"rank\": " + std::to_string(f.rank) + "}";
        first = false;
    }
    o += "\n  ]\n}";
    return o;
}

// A file name from a manifest (which a store or a disk may have altered) becomes a path: one plain component, no separators, no "..", no control bytes (a NUL would end
// the path early), and never the manifest itself.
bool safe_name(const std::string & n) {
    if (n.empty() || n.size() > 255 || n[0] == '.' || n.find('/') != std::string::npos || n.find('\\') != std::string::npos || n.find("..") != std::string::npos || n == "manifest.json") return false;
    for (unsigned char c : n) if (c < 0x20 || c == 0x7f) return false;
    return true;
}

bool rm_rf(const std::string & p) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) return !ec;
    std::filesystem::remove_all(p, ec);
    return !ec;
}

} // namespace

bool sckp_fsync_dir(const std::string & dir) {
#ifdef _WIN32
    (void) dir;
    return true;
#else
    const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd < 0) return false;
    const bool ok = fsync(fd) == 0;
    close(fd);
    return ok;
#endif
}

bool sckp_atomic_write_file(const std::string & path, const std::string & bytes, std::string * err) {
    const std::string tmp = path + ".tmp-" + std::to_string(sckp_getpid());
    const int fd = sckp_open_wr(tmp.c_str());
    if (fd < 0) { if (err) *err = "cannot create " + tmp + ": " + errno_str(); return false; }
    size_t off = 0;
    while (off < bytes.size()) {
        const ssize_t n = sckp_write(fd, bytes.data() + off, bytes.size() - off);
        if (n < 0) { if (errno == EINTR) continue; if (err) *err = "write " + tmp + ": " + errno_str(); sckp_close(fd); sckp_unlink(tmp.c_str()); return false; }
        off += (size_t) n;
    }
    if (sckp_fsync(fd) != 0) { if (err) *err = "fsync " + tmp + ": " + errno_str(); sckp_close(fd); sckp_unlink(tmp.c_str()); return false; }
    sckp_close(fd);
#ifdef _WIN32
    sckp_unlink(path.c_str());
#endif
    if (rename(tmp.c_str(), path.c_str()) != 0) { if (err) *err = "rename " + tmp + ": " + errno_str(); sckp_unlink(tmp.c_str()); return false; }
    const size_t sl = path.rfind('/');
    sckp_fsync_dir(sl == std::string::npos ? "." : path.substr(0, sl));
    return true;
}

std::string sckp_hash_config(const std::vector<std::pair<std::string, std::string>> & kv_in) {
    auto kv = kv_in;
    std::sort(kv.begin(), kv.end());
    std::string s;
    for (auto & p : kv) s += p.first + "=" + p.second + "\n";
    return sal_sha256_hex(s);
}

std::string sckp_meta_i64(int64_t v) { return std::to_string(v); }
bool sckp_meta_get_i64(const std::map<std::string, std::string> & m, const std::string & k, int64_t * v) {
    auto it = m.find(k);
    if (it == m.end() || it->second.empty()) return false;
    errno = 0; char * e = nullptr;
    const long long x = strtoll(it->second.c_str(), &e, 10);
    if (errno || *e) return false;
    *v = x; return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// container writer
// ---------------------------------------------------------------------------------------------------------------------------------
sckp_file_writer::~sckp_file_writer() { if (fd_ >= 0) { sckp_close(fd_); fd_ = -1; } }

bool sckp_file_writer::write_all(const void * p, size_t n, std::string * err) {
    const char * c = (const char *) p;
    while (n) {
        const ssize_t w = sckp_write(fd_, c, n);
        if (w < 0) { if (errno == EINTR) continue; if (err) *err = "write " + path_ + ": " + errno_str(); bad_ = true; return false; }
        c += w; n -= (size_t) w; bytes_ += (uint64_t) w;
    }
    return true;
}
bool sckp_file_writer::open(const std::string & path, std::string * err) {
    path_ = path;
    fd_ = sckp_open_wr(path.c_str());
    if (fd_ < 0) { if (err) *err = "cannot create " + path + ": " + errno_str(); return false; }
    return write_all(MAGIC, 8, err);
}
bool sckp_file_writer::add(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape, const void * data, uint64_t nbytes, std::string * err) {
    if (fd_ < 0 || bad_) { if (err) *err = "writer not open"; return false; }
    for (auto & e : entries_) if (e.name == name) { if (err) *err = "duplicate state entry name '" + name + "'"; return false; }
    sckp_entry e; e.name = name; e.dtype = dtype; e.shape = shape; e.nbytes = nbytes; e.offset = bytes_;
    if (!write_all(data, (size_t) nbytes, err)) return false;
    entries_.push_back(std::move(e));
    return true;
}
bool sckp_file_writer::close(std::string * err) {
    if (fd_ < 0) return false;
    std::string idx;
    auto p32 = [&](uint32_t v) { idx.append((const char *) &v, 4); };
    auto p64 = [&](uint64_t v) { idx.append((const char *) &v, 8); };
    p32((uint32_t) entries_.size());
    for (auto & e : entries_) {
        p32((uint32_t) e.name.size()); idx += e.name;
        p32((uint32_t) e.dtype.size()); idx += e.dtype;
        p32((uint32_t) e.shape.size()); for (int64_t d : e.shape) p64((uint64_t) d);
        p64(e.nbytes); p64(e.offset);
    }
    const uint64_t idx_off = bytes_;
    bool ok = !bad_ && write_all(idx.data(), idx.size(), err);
    const uint64_t idx_size = idx.size();
    ok = ok && write_all(&idx_off, 8, err) && write_all(&idx_size, 8, err) && write_all(END_MAGIC, 8, err);
    if (ok && sckp_fsync(fd_) != 0) { if (err) *err = "fsync " + path_ + ": " + errno_str(); ok = false; }
    sckp_close(fd_); fd_ = -1;
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// container reader
// ---------------------------------------------------------------------------------------------------------------------------------
sckp_file_reader::~sckp_file_reader() { if (fd_ >= 0) sckp_close(fd_); }

bool sckp_file_reader::open(const std::string & path, std::string * err) {
    path_ = path;
    fd_ = sckp_open_rd(path.c_str());
    auto fail = [&](const std::string & m) { if (err) *err = path + ": " + m; return false; };
    if (fd_ < 0) return fail("cannot open: " + errno_str());
    struct stat st;
    if (fstat(fd_, &st) != 0) return fail("cannot stat");
    const uint64_t sz = (uint64_t) st.st_size;
    if (sz < 8 + 24) return fail("too small to be a checkpoint state file");
    char mg[8];
    if (sckp_pread(fd_, mg, 8, 0) != 8 || memcmp(mg, MAGIC, 8) != 0) return fail("bad magic (not a checkpoint state file)");
    char foot[24];
    if (sckp_pread(fd_, foot, 24, sz - 24) != 24 || memcmp(foot + 16, END_MAGIC, 8) != 0) return fail("bad end marker (truncated file?)");
    uint64_t io, is; memcpy(&io, foot, 8); memcpy(&is, foot + 8, 8);
    if (io + is + 24 != sz || io < 8) return fail("inconsistent index");
    std::string idx(is, '\0');
    if (is && sckp_pread(fd_, &idx[0], is, io) != (ssize_t) is) return fail("cannot read the index");
    size_t i = 0; bool bad = false;
    auto g32 = [&]() -> uint32_t { if (i + 4 > idx.size()) { bad = true; return 0; } uint32_t v; memcpy(&v, idx.data() + i, 4); i += 4; return v; };
    auto g64 = [&]() -> uint64_t { if (i + 8 > idx.size()) { bad = true; return 0; } uint64_t v; memcpy(&v, idx.data() + i, 8); i += 8; return v; };
    auto gs  = [&]() -> std::string { const uint32_t n = g32(); if (bad || i + n > idx.size()) { bad = true; return ""; } std::string s = idx.substr(i, n); i += n; return s; };
    const uint32_t n = g32();
    entries_.clear();
    for (uint32_t k = 0; k < n && !bad; ++k) {
        sckp_entry e; e.name = gs(); e.dtype = gs();
        const uint32_t nd = g32();
        if (nd > 8) { bad = true; break; }
        for (uint32_t d = 0; d < nd; ++d) e.shape.push_back((int64_t) g64());
        e.nbytes = g64(); e.offset = g64();
        if (!bad && (e.offset < 8 || e.offset > io || e.nbytes > io - e.offset)) { bad = true; break; }   // no wrap of offset + nbytes
        entries_.push_back(std::move(e));
    }
    if (bad) return fail("corrupt index");
    return true;
}
const sckp_entry * sckp_file_reader::find(const std::string & name) const { for (auto & e : entries_) if (e.name == name) return &e; return nullptr; }
bool sckp_file_reader::read(const sckp_entry & e, void * dst, uint64_t cap, std::string * err) {
    if (e.nbytes > cap) { if (err) *err = "entry " + e.name + " is larger than the destination"; return false; }
    char * d = (char *) dst; uint64_t off = e.offset, left = e.nbytes;
    while (left) {
        const ssize_t n = sckp_pread(fd_, d, (size_t) std::min<uint64_t>(left, 1u << 30), off);
        if (n <= 0) { if (err) *err = "short read of " + e.name + " from " + path_; return false; }
        d += n; off += (uint64_t) n; left -= (uint64_t) n;
    }
    return true;
}
bool sckp_file_reader::read_range(const sckp_entry & e, uint64_t off, uint64_t n, void * dst, std::string * err) {
    if (off > e.nbytes || n > e.nbytes - off) { if (err) *err = "range of entry " + e.name + " is outside its payload"; return false; }
    char * d = (char *) dst; uint64_t pos = e.offset + off, left = n;
    while (left) {
        const ssize_t k = sckp_pread(fd_, d, (size_t) std::min<uint64_t>(left, 1u << 30), pos);
        if (k <= 0) { if (err) *err = "short read of " + e.name + " from " + path_; return false; }
        d += k; pos += (uint64_t) k; left -= (uint64_t) k;
    }
    return true;
}
bool sckp_file_reader::read_blob(const std::string & name, std::string * out, std::string * err) {
    const sckp_entry * e = find(name);
    if (!e) { if (err) *err = "no entry " + name + " in " + path_; return false; }
    out->assign((size_t) e->nbytes, '\0');
    return e->nbytes == 0 || read(*e, &(*out)[0], e->nbytes, err);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// manifest
// ---------------------------------------------------------------------------------------------------------------------------------
std::string sckp_dir_name(int64_t step) { char b[40]; snprintf(b, sizeof b, "ckpt-%010lld", (long long) step); return b; }

bool sckp_manifest_read(const std::string & dir, sckp_manifest * m, std::string * err) {
    const std::string path = dir + "/manifest.json";
    auto fail = [&](const std::string & why) { if (err) *err = path + ": " + why; return false; };
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return fail("cannot open (an incomplete checkpoint has no manifest)");
    std::string txt; char buf[4096]; size_t n;
    const size_t max_manifest = (size_t) 64 << 20;   // a manifest lists files and a few scalars: 64 MiB is far beyond any real one, and a hostile one must not fill the memory
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) { txt.append(buf, n); if (txt.size() > max_manifest) { fclose(f); return fail("the manifest is larger than 64 MiB"); } }
    fclose(f);
    const size_t t = txt.rfind(TRAILER);
    if (t == std::string::npos) return fail("no checksum trailer (truncated manifest)");
    std::string body = txt.substr(0, t);
    std::string want = txt.substr(t + strlen(TRAILER));
    while (!want.empty() && (want.back() == '\n' || want.back() == '\r')) want.pop_back();
    if (sal_sha256_hex(body) != want) return fail("manifest checksum mismatch (the manifest is corrupt)");
    jparser p(body);
    jval root = p.val();
    p.ws();
    if (p.bad || root.kind != jval::OBJ || p.i != body.size()) return fail("not valid JSON");
    int64_t ver = 0, step = 0;
    if (!as_i64(root.get("version"), &ver) || ver != 1) return fail("unsupported manifest version");
    if (!as_i64(root.get("step"), &step) || step < 0) return fail("bad step");
    const jval * id = root.get("identity"), * meta = root.get("meta"), * files = root.get("files"), * cu = root.get("created_utc");
    if (!id || id->kind != jval::OBJ || !meta || meta->kind != jval::OBJ || !files || files->kind != jval::ARR || !cu || cu->kind != jval::STR) return fail("missing sections");
    sckp_manifest r;
    r.version = (int) ver; r.step = step; r.created_utc = cu->str;
    const jval * a = id->get("model_id"), * b = id->get("config_hash"), * c = id->get("layout");
    int64_t ws = 0;
    if (!a || !b || !c || a->kind != jval::STR || b->kind != jval::STR || c->kind != jval::STR || !as_i64(id->get("world_size"), &ws) || ws < 1) return fail("bad identity");
    r.id.model_id = a->str; r.id.config_hash = b->str; r.id.layout = c->str; r.id.world_size = (int) ws;
    for (auto & kv : meta->obj) { if (kv.second.kind != jval::STR) return fail("bad meta"); r.meta[kv.first] = kv.second.str; }
    for (auto & fv : files->arr) {
        sckp_file_info fi; int64_t rk = -1; uint64_t sz = 0;
        const jval * nm = fv.get("name"), * sh = fv.get("sha256");
        if (fv.kind != jval::OBJ || !nm || nm->kind != jval::STR || !sh || sh->kind != jval::STR || !as_u64(fv.get("size"), &sz) || !as_i64(fv.get("rank"), &rk)) return fail("bad file entry");
        if (!safe_name(nm->str)) return fail("unsafe file name '" + nm->str + "'");
        for (const auto & prev : r.files) if (prev.name == nm->str) return fail("file '" + nm->str + "' is listed twice");
        fi.name = nm->str; fi.sha256 = sh->str; fi.size = sz; fi.rank = (int) rk;
        r.files.push_back(std::move(fi));
    }
    if (r.files.empty()) return fail("no files listed");
    *m = std::move(r);
    return true;
}

bool sckp_verify(const std::string & dir, sckp_manifest * m_out, std::string * err) {
    sckp_manifest m;
    if (!sckp_manifest_read(dir, &m, err)) return false;
    for (const auto & f : m.files) {
        std::string hex, e2; uint64_t sz = 0;
        if (!sal_sha256_file(dir + "/" + f.name, &hex, &sz, &e2)) { if (err) *err = dir + ": listed file " + f.name + " is missing or unreadable"; return false; }
        if (sz != f.size) { if (err) *err = dir + "/" + f.name + ": size " + std::to_string(sz) + " but the manifest says " + std::to_string(f.size); return false; }
        if (hex != f.sha256) { if (err) *err = dir + "/" + f.name + ": sha256 mismatch (file is corrupt)"; return false; }
    }
    if (m_out) *m_out = std::move(m);
    return true;
}

std::vector<std::string> sckp_list(const std::string & root) {
    std::vector<std::string> v;
    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(root, ec)) {
        const std::string n = entry.path().filename().string();
        if (n.size() == 15 && n.compare(0, 5, "ckpt-") == 0 && n.find_first_not_of("0123456789", 5) == std::string::npos) v.push_back(n);
    }
    std::sort(v.begin(), v.end());
    return v;
}

bool sckp_find_latest(const std::string & root, std::string * dir, std::vector<std::string> * skipped, std::string * err) {
    const auto names = sckp_list(root);
    for (auto it = names.rbegin(); it != names.rend(); ++it) {
        std::string why;
        if (sckp_verify(root + "/" + *it, nullptr, &why)) { *dir = root + "/" + *it; return true; }
        if (skipped) skipped->push_back(why);
    }
    if (err) *err = "no valid checkpoint under " + root + (names.empty() ? " (none found)" : " (" + std::to_string(names.size()) + " found, none verifies)");
    return false;
}

bool sckp_resolve(const std::string & spec, const std::string & default_root, std::string * dir, std::string * err) {
    if (spec == "latest") {
        if (default_root.empty()) { if (err) *err = "--resume latest needs --ckpt-dir"; return false; }
        std::vector<std::string> skipped; std::string e2;
        const bool ok = sckp_find_latest(default_root, dir, &skipped, err);
        if (ok) for (auto & s : skipped) fprintf(stderr, "ckpt: skipping a newer checkpoint that does not verify: %s\n", s.c_str());
        else if (err) for (auto & s : skipped) *err += "\n  " + s;
        return ok;
    }
    struct stat st;
    if (stat(spec.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) { if (err) *err = spec + ": not a checkpoint directory"; return false; }
    if (stat((spec + "/manifest.json").c_str(), &st) == 0) { *dir = spec; return true; }
    return sckp_find_latest(spec, dir, nullptr, err);   // a root containing checkpoints
}

bool sckp_check_identity(const sckp_manifest & m, const sckp_identity & want, std::string * err) {
    auto bad = [&](const std::string & why) { if (err) *err = "refusing to resume: " + why; return false; };
    if (m.id.world_size != want.world_size)
        return bad("the checkpoint was written by a world of " + std::to_string(m.id.world_size) + " ranks, this run has " + std::to_string(want.world_size) + " (resharding is not supported)");
    if (m.id.layout != want.layout) return bad("the checkpoint layout is '" + m.id.layout + "', this run uses '" + want.layout + "'");
    if (m.id.model_id != want.model_id) return bad("the checkpoint is for a different model / trainable set (model id " + m.id.model_id.substr(0, 12) + " vs " + want.model_id.substr(0, 12) + ")");
    if (m.id.config_hash != want.config_hash) return bad("the training configuration differs from the one that wrote the checkpoint (config hash " + m.id.config_hash.substr(0, 12) + " vs " + want.config_hash.substr(0, 12) + "); change nothing that affects the numerics when resuming");
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// save
// ---------------------------------------------------------------------------------------------------------------------------------
bool sckp_saver::save(int64_t step, const sckp_identity & id, const std::map<std::string, std::string> & meta,
                      const std::vector<std::pair<int, std::function<bool(sckp_file_writer &, std::string *)>>> & ranks, std::string * out_dir, std::string * err) {
    auto fail = [&](const std::string & m) { if (err) *err = "checkpoint save at step " + std::to_string(step) + ": " + m; return false; };
    auto crash = [&](const char * ph) { return opt.crash_hook && !opt.crash_hook(ph); };
    if (opt.root.empty()) return fail("no checkpoint directory");
    sckp_mkdir(opt.root.c_str());
    // sweep the leftovers of crashed saves
    {
        std::vector<std::string> stale;
        std::error_code ec;
        for (const auto & entry : std::filesystem::directory_iterator(opt.root, ec)) {
            const std::string n = entry.path().filename().string();
            if (n.compare(0, 10, ".tmp-ckpt-") == 0) stale.push_back(n);
        }
        for (auto & s : stale) rm_rf(opt.root + "/" + s);
    }
    const std::string tmp_dir = opt.root + "/.tmp-ckpt-" + std::to_string(step) + "-" + std::to_string(sckp_getpid());
    if (sckp_mkdir(tmp_dir.c_str()) != 0) return fail("cannot create " + tmp_dir + ": " + errno_str());
    sckp_manifest m; m.step = step; m.id = id; m.meta = meta; m.created_utc = utc_now();
    for (const auto & rk : ranks) {
        char nm[48]; snprintf(nm, sizeof nm, "state-rank%04d.sckp", rk.first);
        sckp_file_writer w; std::string e2;
        if (!w.open(tmp_dir + "/" + nm, &e2) || !rk.second(w, &e2) || !w.close(&e2)) { rm_rf(tmp_dir); return fail(e2); }
        sckp_file_info fi; fi.name = nm; fi.rank = rk.first;
        if (!sal_sha256_file(tmp_dir + "/" + nm, &fi.sha256, &fi.size, &e2)) { rm_rf(tmp_dir); return fail(e2); }
        m.files.push_back(std::move(fi));
        if (crash("file_written")) return fail("simulated crash after a state file");
    }
    return sckp_commit_staged(opt, tmp_dir, step, m, out_dir, err);
}

// manifest last, then the rename: the commit point of every checkpoint, single process or distributed
bool sckp_commit_staged(const sckp_save_options & opt, const std::string & tmp_dir, int64_t step, sckp_manifest & m, std::string * out_dir, std::string * err) {
    auto fail = [&](const std::string & why) { if (err) *err = "checkpoint save at step " + std::to_string(step) + ": " + why; return false; };
    auto crash = [&](const char * ph) { return opt.crash_hook && !opt.crash_hook(ph); };
    const std::string final_dir = opt.root + "/" + sckp_dir_name(step);
    m.step = step;
    if (m.created_utc.empty()) m.created_utc = utc_now();
    const std::string body = manifest_body(m);
    std::string e2;
    if (!sckp_atomic_write_file(tmp_dir + "/manifest.json", body + TRAILER + sal_sha256_hex(body) + "\n", &e2)) { rm_rf(tmp_dir); return fail(e2); }
    if (crash("manifest_written")) return fail("simulated crash after the manifest");
    sckp_fsync_dir(tmp_dir);
    if (crash("before_rename")) return fail("simulated crash before the rename");
    {   // the same step saved twice: a valid checkpoint there is kept (same step = same state; replacing it would open a window with no checkpoint at all); a broken one is replaced
        struct stat st;
        if (stat(final_dir.c_str(), &st) == 0) {
            if (sckp_verify(final_dir, nullptr, nullptr)) { rm_rf(tmp_dir); if (out_dir) *out_dir = final_dir; return true; }
            rm_rf(final_dir);
        }
    }
    if (rename(tmp_dir.c_str(), final_dir.c_str()) != 0) { const std::string why = errno_str(); rm_rf(tmp_dir); return fail("rename: " + why); }
    sckp_fsync_dir(opt.root);
    if (crash("after_rename")) return fail("simulated crash after the rename");
    if (out_dir) *out_dir = final_dir;
    if (opt.keep_last > 0) {
        const auto names = sckp_list(opt.root);
        for (size_t i = 0; i + (size_t) opt.keep_last < names.size(); ++i) {
            if (opt.root + "/" + names[i] == final_dir) continue;
            if (opt.is_pinned && opt.is_pinned(names[i])) continue;   // still being uploaded: the next save's retention takes it
            rm_rf(opt.root + "/" + names[i]);
        }
    }
    return true;
}

bool sckp_remove_tree(const std::string & path) { return rm_rf(path); }

int sckp_sweep_staging(const std::string & root, const std::string & keep) {
    int n = 0;
    std::vector<std::string> stale;
    std::error_code ec;
    for (const auto & entry : std::filesystem::directory_iterator(root, ec)) {
        const std::string name = entry.path().filename().string();
        if (name.compare(0, 10, ".tmp-ckpt-") == 0 && keep != name) stale.push_back(name);
    }
    for (auto & s : stale) { rm_rf(root + "/" + s); ++n; }
    return n;
}
