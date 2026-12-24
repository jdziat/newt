#include "newt-runner.h"

#include "common.h"
#include "download.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libproc.h>
#include <mach-o/dyld.h>
#endif
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace newt {

namespace {

std::mutex g_capture_child_mu;
std::mutex g_state_file_mu;
std::atomic<uint64_t> g_tmp_file_seq{ 0 };
bool g_capture_in_flight = false;
bool g_capture_cancel_requested = false;

#if defined(_WIN32)
HANDLE g_capture_child_handle = nullptr;
#else
pid_t g_capture_child_pid = 0;
volatile sig_atomic_t g_active_child_pid = 0;
volatile sig_atomic_t g_child_term_signal = 0;

void handle_parent_child_signal(int sig) {
    g_child_term_signal = sig;
    const pid_t child = static_cast<pid_t>(g_active_child_pid);
    if (child > 0) {
        kill(child, SIGTERM);
    }
}

struct scoped_child_signals {
    struct sigaction prev_int{};
    struct sigaction prev_term{};
    struct sigaction prev_hup{};
    bool active = false;

    explicit scoped_child_signals(bool ignore_sigint) {
        g_child_term_signal = 0;
        struct sigaction sa_int{};
        sigemptyset(&sa_int.sa_mask);
        sa_int.sa_flags = 0;
        sa_int.sa_handler = ignore_sigint ? SIG_IGN : handle_parent_child_signal;

        struct sigaction sa_term{};
        sigemptyset(&sa_term.sa_mask);
        sa_term.sa_flags = 0;
        sa_term.sa_handler = handle_parent_child_signal;

        sigaction(SIGINT,  &sa_int,  &prev_int);
        sigaction(SIGTERM, &sa_term, &prev_term);
        sigaction(SIGHUP,  &sa_term, &prev_hup);
        active = true;
    }

    ~scoped_child_signals() {
        if (active) {
            g_active_child_pid = 0;
            sigaction(SIGINT,  &prev_int,  nullptr);
            sigaction(SIGTERM, &prev_term, nullptr);
            sigaction(SIGHUP,  &prev_hup,  nullptr);
        }
    }
};

void reset_child_signals_default() {
    struct sigaction sa{};
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sa.sa_handler = SIG_DFL;
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP,  &sa, nullptr);
}

bool wait_and_reap_child(pid_t pid, int & status_out) {
    status_out = 0;
    bool sent_term = false;
    auto term_deadline = std::chrono::steady_clock::time_point{};

    while (true) {
        if (g_child_term_signal != 0) {
            if (!sent_term) {
                kill(pid, SIGTERM);
                sent_term = true;
                term_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            }
            const pid_t r = waitpid(pid, &status_out, WNOHANG);
            if (r == pid) {
                return true;
            }
            if (r < 0 && errno != EINTR) {
                return false;
            }
            if (std::chrono::steady_clock::now() >= term_deadline) {
                kill(pid, SIGKILL);
                while (waitpid(pid, &status_out, 0) < 0 && errno == EINTR) {}
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        const pid_t r = waitpid(pid, &status_out, 0);
        if (r == pid) {
            return true;
        }
        if (r < 0 && errno != EINTR) {
            return false;
        }
    }
}
#endif

std::string state_file_path() {
    return (fs::path(get_newt_home_dir()) / "state.json").string();
}

std::string current_timestamp_iso() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%d %H:%M:%S");
    return oss.str();
}

bool is_process_alive(int64_t pid) {
    if (pid <= 0) {
        return false;
    }
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        return false;
    }
    DWORD code = 0;
    const bool alive = (GetExitCodeProcess(h, &code) != 0) && (code == STILL_ACTIVE);
    CloseHandle(h);
    return alive;
#else
    if (kill(static_cast<pid_t>(pid), 0) == 0) {
        return true;
    }
    return errno == EPERM;
#endif
}

uint64_t get_process_start_id(int64_t pid) {
    if (pid <= 0) {
        return 0;
    }
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        return 0;
    }
    FILETIME create_ft{}, exit_ft{}, kernel_ft{}, user_ft{};
    uint64_t id = 0;
    if (GetProcessTimes(h, &create_ft, &exit_ft, &kernel_ft, &user_ft)) {
        id = (static_cast<uint64_t>(create_ft.dwHighDateTime) << 32) | create_ft.dwLowDateTime;
    }
    CloseHandle(h);
    return id;
#elif defined(__linux__)
    std::ifstream ifs("/proc/" + std::to_string(pid) + "/stat");
    if (!ifs.is_open()) {
        return 0;
    }
    std::string line;
    std::getline(ifs, line);
    const size_t rparen = line.rfind(')');
    if (rparen == std::string::npos || rparen + 2 >= line.size()) {
        return 0;
    }
    std::istringstream iss(line.substr(rparen + 2));
    std::string tok;
    // Field 22 in /proc/<pid>/stat is starttime (index 19 after the closing ')' of comm).
    for (int i = 0; i < 20; ++i) {
        if (!(iss >> tok)) {
            return 0;
        }
    }
    try {
        return static_cast<uint64_t>(std::stoull(tok));
    } catch (...) {
        return 0;
    }
#elif defined(__APPLE__)
    struct proc_bsdinfo info{};
    if (proc_pidinfo(static_cast<int>(pid), PROC_PIDTBSDINFO, 0, &info, sizeof(info)) == static_cast<int>(sizeof(info))) {
        return static_cast<uint64_t>(info.pbi_start_tvsec) * 1000000ULL + static_cast<uint64_t>(info.pbi_start_tvusec);
    }
    return 0;
#else
    return 0;
#endif
}

bool is_llama_server_process(int64_t pid) {
    if (pid <= 0) {
        return false;
    }
    auto match_exe_basename = [](const std::string & path_str) -> bool {
        if (path_str.empty()) {
            return false;
        }
        size_t slash = path_str.find_last_of("/\\");
        std::string base = (slash == std::string::npos) ? path_str : path_str.substr(slash + 1);
        std::transform(base.begin(), base.end(), base.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        return base == "llama-server" || base == "llama-server.exe" || base.rfind("llama-server-", 0) == 0;
    };
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        return false;
    }
    char buf[MAX_PATH]{};
    DWORD sz = MAX_PATH;
    bool match = false;
    if (QueryFullProcessImageNameA(h, 0, buf, &sz)) {
        match = match_exe_basename(std::string(buf, sz));
    }
    CloseHandle(h);
    return match;
#elif defined(__linux__)
    std::ifstream ifs("/proc/" + std::to_string(pid) + "/cmdline", std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    std::string argv0;
    if (!std::getline(ifs, argv0, '\0')) {
        return false;
    }
    return match_exe_basename(argv0);
#elif defined(__APPLE__)
    char pathbuf[PROC_PIDPATHINFO_MAXSIZE]{};
    if (proc_pidpath(static_cast<int>(pid), pathbuf, sizeof(pathbuf)) > 0) {
        return match_exe_basename(std::string(pathbuf));
    }
    return false;
#else
    return true;
#endif
}

bool is_managed_server_alive(const server_record & r) {
    if (!is_process_alive(r.pid)) {
        return false;
    }
    if (!is_llama_server_process(r.pid)) {
        return false;
    }
    if (r.proc_start_id != 0) {
        const uint64_t cur_start = get_process_start_id(r.pid);
        if (cur_start != 0 && cur_start != r.proc_start_id) {
            return false;
        }
    }
    return true;
}

bool terminate_process(int64_t pid) {
    if (pid <= 0) {
        return false;
    }
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, static_cast<DWORD>(pid));
    if (!h) {
        return false;
    }
    const bool ok = TerminateProcess(h, 0) != 0;
    CloseHandle(h);
    return ok;
#else
    if (kill(static_cast<pid_t>(pid), SIGTERM) != 0) {
        return errno == ESRCH;
    }
    for (int i = 0; i < 30; ++i) {
        if (!is_process_alive(pid)) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    kill(static_cast<pid_t>(pid), SIGKILL);
    return true;
#endif
}

#if defined(_WIN32)
std::string quote_win_arg(const std::string & arg) {
    if (arg.empty()) {
        return "\"\"";
    }
    if (arg.find_first_of(" \t\n\v\"") == std::string::npos) {
        return arg;
    }
    std::string out = "\"";
    for (size_t i = 0; i < arg.size(); ++i) {
        size_t num_bs = 0;
        while (i < arg.size() && arg[i] == '\\') {
            ++i;
            ++num_bs;
        }
        if (i == arg.size()) {
            out.append(num_bs * 2, '\\');
            break;
        } else if (arg[i] == '"') {
            out.append(num_bs * 2 + 1, '\\');
            out.push_back('"');
        } else {
            out.append(num_bs, '\\');
            out.push_back(arg[i]);
        }
    }
    out.push_back('"');
    return out;
}

std::string build_win_cmdline(const std::string & exe, const std::vector<std::string> & args) {
    std::string cmd = quote_win_arg(exe);
    for (const auto & a : args) {
        cmd.push_back(' ');
        cmd += quote_win_arg(a);
    }
    return cmd;
}
#endif

bool spawn_detached(
    const std::string & exe,
    const std::vector<std::string> & args,
    const std::string & log_path,
    int64_t & pid_out,
    std::string & err_out) {

    pid_out = 0;
    const fs::path log_parent = fs::path(log_path).parent_path();
    if (!log_parent.empty()) {
        std::error_code ec;
        fs::create_directories(log_parent, ec);
    }

#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hlog = CreateFileA(
        log_path.c_str(),
        FILE_APPEND_DATA,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        &sa,
        OPEN_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (hlog == INVALID_HANDLE_VALUE) {
        err_out = "Failed to open log file: " + log_path;
        return false;
    }

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = hlog;
    si.hStdError = hlog;

    PROCESS_INFORMATION pi{};
    std::string cmd = build_win_cmdline(exe, args);
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');

    const BOOL ok = CreateProcessA(
        nullptr,
        cmd_buf.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
        nullptr,
        nullptr,
        &si,
        &pi);
    CloseHandle(hlog);
    if (!ok) {
        err_out = "CreateProcess failed for: " + exe;
        return false;
    }
    pid_out = static_cast<int64_t>(pi.dwProcessId);
    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, 150);
    if (wait_rc == WAIT_OBJECT_0) {
        DWORD exit_code = 0;
        GetExitCodeProcess(pi.hProcess, &exit_code);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        err_out = "Server exited immediately (code " + std::to_string(exit_code) + "). See log: " + log_path;
        return false;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return true;
#else
    // Double-fork so the daemonized server is adopted by init/PID 1 and never becomes a zombie
    // if it exits after the startup check window.
    int pid_pipe[2];
    int err_pipe[2];
    if (pipe(pid_pipe) != 0) {
        err_out = "pipe() failed.";
        return false;
    }
    if (pipe(err_pipe) != 0) {
        close(pid_pipe[0]);
        close(pid_pipe[1]);
        err_out = "pipe() failed.";
        return false;
    }
    fcntl(pid_pipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(pid_pipe[1], F_SETFD, FD_CLOEXEC);
    fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);

    const pid_t mid_pid = fork();
    if (mid_pid < 0) {
        close(pid_pipe[0]); close(pid_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        err_out = "fork() failed.";
        return false;
    }
    if (mid_pid == 0) {
        close(pid_pipe[0]);
        close(err_pipe[0]);
        setsid();
        const pid_t grand_pid = fork();
        if (grand_pid < 0) {
            const pid_t fail_pid = -1;
            const int err_no = errno;
            (void) write(pid_pipe[1], &fail_pid, sizeof(fail_pid));
            (void) write(err_pipe[1], &err_no, sizeof(err_no));
            close(pid_pipe[1]);
            close(err_pipe[1]);
            _exit(1);
        }
        if (grand_pid > 0) {
            (void) write(pid_pipe[1], &grand_pid, sizeof(grand_pid));
            close(pid_pipe[1]);
            close(err_pipe[1]);
            _exit(0);
        }

        // Grandchild (daemon process)
        close(pid_pipe[1]);
        const int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        const int logfd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (logfd >= 0) {
            dup2(logfd, STDOUT_FILENO);
            dup2(logfd, STDERR_FILENO);
            close(logfd);
        }

        std::vector<char *> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char *>(exe.c_str()));
        for (const auto & a : args) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        execvp(exe.c_str(), argv.data());
        const int err_no = errno;
        (void) write(err_pipe[1], &err_no, sizeof(err_no));
        close(err_pipe[1]);
        _exit(127);
    }

    close(pid_pipe[1]);
    close(err_pipe[1]);

    // Reap intermediate child immediately.
    int mid_status = 0;
    while (waitpid(mid_pid, &mid_status, 0) < 0 && errno == EINTR) {}

    pid_t daemon_pid = -1;
    {
        char * p = reinterpret_cast<char *>(&daemon_pid);
        size_t got = 0;
        while (got < sizeof(daemon_pid)) {
            const ssize_t n = read(pid_pipe[0], p + got, sizeof(daemon_pid) - got);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += static_cast<size_t>(n);
        }
    }
    close(pid_pipe[0]);

    int exec_errno = 0;
    bool exec_failed = false;
    {
        char * p = reinterpret_cast<char *>(&exec_errno);
        size_t got = 0;
        while (got < sizeof(exec_errno)) {
            const ssize_t n = read(err_pipe[0], p + got, sizeof(exec_errno) - got);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            got += static_cast<size_t>(n);
        }
        exec_failed = (got == sizeof(exec_errno));
    }
    close(err_pipe[0]);

    if (daemon_pid <= 0 || exec_failed) {
        err_out = "Failed to execute '" + exe + "'" +
                  (exec_failed ? (" (errno " + std::to_string(exec_errno) + ").") : ".");
        return false;
    }

    // Brief startup check so immediate crashes (e.g. bad flag or busy port) are reported right away.
    for (int attempt = 0; attempt < 6; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        if (!is_process_alive(static_cast<int64_t>(daemon_pid))) {
            err_out = "Server exited immediately. See log: " + log_path;
            return false;
        }
    }

    pid_out = static_cast<int64_t>(daemon_pid);
    return true;
#endif
}

std::vector<server_record> load_state_records() {
    std::vector<server_record> recs;
    std::ifstream ifs(state_file_path());
    if (!ifs.is_open()) {
        return recs;
    }
    try {
        json j = json::parse(ifs);
        if (j.contains("servers") && j["servers"].is_array()) {
            for (const auto & item : j["servers"]) {
                server_record r;
                r.pid = item.value("pid", static_cast<int64_t>(0));
                r.model_name = item.value("model_name", "");
                r.model_path = item.value("model_path", "");
                r.host = item.value("host", "127.0.0.1");
                r.port = item.value("port", 8080);
                r.url = item.value("url", "http://" + r.host + ":" + std::to_string(r.port));
                r.log_path = item.value("log_path", "");
                r.started_at = item.value("started_at", "");
                r.proc_start_id = item.value("proc_start_id", static_cast<uint64_t>(0));
                recs.push_back(std::move(r));
            }
        }
    } catch (...) {
        // Ignore corrupted state file; will be overwritten cleanly.
    }
    return recs;
}

bool save_state_records(const std::vector<server_record> & recs) {
    {
        std::error_code ec;
        fs::create_directories(get_newt_home_dir(), ec);
    }
    json j;
    j["servers"] = json::array();
    for (const auto & r : recs) {
        j["servers"].push_back({
            { "pid", r.pid },
            { "model_name", r.model_name },
            { "model_path", r.model_path },
            { "host", r.host },
            { "port", r.port },
            { "url", r.url },
            { "log_path", r.log_path },
            { "started_at", r.started_at },
            { "proc_start_id", r.proc_start_id },
        });
    }
    const std::string payload = j.dump(2) + "\n";
    const std::string dst = state_file_path();
    const uint64_t seq = g_tmp_file_seq.fetch_add(1, std::memory_order_relaxed);
#if defined(_WIN32)
    const std::string tmp = dst + "." + std::to_string(GetCurrentProcessId()) + "." + std::to_string(seq) + ".tmp";
#else
    const std::string tmp = dst + "." + std::to_string(static_cast<long long>(getpid())) + "." + std::to_string(seq) + ".tmp";
#endif
#if defined(_WIN32)
    const std::wstring w_tmp = fs::path(tmp).wstring();
    const std::wstring w_dst = fs::path(dst).wstring();
    if (w_tmp.empty() || w_dst.empty()) {
        return false;
    }
    HANDLE h = CreateFileW(w_tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    size_t written_total = 0;
    bool write_ok = true;
    while (written_total < payload.size()) {
        DWORD chunk = static_cast<DWORD>(std::min<size_t>(payload.size() - written_total, 1u << 20));
        DWORD nwritten = 0;
        if (!WriteFile(h, payload.data() + written_total, chunk, &nwritten, nullptr) || nwritten == 0) {
            write_ok = false;
            break;
        }
        written_total += nwritten;
    }
    const bool flush_ok = write_ok && (FlushFileBuffers(h) != 0);
    CloseHandle(h);
    if (!flush_ok) {
        DeleteFileW(w_tmp.c_str());
        return false;
    }
    if (!MoveFileExW(w_tmp.c_str(), w_dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        DeleteFileW(w_tmp.c_str());
        return false;
    }
    return true;
#else
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) {
        return false;
    }
    size_t written_total = 0;
    bool write_ok = true;
    while (written_total < payload.size()) {
        const ssize_t n = write(fd, payload.data() + written_total, payload.size() - written_total);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            write_ok = false;
            break;
        }
        written_total += static_cast<size_t>(n);
    }
    const bool sync_ok = write_ok && (fsync(fd) == 0);
    const bool close_ok = (close(fd) == 0);
    if (!sync_ok || !close_ok) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        return false;
    }
    return true;
#endif
}

bool probe_server_health(const std::string & host, int port) {
    try {
        const std::string probe_host = (host == "0.0.0.0" || host == "::") ? "127.0.0.1" : host;
        common_remote_params params;
        params.timeout = 1;
        params.max_size = 64 * 1024;
        auto [code, body] = common_remote_get_content("http://" + probe_host + ":" + std::to_string(port) + "/health", params);
        (void) body;
        return code == 200;
    } catch (...) {
        return false;
    }
}

} // namespace

void cancel_active_child() {
    std::lock_guard<std::mutex> lk(g_capture_child_mu);
    if (g_capture_in_flight) {
        g_capture_cancel_requested = true;
    }
#if defined(_WIN32)
    if (g_capture_child_handle != nullptr) {
        TerminateProcess(g_capture_child_handle, 1);
    }
#else
    if (g_capture_child_pid > 0) {
        g_child_term_signal = SIGTERM;
        kill(g_capture_child_pid, SIGTERM);
    }
#endif
}

std::string find_sibling_binary(const std::string & argv0, const std::string & base_name) {
#if defined(_WIN32)
    const std::string filename = base_name + ".exe";
#else
    const std::string filename = base_name;
#endif

    std::error_code ec;
    if (!argv0.empty()) {
        fs::path p(argv0);
        if (p.has_parent_path()) {
            const fs::path sibling = p.parent_path() / filename;
            if (fs::is_regular_file(sibling, ec)) {
                return sibling.string();
            }
        }
    }

    // Check executable directory on Linux / macOS / Windows
#if defined(__linux__)
    {
        fs::path self = fs::read_symlink("/proc/self/exe", ec);
        if (!ec && self.has_parent_path()) {
            const fs::path sibling = self.parent_path() / filename;
            if (fs::is_regular_file(sibling, ec)) {
                return sibling.string();
            }
        }
    }
#elif defined(__APPLE__)
    {
        uint32_t sz = 0;
        _NSGetExecutablePath(nullptr, &sz);
        if (sz > 0) {
            std::vector<char> buf(sz, '\0');
            if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
                fs::path self = fs::weakly_canonical(fs::path(buf.data()), ec);
                if (!ec && self.has_parent_path()) {
                    const fs::path sibling = self.parent_path() / filename;
                    if (fs::is_regular_file(sibling, ec)) {
                        return sibling.string();
                    }
                }
            }
        }
    }
#elif defined(_WIN32)
    {
        char buf[MAX_PATH]{};
        DWORD len = GetModuleFileNameA(nullptr, buf, MAX_PATH);
        if (len > 0) {
            const fs::path sibling = fs::path(buf).parent_path() / filename;
            if (fs::is_regular_file(sibling, ec)) {
                return sibling.string();
            }
        }
    }
#endif

    // Check PATH
    const char * path_env = std::getenv("PATH");
    if (path_env) {
#if defined(_WIN32)
        const char sep = ';';
#else
        const char sep = ':';
#endif
        std::stringstream ss(path_env);
        std::string dir;
        while (std::getline(ss, dir, sep)) {
            if (dir.empty()) {
                continue;
            }
            const fs::path cand = fs::path(dir) / filename;
            if (fs::is_regular_file(cand, ec)) {
                return cand.string();
            }
        }
    }

    return "";
}

int run_process_interactive(const std::string & exe, const std::vector<std::string> & args, std::string & err_out) {
    err_out.clear();
#if defined(_WIN32)
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::string cmd = build_win_cmdline(exe, args);
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');
    // Ignore Ctrl+C in parent while foreground child owns the console so the child exits gracefully.
    SetConsoleCtrlHandler(nullptr, TRUE);
    if (!CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        SetConsoleCtrlHandler(nullptr, FALSE);
        err_out = "Failed to launch " + exe;
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 0;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    SetConsoleCtrlHandler(nullptr, FALSE);
    return static_cast<int>(exit_code);
#else
    scoped_child_signals sig_guard(/* ignore_sigint = */ true);
    const pid_t pid = fork();
    if (pid < 0) {
        err_out = "fork() failed.";
        return -1;
    }
    if (pid == 0) {
        reset_child_signals_default();
        std::vector<char *> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char *>(exe.c_str()));
        for (const auto & a : args) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        execvp(exe.c_str(), argv.data());
        _exit(127);
    }

    g_active_child_pid = static_cast<sig_atomic_t>(pid);
    int status = 0;
    if (!wait_and_reap_child(pid, status)) {
        err_out = "waitpid() failed.";
        return -1;
    }
    if (WIFEXITED(status)) {
        return WEXITSTATUS(status);
    }
    if (WIFSIGNALED(status)) {
        return 128 + WTERMSIG(status);
    }
    return 0;
#endif
}

int run_process_capture(const std::string & exe, const std::vector<std::string> & args, std::string & output_out, std::string & err_out) {
    output_out.clear();
    err_out.clear();

    struct capture_scope_guard {
        capture_scope_guard() {
            std::lock_guard<std::mutex> lk(g_capture_child_mu);
            g_capture_in_flight = true;
            g_capture_cancel_requested = false;
        }
        ~capture_scope_guard() {
            std::lock_guard<std::mutex> lk(g_capture_child_mu);
#if defined(_WIN32)
            g_capture_child_handle = nullptr;
#else
            g_capture_child_pid = 0;
#endif
            g_capture_in_flight = false;
            g_capture_cancel_requested = false;
        }
    } capture_guard;

#if defined(_WIN32)
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_read = nullptr;
    HANDLE h_write = nullptr;
    if (!CreatePipe(&h_read, &h_write, &sa, 0)) {
        err_out = "CreatePipe failed.";
        return -1;
    }
    SetHandleInformation(h_read, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = h_write;
    si.hStdError = h_write;

    PROCESS_INFORMATION pi{};
    std::string cmd = build_win_cmdline(exe, args);
    std::vector<char> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back('\0');

    const BOOL ok = CreateProcessA(nullptr, cmd_buf.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi);
    CloseHandle(h_write);
    if (!ok) {
        CloseHandle(h_read);
        err_out = "Failed to launch " + exe;
        return -1;
    }

    {
        std::lock_guard<std::mutex> lk(g_capture_child_mu);
        g_capture_child_handle = pi.hProcess;
        if (g_capture_cancel_requested) {
            TerminateProcess(pi.hProcess, 1);
        }
    }
    char buf[4096];
    DWORD nread = 0;
    while (ReadFile(h_read, buf, sizeof(buf), &nread, nullptr) && nread > 0) {
        output_out.append(buf, nread);
    }
    CloseHandle(h_read);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 0;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    {
        // Clear handle under mutex before CloseHandle so cancel_active_child cannot race on a recycled handle.
        std::lock_guard<std::mutex> lk(g_capture_child_mu);
        g_capture_child_handle = nullptr;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
#else
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        err_out = "pipe() failed.";
        return -1;
    }
    scoped_child_signals sig_guard(/* ignore_sigint = */ false);
    const pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        err_out = "fork() failed.";
        return -1;
    }
    if (pid == 0) {
        reset_child_signals_default();
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);

        std::vector<char *> argv;
        argv.reserve(args.size() + 2);
        argv.push_back(const_cast<char *>(exe.c_str()));
        for (const auto & a : args) {
            argv.push_back(const_cast<char *>(a.c_str()));
        }
        argv.push_back(nullptr);
        execvp(exe.c_str(), argv.data());
        _exit(127);
    }

    {
        std::lock_guard<std::mutex> lk(g_capture_child_mu);
        g_capture_child_pid = pid;
        g_active_child_pid = static_cast<sig_atomic_t>(pid);
        if (g_capture_cancel_requested) {
            g_child_term_signal = SIGTERM;
            kill(pid, SIGTERM);
        }
    }
    close(pipefd[1]);
    char buf[4096];
    while (true) {
        const ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            output_out.append(buf, static_cast<size_t>(n));
            continue;
        }
        if (n < 0 && errno == EINTR) {
            if (g_child_term_signal != 0) {
                break;
            }
            continue;
        }
        break;
    }
    close(pipefd[0]);

    int status = 0;
    const bool reaped = wait_and_reap_child(pid, status);
    {
        std::lock_guard<std::mutex> lk(g_capture_child_mu);
        g_capture_child_pid = 0;
        g_active_child_pid = 0;
    }
    if (!reaped) {
        err_out = "waitpid() failed.";
        return -1;
    }
    if (g_child_term_signal != 0) {
        err_out = "Interrupted.";
        return 128 + static_cast<int>(g_child_term_signal);
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
#endif
}

namespace {

void append_recommended_args_respecting_overrides(
    std::vector<std::string> & dst,
    const std::vector<std::string> & rec,
    const std::vector<std::string> & extra) {

    auto has_flag = [&](const std::string & f) {
        return std::find(extra.begin(), extra.end(), f) != extra.end();
    };
    auto flag_val = [&](const std::string & f) -> std::string {
        auto it = std::find(extra.begin(), extra.end(), f);
        if (it != extra.end() && std::next(it) != extra.end()) {
            return *std::next(it);
        }
        return "";
    };
    const bool user_draft_model = has_flag("--spec-draft-model") || has_flag("--model-draft") || has_flag("-md");
    const bool user_spec_type   = has_flag("--spec-type");
    const std::string user_spec_val = flag_val("--spec-type");
    const bool user_spec_uses_draft = user_spec_type &&
        (user_spec_val == "mtp" || user_spec_val == "draft-mtp" ||
         user_spec_val == "draft-dflash" || user_spec_val == "draft-dflash2" ||
         user_spec_val == "draft-dspark" || user_spec_val == "draft-eagle3" ||
         user_spec_val == "draft-simple");
    const bool user_spec  = user_draft_model || user_spec_type;
    const bool drop_rec_draft = user_draft_model || (user_spec_type && !user_spec_uses_draft);
    const bool user_jinja = has_flag("--jinja") || has_flag("--no-jinja");
    const bool user_ngld  = has_flag("-ngld") || has_flag("--spec-draft-ngl") || has_flag("--gpu-layers-draft");
    const bool user_ctx   = has_flag("-c") || has_flag("--ctx-size");
    const bool user_ngl   = has_flag("-ngl") || has_flag("--gpu-layers") || has_flag("--n-gpu-layers");
    const bool user_ot    = has_flag("-ot") || has_flag("--override-tensor");
    const bool user_fa    = has_flag("-fa") || has_flag("--flash-attn");
    const bool user_dmax  = has_flag("--spec-draft-n-max") || has_flag("--draft-max") || has_flag("--draft");
    const bool user_dmin  = has_flag("--spec-draft-n-min") || has_flag("--draft-min");
    const bool user_dpmin = has_flag("--spec-draft-p-min") || has_flag("--draft-p-min");
    const bool user_ngm   = has_flag("--spec-ngram-simple-size-m");

    for (size_t i = 0; i < rec.size(); ++i) {
        const std::string & k = rec[i];
        const bool has_val = (i + 1 < rec.size() && !rec[i + 1].empty() && rec[i + 1][0] != '-');
        bool skip = false;
        if (k == "-c" && user_ctx) skip = true;
        else if (k == "-ngl" && user_ngl) skip = true;
        else if (k == "-ot" && user_ot) skip = true;
        else if (k == "-fa" && user_fa) skip = true;
        else if (k == "--jinja" && user_jinja) skip = true;
        else if ((k == "--model-draft" || k == "--spec-draft-model") && drop_rec_draft) skip = true;
        else if ((k == "-ngld" || k == "--spec-draft-ngl") && (user_ngld || drop_rec_draft)) skip = true;
        else if (k == "--spec-type" && user_spec) skip = true;
        else if ((k == "--spec-draft-n-max" || k == "--draft-max") && (user_dmax || drop_rec_draft)) skip = true;
        else if ((k == "--spec-draft-n-min" || k == "--draft-min") && (user_dmin || drop_rec_draft)) skip = true;
        else if ((k == "--spec-draft-p-min" || k == "--draft-p-min") && (user_dpmin || drop_rec_draft)) skip = true;
        else if (k == "--spec-ngram-simple-size-m" && (user_ngm || user_spec)) skip = true;

        if (skip) {
            if (has_val) ++i;
            continue;
        }
        dst.push_back(k);
        if (has_val) {
            dst.push_back(rec[++i]);
        }
    }
}

} // namespace

std::vector<std::string> build_chat_args(
    const local_model & model,
    const model_fit_report & fit,
    const std::vector<std::string> & extra_args) {

    // llama-cli runs in conversation mode by default; -cnv is only registered on llama-completion.
    std::vector<std::string> args = { "-m", model.path };
    if (!model.mmproj_path.empty()) {
        args.push_back("-mm");
        args.push_back(model.mmproj_path);
    }
    append_recommended_args_respecting_overrides(args, fit.recommended_args, extra_args);
    args.insert(args.end(), extra_args.begin(), extra_args.end());
    return args;
}

int run_chat(
    const std::string & argv0,
    const local_model & model,
    const model_fit_report & fit,
    const std::vector<std::string> & extra_args,
    std::string & err_out) {

    const std::string exe = find_sibling_binary(argv0, "llama-cli");
    if (exe.empty()) {
        err_out = "Could not find 'llama-cli' next to newt or in PATH.";
        return -1;
    }

    const std::vector<std::string> args = build_chat_args(model, fit, extra_args);

    // Ensure Ctrl+C inside `newt run` exits llama-cli cleanly (freeing VRAM) instead of only interrupting a turn.
    const char * prev_env = std::getenv("LLAMA_CLI_SIGINT_EXITS");
    const std::string saved_env = prev_env ? std::string(prev_env) : std::string();
    const bool had_env = (prev_env != nullptr);
#if defined(_WIN32)
    _putenv_s("LLAMA_CLI_SIGINT_EXITS", "1");
#else
    setenv("LLAMA_CLI_SIGINT_EXITS", "1", 0);
#endif
    const int rc = run_process_interactive(exe, args, err_out);
#if defined(_WIN32)
    _putenv_s("LLAMA_CLI_SIGINT_EXITS", had_env ? saved_env.c_str() : "");
#else
    if (had_env) {
        setenv("LLAMA_CLI_SIGINT_EXITS", saved_env.c_str(), 1);
    } else {
        unsetenv("LLAMA_CLI_SIGINT_EXITS");
    }
#endif
    return rc;
}

bool start_server(
    const std::string & argv0,
    const local_model & model,
    const model_fit_report & fit,
    const std::string & host,
    int port,
    const std::vector<std::string> & extra_args,
    bool foreground,
    server_record & out_rec,
    std::string & err_out) {

    const std::string exe = find_sibling_binary(argv0, "llama-server");
    if (exe.empty()) {
        err_out = "Could not find 'llama-server' next to newt or in PATH.";
        return false;
    }

    const std::string use_host = host.empty() ? "127.0.0.1" : host;
    const int use_port = port > 0 ? port : 8080;

    std::vector<std::string> args = {
        "-m", model.path,
        "--host", use_host,
        "--port", std::to_string(use_port),
    };
    if (!model.mmproj_path.empty()) {
        args.push_back("--mmproj");
        args.push_back(model.mmproj_path);
    }
    append_recommended_args_respecting_overrides(args, fit.recommended_args, extra_args);
    args.insert(args.end(), extra_args.begin(), extra_args.end());

    if (foreground) {
        const int rc = run_process_interactive(exe, args, err_out);
        return rc == 0 || rc == 130 || rc == 143;
    }

    const std::string log_path = (fs::path(get_newt_logs_dir()) / ("server-" + std::to_string(use_port) + ".log")).string();
    int64_t pid = 0;
    if (!spawn_detached(exe, args, log_path, pid, err_out)) {
        return false;
    }

    out_rec.pid = pid;
    out_rec.model_name = model.name;
    out_rec.model_path = model.path;
    out_rec.host = use_host;
    out_rec.port = use_port;
    out_rec.url = "http://" + (use_host == "0.0.0.0" ? std::string("127.0.0.1") : use_host) + ":" + std::to_string(use_port);
    out_rec.log_path = log_path;
    out_rec.started_at = current_timestamp_iso();
    out_rec.proc_start_id = get_process_start_id(pid);
    out_rec.alive = true;
    out_rec.healthy = false;

    {
        std::lock_guard<std::mutex> lk(g_state_file_mu);
        auto recs = load_state_records();
        std::vector<server_record> live;
        for (auto & r : recs) {
            r.alive = is_managed_server_alive(r);
            if (r.alive) {
                live.push_back(std::move(r));
            }
        }
        live.push_back(out_rec);
        if (!save_state_records(live)) {
            terminate_process(pid);
            err_out = "Failed to write server state file '" + state_file_path() + "'; terminated started server.";
            return false;
        }
    }
    return true;
}

std::vector<server_record> list_servers(bool probe_health) {
    std::vector<server_record> live;
    {
        std::lock_guard<std::mutex> lk(g_state_file_mu);
        auto recs = load_state_records();
        for (auto & r : recs) {
            r.alive = is_managed_server_alive(r);
            if (r.alive) {
                live.push_back(std::move(r));
            }
        }
        if (live.size() != recs.size()) {
            save_state_records(live);
        }
    }
    if (probe_health) {
        for (auto & r : live) {
            r.healthy = probe_server_health(r.host, r.port);
        }
    }
    return live;
}

bool stop_server(int64_t pid, std::string & err_out) {
    err_out.clear();
    std::vector<server_record> targets;
    {
        std::lock_guard<std::mutex> lk(g_state_file_mu);
        auto all_recs = load_state_records();
        std::vector<server_record> live;
        for (auto & r : all_recs) {
            r.alive = is_managed_server_alive(r);
            if (r.alive) {
                live.push_back(std::move(r));
            }
        }
        if (live.size() != all_recs.size()) {
            save_state_records(live);
        }
        if (live.empty()) {
            err_out = "No managed Newt servers are currently running.";
            return false;
        }
        for (const auto & r : live) {
            if (pid <= 0 || r.pid == pid) {
                targets.push_back(r);
            }
        }
    }

    if (targets.empty()) {
        err_out = "No running server found with PID " + std::to_string(pid) + ".";
        return false;
    }

    // Terminate outside g_state_file_mu so slow SIGTERM waits do not block concurrent list_servers / start_server.
    std::vector<int64_t> stopped_pids;
    for (const auto & r : targets) {
        if (!is_managed_server_alive(r) || terminate_process(r.pid)) {
            stopped_pids.push_back(r.pid);
        }
    }

    if (stopped_pids.empty()) {
        err_out = "No running server found with PID " + std::to_string(pid) + ".";
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_state_file_mu);
        auto cur_recs = load_state_records();
        std::vector<server_record> remaining;
        for (auto & r : cur_recs) {
            const bool was_stopped = std::find(stopped_pids.begin(), stopped_pids.end(), r.pid) != stopped_pids.end();
            if (!was_stopped && is_managed_server_alive(r)) {
                remaining.push_back(std::move(r));
            }
        }
        if (!save_state_records(remaining)) {
            err_out = "Stopped server, but failed to update '" + state_file_path() + "'.";
            return false;
        }
    }
    return true;
}

bench_result run_benchmark(
    const std::string & argv0,
    const local_model & model,
    const model_fit_report & fit) {

    bench_result br;
    const std::string exe = find_sibling_binary(argv0, "llama-bench");
    if (exe.empty()) {
        br.error = "Could not find 'llama-bench' next to newt or in PATH.";
        return br;
    }

    std::vector<std::string> args = {
        "-m", model.path,
        "-ngl", std::to_string(fit.n_gpu_layers < 0 ? 999 : fit.n_gpu_layers),
        "-p", "128",
        "-n", "64",
        "-r", "1",
        "-o", "json",
    };
    if (fit.use_flash_attn) {
        args.push_back("-fa");
        args.push_back("1");
    }
    if (fit.offload_ple_to_cpu) {
        args.push_back("-ot");
        args.push_back("per_layer_token_embd.weight=CPU");
    }
    if ((fit.verdict == fit_verdict::CPU_ONLY || fit.verdict == fit_verdict::PARTIAL_OFFLOAD) &&
        fit.recommended_threads > 0) {
        args.push_back("-t");
        args.push_back(std::to_string(fit.recommended_threads));
    }

    std::string err;
    const int rc = run_process_capture(exe, args, br.raw_output, err);
    if (rc != 0) {
        if (!err.empty()) {
            br.error = err;
        } else {
            std::string detail;
            std::istringstream iss(br.raw_output);
            std::string line;
            while (std::getline(iss, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
                    line.pop_back();
                }
                if (!line.empty()) {
                    detail = line;
                }
            }
            if (!detail.empty()) {
                if (detail.size() > 160) {
                    detail = detail.substr(0, 157) + "...";
                }
                br.error = "llama-bench exited with code " + std::to_string(rc) + ": " + detail;
            } else {
                br.error = "llama-bench exited with code " + std::to_string(rc);
            }
        }
        return br;
    }

    // Parse JSON array emitted by llama-bench (skip backend log lines that may contain '[').
    size_t pos = std::string::npos;
    for (size_t i = 0; i < br.raw_output.size(); ++i) {
        if (br.raw_output[i] == '[' && (i == 0 || br.raw_output[i - 1] == '\n')) {
            size_t j = i + 1;
            while (j < br.raw_output.size() && (br.raw_output[j] == ' ' || br.raw_output[j] == '\t' ||
                                                br.raw_output[j] == '\r' || br.raw_output[j] == '\n')) {
                ++j;
            }
            if (j < br.raw_output.size() && (br.raw_output[j] == '{' || br.raw_output[j] == ']')) {
                pos = i;
                break;
            }
        }
    }
    if (pos == std::string::npos) {
        pos = br.raw_output.find('[');
    }
    if (pos != std::string::npos) {
        try {
            json arr = json::parse(br.raw_output.substr(pos));
            if (arr.is_array()) {
                for (const auto & row : arr) {
                    const int np = row.value("n_prompt", 0);
                    const int ng = row.value("n_gen", 0);
                    const double tps = row.value("avg_ts", 0.0);
                    if (np > 0 && ng == 0) {
                        br.pp_tps = tps;
                    } else if (ng > 0 && np == 0) {
                        br.tg_tps = tps;
                    }
                }
                br.ok = (br.pp_tps > 0.0 || br.tg_tps > 0.0);
            }
        } catch (const std::exception & e) {
            br.error = std::string("Failed to parse llama-bench JSON: ") + e.what();
        }
    } else {
        br.error = "llama-bench did not emit JSON output.";
    }

    return br;
}

bool merge_gguf_shards(
    const std::string & argv0,
    const std::string & first_shard_path,
    const std::string & output_path,
    std::string & err_out) {

    const std::string exe = find_sibling_binary(argv0, "llama-gguf-split");
    if (exe.empty()) {
        err_out = "Could not find 'llama-gguf-split' next to newt or in PATH.";
        return false;
    }

    std::string out;
    const int rc = run_process_capture(exe, { "--merge", first_shard_path, output_path }, out, err_out);
    if (rc != 0) {
        if (err_out.empty()) {
            err_out = out.empty() ? ("llama-gguf-split failed with exit code " + std::to_string(rc)) : out;
        }
        return false;
    }
    return true;
}

std::vector<std::string> tail_log_file(const std::string & path, size_t max_lines) {
    std::vector<std::string> lines;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return lines;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(std::move(line));
        if (lines.size() > max_lines) {
            lines.erase(lines.begin());
        }
    }
    return lines;
}

} // namespace newt
