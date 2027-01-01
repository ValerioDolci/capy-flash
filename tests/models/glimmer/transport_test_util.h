#pragma once

// The small process and file helpers shared by the Glimmer transport comparators: launch a
// driver executable in a fresh process, read its dump, and compare two dumps byte for byte.

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace ninfer::test::transport {

// `name` beside this test executable (or as given when it contains a path separator).
[[nodiscard]] inline std::filesystem::path sibling_executable(const char* argv0,
                                                              const std::string& name) {
    if (name.find('/') != std::string::npos) { return name; }
    const std::filesystem::path self = std::filesystem::absolute(argv0);
    return self.parent_path() / name;
}

// Runs `program` with `args` in a child process, inheriting stdout and stderr; returns its exit
// status (or 128 + signal).
inline int run_process(const std::filesystem::path& program, const std::vector<std::string>& args) {
    std::vector<std::string> words;
    words.reserve(args.size() + 1);
    words.push_back(program.string());
    words.insert(words.end(), args.begin(), args.end());
    std::vector<char*> argv;
    argv.reserve(words.size() + 1);
    for (std::string& word : words) { argv.push_back(word.data()); }
    argv.push_back(nullptr);
    const pid_t child = ::fork();
    if (child < 0) {
        std::cerr << "cannot fork for " << program << ": " << std::strerror(errno) << '\n';
        return 127;
    }
    if (child == 0) {
        ::execv(program.c_str(), argv.data());
        std::cerr << "cannot execute " << program << ": " << std::strerror(errno) << '\n';
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(child, &status, 0) < 0) {
        if (errno == EINTR) { continue; }
        std::cerr << "cannot wait for " << program << ": " << std::strerror(errno) << '\n';
        return 127;
    }
    if (WIFEXITED(status)) { return WEXITSTATUS(status); }
    if (WIFSIGNALED(status)) { return 128 + WTERMSIG(status); }
    return 127;
}

// Compares two dump files byte for byte in bounded blocks, failing on an empty dump or a short
// read and reporting the first differing offset.
inline int compare_dumps(const std::filesystem::path& baseline, const std::filesystem::path& other,
                         const std::string& label) {
    constexpr std::size_t kBlockBytes = std::size_t{1} << 20;
    std::error_code error;
    const std::uint64_t baseline_size = std::filesystem::file_size(baseline, error);
    if (error) {
        std::cerr << "FAIL " << label << ": cannot size " << baseline << ": " << error.message()
                  << '\n';
        return 1;
    }
    const std::uint64_t other_size = std::filesystem::file_size(other, error);
    if (error) {
        std::cerr << "FAIL " << label << ": cannot size " << other << ": " << error.message()
                  << '\n';
        return 1;
    }
    if (baseline_size == 0 || other_size == 0) {
        std::cerr << "FAIL " << label << ": empty dump (" << baseline_size << " vs " << other_size
                  << " bytes)\n";
        return 1;
    }
    std::ifstream baseline_stream(baseline, std::ios::binary);
    std::ifstream other_stream(other, std::ios::binary);
    if (!baseline_stream || !other_stream) {
        std::cerr << "FAIL " << label << ": cannot open dump files\n";
        return 1;
    }
    std::vector<std::uint8_t> a(kBlockBytes), b(kBlockBytes);
    const std::uint64_t common = std::min(baseline_size, other_size);
    std::uint64_t offset       = 0;
    while (offset < common) {
        const std::size_t wanted =
            static_cast<std::size_t>(std::min<std::uint64_t>(kBlockBytes, common - offset));
        baseline_stream.read(reinterpret_cast<char*>(a.data()),
                             static_cast<std::streamsize>(wanted));
        const std::size_t a_read = static_cast<std::size_t>(baseline_stream.gcount());
        other_stream.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(wanted));
        const std::size_t b_read = static_cast<std::size_t>(other_stream.gcount());
        if (!baseline_stream || !other_stream || a_read != wanted || b_read != wanted) {
            std::cerr << "FAIL " << label << ": short read at byte " << offset << " (wanted "
                      << wanted << ", read " << a_read << " vs " << b_read << ")\n";
            return 1;
        }
        for (std::size_t i = 0; i < wanted; ++i) {
            if (a[i] != b[i]) {
                std::cerr << "FAIL " << label << " differs at byte " << (offset + i) << " ("
                          << baseline_size << " vs " << other_size << " bytes)\n";
                return 1;
            }
        }
        offset += wanted;
    }
    if (baseline_size != other_size) {
        std::cerr << "FAIL " << label << " differs at byte " << common << " (" << baseline_size
                  << " vs " << other_size << " bytes)\n";
        return 1;
    }
    std::cout << "OK " << label << " (" << baseline_size << " bytes identical)\n";
    return 0;
}

// A temporary directory below NINFER_TEST_SCRATCH_DIR (or the system temporary directory).
class ScratchDirectory {
public:
    explicit ScratchDirectory(const char* name) {
        const char* configured = std::getenv("NINFER_TEST_SCRATCH_DIR");
        const auto root        = configured != nullptr && *configured != '\0'
                                     ? std::filesystem::path(configured)
                                     : std::filesystem::temp_directory_path();
        std::string pattern    = (root / name).string() + "-XXXXXX";
        if (::mkdtemp(pattern.data()) == nullptr) {
            throw std::runtime_error("cannot create test directory: " + pattern);
        }
        path = pattern;
    }

    ~ScratchDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

    ScratchDirectory(const ScratchDirectory&)            = delete;
    ScratchDirectory& operator=(const ScratchDirectory&) = delete;

    std::filesystem::path path;
};

} // namespace ninfer::test::transport
