// Platform abstraction (ADR-012): memory-mapping and console setup. Windows
// implementation in src/platform.cpp; kept behind this header so a future
// Linux/Mac port touches one file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "engine/result.h"

namespace engine {

// A read-only memory mapping of a file. RAII: unmaps and closes handles on
// destruction (Section 23, no leaks). Move-only.
class MappedFile {
public:
    static Result<MappedFile> open(const std::string& path);

    MappedFile() = default;
    ~MappedFile();
    MappedFile(MappedFile&& o) noexcept;
    MappedFile& operator=(MappedFile&& o) noexcept;
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }

private:
    void reset();
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    void* file_handle_ = nullptr;     // HANDLE
    void* mapping_handle_ = nullptr;  // HANDLE
    void* view_ = nullptr;            // base of MapViewOfFile
};

// Configure the console for UTF-8 output (ADR-025). No-op off Windows.
void enable_utf8_console();

// True if stdout is an interactive terminal (for color / progress decisions).
bool stdout_is_tty();

// Best-effort available physical memory in bytes (0 if unknown), for the
// memory preflight (ADR-023).
uint64_t available_memory_bytes();

// True if this process is the sole owner of its console -- i.e., Windows
// created the window just for us (double-click from Explorer), so it vanishes
// the instant we exit. False when launched from an existing terminal, and
// always false off Windows.
bool console_is_own_window();

}  // namespace engine
