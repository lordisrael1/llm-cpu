#include "engine/platform.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include <utility>

namespace engine {

MappedFile::~MappedFile() { reset(); }

void MappedFile::reset() {
#if defined(_WIN32)
    if (view_) UnmapViewOfFile(view_);
    if (mapping_handle_) CloseHandle(static_cast<HANDLE>(mapping_handle_));
    if (file_handle_ && file_handle_ != INVALID_HANDLE_VALUE)
        CloseHandle(static_cast<HANDLE>(file_handle_));
#endif
    view_ = nullptr;
    mapping_handle_ = nullptr;
    file_handle_ = nullptr;
    data_ = nullptr;
    size_ = 0;
}

MappedFile::MappedFile(MappedFile&& o) noexcept {
    data_ = o.data_;
    size_ = o.size_;
    file_handle_ = o.file_handle_;
    mapping_handle_ = o.mapping_handle_;
    view_ = o.view_;
    o.data_ = nullptr;
    o.size_ = 0;
    o.file_handle_ = nullptr;
    o.mapping_handle_ = nullptr;
    o.view_ = nullptr;
}

MappedFile& MappedFile::operator=(MappedFile&& o) noexcept {
    if (this != &o) {
        reset();
        data_ = o.data_;
        size_ = o.size_;
        file_handle_ = o.file_handle_;
        mapping_handle_ = o.mapping_handle_;
        view_ = o.view_;
        o.data_ = nullptr;
        o.size_ = 0;
        o.file_handle_ = nullptr;
        o.mapping_handle_ = nullptr;
        o.view_ = nullptr;
    }
    return *this;
}

Result<MappedFile> MappedFile::open(const std::string& path) {
#if defined(_WIN32)
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE)
        return file_error("cannot open file: " + path);

    LARGE_INTEGER li;
    if (!GetFileSizeEx(fh, &li)) {
        CloseHandle(fh);
        return file_error("cannot size file: " + path);
    }
    const uint64_t sz = static_cast<uint64_t>(li.QuadPart);

    MappedFile mf;
    mf.file_handle_ = fh;
    if (sz == 0) {
        // A zero-length mapping is not creatable; represent as empty.
        mf.size_ = 0;
        mf.data_ = nullptr;
        return Result<MappedFile>(std::move(mf));
    }

    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        mf.file_handle_ = nullptr;
        return file_error("cannot create mapping: " + path);
    }
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        mf.file_handle_ = nullptr;
        return file_error("cannot map view: " + path);
    }
    mf.mapping_handle_ = mh;
    mf.view_ = view;
    mf.data_ = static_cast<const uint8_t*>(view);
    mf.size_ = static_cast<size_t>(sz);
    return Result<MappedFile>(std::move(mf));
#else
    (void)path;
    return file_error("memory mapping not implemented on this platform");
#endif
}

void enable_utf8_console() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
}

bool stdout_is_tty() {
#if defined(_WIN32)
    return _isatty(_fileno(stdout)) != 0;
#else
    return isatty(fileno(stdout)) != 0;
#endif
}

uint64_t available_memory_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return st.ullAvailPhys;
    return 0;
#else
    return 0;
#endif
}

bool console_is_own_window() {
#if defined(_WIN32)
    // One process attached to the console means it was created for us alone
    // (Explorer double-click); a shell launch attaches at least two.
    DWORD pids[2];
    return GetConsoleProcessList(pids, 2) == 1;
#else
    return false;
#endif
}

}  // namespace engine
