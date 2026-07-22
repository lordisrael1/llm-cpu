// Error taxonomy + Result<T> (ADR-015, ADR-023).
// Core code returns Result/Status (never throws in the hot path); ignoring a
// result is a compile error via [[nodiscard]].
#pragma once

#include <string>
#include <utility>
#include <variant>

namespace engine {

// The five error classes (ADR-023). Mapped to CLI exit codes in app/main.cpp.
enum class ErrorKind {
    Usage,     // bad flag / argument      -> print help hint
    File,      // missing / unreadable     -> name the path
    Format,    // validation failure       -> name the field / tensor
    Resource,  // not enough memory / etc. -> say how much was needed
    Internal,  // an invariant broke       -> ask for a bug report
};

const char* to_string(ErrorKind kind);

struct Error {
    ErrorKind kind;
    std::string message;
};

// Convenience constructors so call sites read cleanly.
inline Error usage_error(std::string m)    { return Error{ErrorKind::Usage,    std::move(m)}; }
inline Error file_error(std::string m)     { return Error{ErrorKind::File,     std::move(m)}; }
inline Error format_error(std::string m)   { return Error{ErrorKind::Format,   std::move(m)}; }
inline Error resource_error(std::string m) { return Error{ErrorKind::Resource, std::move(m)}; }
inline Error internal_error(std::string m) { return Error{ErrorKind::Internal, std::move(m)}; }

// Result<T>: either a value or an Error. [[nodiscard]] so a dropped error
// fails the build (ADR-024: no silent failures).
template <class T>
class [[nodiscard]] Result {
public:
    Result(T value) : data_(std::move(value)) {}
    Result(Error err) : data_(std::move(err)) {}

    bool ok() const { return std::holds_alternative<T>(data_); }
    explicit operator bool() const { return ok(); }

    T& value() { return std::get<T>(data_); }
    const T& value() const { return std::get<T>(data_); }

    const Error& error() const { return std::get<Error>(data_); }

private:
    std::variant<T, Error> data_;
};

// Status = a Result carrying no value (success or Error).
class [[nodiscard]] Status {
public:
    Status() : err_{}, ok_(true) {}
    Status(Error err) : err_(std::move(err)), ok_(false) {}

    static Status ok_status() { return Status(); }

    bool ok() const { return ok_; }
    explicit operator bool() const { return ok_; }
    const Error& error() const { return err_; }

private:
    Error err_;
    bool ok_;
};

}  // namespace engine
