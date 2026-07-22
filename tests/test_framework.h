// A dependency-free test harness (ADR-017: no third-party libs).
// Usage:
//   TEST(my_case) { CHECK(1 + 1 == 2); CHECK_CLOSE(a, b, 1e-6); }
// One translation unit calls testfx::run_all() from main().
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace testfx {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

struct Failure {
    std::string msg;
};

inline void check(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        throw Failure{std::string(file) + ":" + std::to_string(line) +
                      ": CHECK failed: " + expr};
    }
}

inline void check_close(double a, double b, double tol, const char* expr,
                        const char* file, int line) {
    if (std::isnan(a) || std::isnan(b) || std::fabs(a - b) > tol) {
        throw Failure{std::string(file) + ":" + std::to_string(line) +
                      ": CHECK_CLOSE failed: " + expr + " (" +
                      std::to_string(a) + " vs " + std::to_string(b) + ")"};
    }
}

inline int run_all() {
    int passed = 0, failed = 0;
    for (auto& tc : registry()) {
        try {
            tc.fn();
            std::printf("[ PASS ] %s\n", tc.name.c_str());
            ++passed;
        } catch (Failure& f) {
            std::printf("[ FAIL ] %s\n    %s\n", tc.name.c_str(), f.msg.c_str());
            ++failed;
        } catch (std::exception& e) {
            std::printf("[ FAIL ] %s\n    unexpected exception: %s\n",
                        tc.name.c_str(), e.what());
            ++failed;
        }
    }
    std::printf("\n%d passed, %d failed, %d total\n", passed, failed,
                passed + failed);
    return failed == 0 ? 0 : 1;
}

}  // namespace testfx

#define TEST(name)                                                     \
    static void name();                                                \
    static ::testfx::Registrar reg_##name(#name, name);                \
    static void name()

#define CHECK(cond) ::testfx::check((cond), #cond, __FILE__, __LINE__)
#define CHECK_CLOSE(a, b, tol) \
    ::testfx::check_close((a), (b), (tol), #a " ~= " #b, __FILE__, __LINE__)
