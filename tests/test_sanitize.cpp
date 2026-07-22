#include "engine/sanitize.h"
#include "test_framework.h"

#include <string>

using engine::sanitize_for_terminal;

TEST(sanitize_passes_plain_text) {
    CHECK(sanitize_for_terminal("Hello, world!") == "Hello, world!");
}

TEST(sanitize_preserves_newline_and_tab) {
    CHECK(sanitize_for_terminal("a\nb\tc") == "a\nb\tc");
}

TEST(sanitize_strips_ansi_color) {
    // "\x1b[31mRED\x1b[0m" -> "RED"
    std::string in = "\x1b[31mRED\x1b[0m";
    CHECK(sanitize_for_terminal(in) == "RED");
}

TEST(sanitize_strips_cursor_and_title) {
    // Window-title escape (OSC-ish) and cursor move must not survive.
    std::string in = "x\x1b[2J\x1b[Hy";
    CHECK(sanitize_for_terminal(in) == "xy");
}

TEST(sanitize_drops_c0_controls) {
    std::string in;
    in.push_back('a');
    in.push_back(static_cast<char>(0x07));  // BEL
    in.push_back(static_cast<char>(0x00));  // NUL
    in.push_back('b');
    CHECK(sanitize_for_terminal(in) == "ab");
}

TEST(sanitize_keeps_utf8_multibyte) {
    // "café 😀" in UTF-8 -- all bytes >= 0x80 must be preserved.
    std::string in = "caf\xC3\xA9 \xF0\x9F\x98\x80";
    CHECK(sanitize_for_terminal(in) == in);
}

TEST(sanitize_lone_escape) {
    std::string in;
    in.push_back('a');
    in.push_back(static_cast<char>(0x1B));  // lone ESC at end
    CHECK(sanitize_for_terminal(in) == "a");
}
