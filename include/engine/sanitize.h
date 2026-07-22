// Terminal output safety (ADR-025). Model output is untrusted bytes rendered
// into a control-code-interpreting surface -- the CLI's XSS. This strips ANSI
// escape sequences and C0 control characters from decoded model text before it
// is printed, preserving newline and tab. Model text is UTF-8, so bytes >= 0x80
// (multibyte sequences) are left intact.
#pragma once

#include <string>

namespace engine {

std::string sanitize_for_terminal(const std::string& in);

}  // namespace engine
