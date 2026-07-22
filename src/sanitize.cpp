#include "engine/sanitize.h"

namespace engine {

std::string sanitize_for_terminal(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(in[i]);
        if (c == 0x1B) {
            // ESC: drop the escape and any following sequence so it can never
            // reach the terminal. CSI (ESC '[') runs until a final byte in
            // 0x40..0x7E; other forms consume one following byte.
            if (i + 1 < in.size() && in[i + 1] == '[') {
                i += 2;
                while (i < in.size()) {
                    const unsigned char f = static_cast<unsigned char>(in[i]);
                    if (f >= 0x40 && f <= 0x7E) break;  // final byte
                    ++i;
                }
            } else {
                ++i;  // skip the single escaped byte, if any
            }
            continue;
        }
        // Preserve newline and tab; drop other C0 controls and DEL.
        if (c == '\n' || c == '\t') {
            out.push_back(in[i]);
        } else if (c < 0x20 || c == 0x7F) {
            // dropped
        } else {
            out.push_back(in[i]);  // printable ASCII or UTF-8 continuation byte
        }
    }
    return out;
}

}  // namespace engine
