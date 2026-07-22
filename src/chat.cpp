#include "engine/chat.h"

namespace engine {

int32_t llama3_eot_id(const Tokenizer& tok) {
    return tok.token_to_id("<|eot_id|>");
}

std::vector<int32_t> llama3_chat_prompt(const Tokenizer& tok,
                                        const std::string& system,
                                        const std::string& user) {
    const int32_t bot = tok.token_to_id("<|begin_of_text|>");
    const int32_t sh = tok.token_to_id("<|start_header_id|>");
    const int32_t eh = tok.token_to_id("<|end_header_id|>");
    const int32_t eot = tok.token_to_id("<|eot_id|>");
    // Not a Llama-3 vocab -> signal fallback to a raw prompt.
    if (bot < 0 || sh < 0 || eh < 0 || eot < 0) return {};

    std::vector<int32_t> ids;
    auto special = [&](int32_t id) { ids.push_back(id); };
    auto text = [&](const std::string& t) {
        std::vector<int32_t> e = tok.encode(t, /*add_bos=*/false);
        ids.insert(ids.end(), e.begin(), e.end());
    };
    auto header = [&](const char* role, const std::string& body) {
        special(sh);
        text(role);
        special(eh);
        text("\n\n" + body);
        special(eot);
    };

    special(bot);
    if (!system.empty()) header("system", system);
    header("user", user);
    // Open the assistant turn; the model generates the reply, then <|eot_id|>.
    special(sh);
    text("assistant");
    special(eh);
    text("\n\n");
    return ids;
}

}  // namespace engine
