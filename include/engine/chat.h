// Chat templates. Instruct models are trained on a specific conversation
// structure with special tokens; wrapping the prompt this way is what makes the
// model answer-and-stop instead of continuing the document ("continuation bias").
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine/tokenizer.h"

namespace engine {

// Build the Llama-3 chat prompt as token ids:
//   <|begin_of_text|>
//   <|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>   (if system)
//   <|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>
//   <|start_header_id|>assistant<|end_header_id|>\n\n
// Special tokens are injected by id (looked up in the vocab); text is BPE-encoded.
// Returns empty if the tokenizer lacks the Llama-3 special tokens (not an
// instruct/llama-3 vocab), so the caller can fall back to a raw prompt.
std::vector<int32_t> llama3_chat_prompt(const Tokenizer& tok,
                                        const std::string& system,
                                        const std::string& user);

// The stop token for a chat turn (<|eot_id|>), or -1 if absent.
int32_t llama3_eot_id(const Tokenizer& tok);

}  // namespace engine
