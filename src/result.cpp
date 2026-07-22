#include "engine/result.h"

namespace engine {

const char* to_string(ErrorKind kind) {
    switch (kind) {
        case ErrorKind::Usage:    return "usage";
        case ErrorKind::File:     return "file";
        case ErrorKind::Format:   return "format";
        case ErrorKind::Resource: return "resource";
        case ErrorKind::Internal: return "internal";
    }
    return "unknown";
}

}  // namespace engine
