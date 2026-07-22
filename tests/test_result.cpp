#include "engine/result.h"
#include "test_framework.h"

using namespace engine;

TEST(result_holds_value) {
    Result<int> r(42);
    CHECK(r.ok());
    CHECK(r.value() == 42);
}

TEST(result_holds_error) {
    Result<int> r(format_error("bad tensor 'foo'"));
    CHECK(!r.ok());
    CHECK(r.error().kind == ErrorKind::Format);
    CHECK(r.error().message == "bad tensor 'foo'");
}

TEST(status_ok) {
    Status s = Status::ok_status();
    CHECK(s.ok());
}

TEST(status_error_carries_kind) {
    Status s(resource_error("need 8 GiB"));
    CHECK(!s.ok());
    CHECK(s.error().kind == ErrorKind::Resource);
}

TEST(errorkind_names) {
    CHECK(std::string(to_string(ErrorKind::Usage)) == "usage");
    CHECK(std::string(to_string(ErrorKind::Format)) == "format");
}
