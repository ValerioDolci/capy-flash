#pragma once

// Serving profiles (--profile NAME): the tested configuration of each published model, one row of
// the table in serve_profiles.cpp. The help text and the errors list what the table holds.

#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// The configurations the release launchers start (two 16 GB boards; 27b-16gb: one). They are
// inserted before the command line's own flags, so an explicit flag overrides its profile value;
// the KV capacity follows --max-context unless the profile sets it.
struct ServeProfile {
    std::string_view name;
    std::vector<std::string_view> flags;
    // With a DFlash2 drafter in the artifact (a `dflash2` component) and no `--spec` on the
    // command line: these replace the profile's `--spec` and `--draft-tokens` values, or are
    // added when it has none.
    std::vector<std::string_view> dflash2 = {};
};

// Throws std::invalid_argument, naming the known profiles, for an unknown name.
[[nodiscard]] const ServeProfile& find_profile(std::string_view name);
// The flags `--profile NAME` inserts. `dflash2_drafter`: the artifact carries a DFlash2 drafter
// and the command line names no `--spec`, so a profile with a DFlash2 configuration (27b) uses it.
[[nodiscard]] std::vector<std::string_view> serve_profile_flags(std::string_view name,
                                                                bool dflash2_drafter);
// Every profile's name, in the table's order.
[[nodiscard]] std::string profile_names(std::string_view separator);
// One indented help line per profile: its name and its flags.
[[nodiscard]] std::string profile_help();

} // namespace ninfer::serve
