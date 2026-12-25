// TOML parsing boundary: reject unknown keys, apply CLI overrides, validate
// SimulationParameters, and bind the exact parsed source SHA-256.
#pragma once

#include "hyowon/config/simulation_parameters.hpp"

#include <span>
#include <string>

namespace hyowon {
namespace config {

class ConfigLoader {
public:
    // config_file_sha256() of the result is that of the exact parsed file.
    // effective_config_sha256() hashes length-framed "hyowon-effective-config-v1",
    // that digest (lowercase hex), then sorted triples (dotted key, schema type,
    // raw override value). A frame is decimal byte count, ':' and bytes. Only
    // validated --set pairs participate; lexical spellings remain distinct, even
    // for equal values. `overrides` are section.key=value strings.
    static SimulationParameters load_with_identity(
        const std::string& filepath,
        std::span<const std::string> overrides = {});
};

} // namespace config
} // namespace hyowon
