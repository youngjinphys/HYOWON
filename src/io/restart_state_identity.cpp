#include "hyowon/io/restart_state_identity.hpp"

#include "hyowon/core/portable_bit_cast.hpp"
#include "hyowon/io/content_hash.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace hyowon::io {
namespace {

constexpr std::string_view completed_global_step_phase =
    "completed_global_step";
constexpr std::string_view restart_state_product_kind = "restart_state";
constexpr std::uint64_t uniform_mass_tag = 0U;
constexpr std::uint64_t per_particle_mass_tag = 1U;

static_assert(std::numeric_limits<core::Real>::is_iec559
              && std::numeric_limits<core::Real>::digits == 53);
static_assert(sizeof(core::ParticleId) == sizeof(std::uint64_t));

void append_u64(Sha256Accumulator& root, std::uint64_t value) {
    root.update(std::as_bytes(std::span{&value, 1}));
}

void append_blob(Sha256Accumulator& root, std::string_view value) {
    append_u64(root, value.size());
    root.update(std::as_bytes(std::span{value.data(), value.size()}));
}

void append_real_bits(Sha256Accumulator& root, core::Real value) {
    append_u64(root, core::portable_bit_cast<std::uint64_t>(value));
}

// Element size, element count, byte count and SHA-256 of one field.
template <typename Value>
void append_field(
    Sha256Accumulator& root,
    std::string_view tag,
    std::span<const Value> values) {
    append_blob(root, tag);
    append_u64(root, sizeof(Value));
    append_u64(root, values.size());
    append_u64(root, values.size_bytes());
    append_blob(root, sha256_bytes(std::as_bytes(values)));
}

} // namespace

std::string sha256_restart_state(
    int rank,
    int ranks,
    std::string_view dynamics_sha256,
    const time::TimeStepper& stepper,
    const core::ParticleStore& particles) {
    if constexpr (std::endian::native != std::endian::little) {
        throw std::runtime_error(
            "Restart-state identity requires a qualified little-endian host");
    }
    const std::size_t count = particles.num_owned_particles();
    Sha256Accumulator root;
    append_blob(root, restart_state_product_kind);
    append_u64(root, static_cast<std::uint64_t>(rank));
    append_u64(root, static_cast<std::uint64_t>(ranks));
    append_blob(root, completed_global_step_phase);
    append_u64(root, stepper.current_step());
    append_real_bits(root, stepper.current_a());
    append_real_bits(root, stepper.delta_ln_a());
    append_blob(root, dynamics_sha256);
    append_u64(root, count);

    if (const auto uniform_mass = particles.get_uniform_mass()) {
        append_u64(root, uniform_mass_tag);
        append_real_bits(root, *uniform_mass);
    } else {
        append_u64(root, per_particle_mass_tag);
        append_field(root, "masses", particles.get_masses().first(count));
    }

    append_field(root, "positions_x", particles.get_positions_x().first(count));
    append_field(root, "positions_y", particles.get_positions_y().first(count));
    append_field(root, "positions_z", particles.get_positions_z().first(count));
    append_field(root, "momenta_x", particles.get_momenta_x().first(count));
    append_field(root, "momenta_y", particles.get_momenta_y().first(count));
    append_field(root, "momenta_z", particles.get_momenta_z().first(count));
    append_field(root, "ids", particles.get_ids().first(count));
    return root.finish_hex();
}

} // namespace hyowon::io
