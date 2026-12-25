#pragma once

#include "hyowon/config/simulation_parameters.hpp"
#include "hyowon/io/persisted_text_limits.hpp"

#include <cstdint>
#include <ios>
#include <locale>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace hyowon::io::detail {

// The text that `renderer` writes to an ostream in the classic locale with 17
// digits. Readers refuse a longer text, so it must not be written.
template <typename Renderer>
std::string render_bounded_text(Renderer&& renderer) {
    std::ostringstream output;
    output.imbue(std::locale::classic());
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.precision(17);
    renderer(output);
    std::string text = std::move(output).str();
    if (text.size() > MAXIMUM_PERSISTED_PROVENANCE_TEXT_BYTES) {
        throw std::length_error(
            "Bounded text serializer exceeds its admitted byte limit");
    }
    return text;
}

// The `key=value` lines of the identity texts that checkpoints and snapshots
// record. Stored texts are compared byte for byte, so no line may change.
struct KeyValueLines {
    std::ostream& out;

    // A string carries its length in bytes.
    void string(const char* key, std::string_view value) {
        out << key << '=' << value.size() << ':' << value << '\n';
    }
    void real(const char* key, core::Real value) { out << key << '=' << value << '\n'; }
    void count(const char* key, std::uint64_t value) { out << key << '=' << value << '\n'; }
    void flag(const char* key, bool value) { count(key, value ? 1 : 0); }

    void cosmology_and_box(const config::SimulationParameters& config) {
        const auto& cosmology = config.get_cosmology();
        real("h", cosmology.h);
        real("omega_m", cosmology.omega_m);
        real("omega_lambda", cosmology.omega_lambda);
        real("omega_b", cosmology.omega_b);
        real("sigma8", cosmology.sigma8);
        real("n_s", cosmology.n_s);

        const auto& box = config.get_box();
        real("box_L", box.L);
        count("box_N", box.N);
        count("box_N_mesh", box.N_mesh);
    }

    // Written only for a kernel or a node expansion that v0.1.2 lacks, so that
    // every other text is that of v0.1.2. No record of the expansion means monopole.
    void force_variants(const config::SimulationParameters& config) {
        const auto kernel = config.softening_kernel();
        if (kernel != gravity::SofteningKernel::Plummer) {
            string("gravity_softening_kernel", gravity::softening_kernel_name(kernel));
        }
        const auto multipole = config.tree_multipole();
        if (multipole != gravity::TreeMultipole::Monopole) {
            string("gravity_tree_multipole", gravity::tree_multipole_name(multipole));
        }
    }
};

} // namespace hyowon::io::detail
