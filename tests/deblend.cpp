#include "hyowon/halo/density_peak_deblender.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <random>

// Two well separated halos of 2000 and 1000 particles must stay two density
// basins. In these three realisations a chain of small basins joins them when
// each saddle is compared with the peaks of the initial basins instead of the
// peaks of the components merged so far.
int main() {
    using namespace hyowon;
    struct Case { double separation; std::uint64_t seed; };
    int status = 0;
    for (const Case c : {Case{1.5, 8}, Case{1.5, 16}, Case{2.0, 18}}) {
        std::mt19937_64 rng(c.seed);
        const auto uniform = [&] {
            return (static_cast<double>(rng() >> 11) + 0.5) / 9007199254740992.0;
        };
        core::ParticleStore particles;
        particles.resize(3000);
        const auto add_halo = [&](std::size_t first, std::size_t count, double center) {
            // Hernquist sphere of scale 0.2, cut at ten scale radii.
            for (std::size_t i = first; i < first + count; ++i) {
                const double m = uniform() * (100.0 / 121.0);
                const double r = 0.2 * std::sqrt(m) / (1 - std::sqrt(m));
                const double z = 2 * uniform() - 1;
                const double phi = 2 * std::numbers::pi * uniform();
                const double s = std::sqrt(1 - z * z);
                particles.get_positions_x()[i] = center + r * s * std::cos(phi);
                particles.get_positions_y()[i] = 10 + r * s * std::sin(phi);
                particles.get_positions_z()[i] = 10 + r * z;
                particles.get_ids()[i] = i + 1;
            }
        };
        add_halo(0, 2000, 9.0);
        add_halo(2000, 1000, 9.0 + c.separation);
        particles.set_uniform_mass(1.0);
        halo::FoFMembership candidate;
        for (std::size_t i = 0; i < 3000; ++i) candidate.particle_indices.push_back(i);
        const auto peaks =
            halo::deblend_density_peaks(particles, candidate, 20.0, 16, 0.5);
        int large = 0;
        for (const auto& peak : peaks) large += peak.particle_indices.size() > 400;
        if (large != 2) {
            std::fprintf(stderr, "separation %.1f seed %llu: %d large basins\n",
                         c.separation, static_cast<unsigned long long>(c.seed), large);
            status = 1;
        }
    }
    return status;
}
