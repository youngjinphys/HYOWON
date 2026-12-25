#include "cic_coordinate.hpp"
#include "hyowon/mesh/mass_assignment.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/runtime/raw_scratch_buffer.hpp"
#include "hyowon/runtime/thread_policy.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef HYOWON_HAS_OPENMP
#include <omp.h>
#endif

namespace hyowon {
namespace mesh {

namespace detail {
namespace {

// Particle indices of 4 bytes. They are read and written with memcpy because
// the storage may be on loan from an array of another type.
class StableParticleOrder {
public:
    // Uses `loan` if it is large enough. Otherwise it keeps its own buffer and
    // replaces it only by a larger one.
    void ensure(
        std::size_t particle_count,
        const config::MemoryPolicyParams& policy,
        std::span<std::byte> loan) {
        const std::size_t bytes = particle_count * sizeof(std::uint32_t);
        if (loan.size() >= bytes) {
            storage_.reset();
            data_ = loan.data();
            return;
        }
        if (!storage_ || storage_->size_bytes() < bytes) {
            storage_.reset();
            storage_ = std::make_unique<runtime::RawScratchBuffer>(
                bytes,
                policy.evolution_scratch_mode,
                policy.scratch_directory,
                "cic_particle_order");
        }
        data_ = static_cast<std::byte*>(storage_->data());
    }

    void set(std::size_t cursor, std::size_t particle) {
        const auto value = static_cast<std::uint32_t>(particle);
        std::memcpy(data_ + cursor * sizeof(value), &value, sizeof(value));
    }

    std::size_t at(std::size_t cursor) const {
        std::uint32_t value = 0;
        std::memcpy(&value, data_ + cursor * sizeof(value), sizeof(value));
        return value;
    }

private:
    std::byte* data_{nullptr};
    std::unique_ptr<runtime::RawScratchBuffer> storage_;
};

struct XPlaneBins {
    StableParticleOrder particles;
    std::vector<std::size_t> offsets;
    std::vector<std::size_t> thread_cursors;
};

// Stable counting-sort by the wrapped base x-cell. Threads own contiguous
// particle ranges and their per-bin ranges are concatenated in thread order, so
// every bin preserves the original particle order independent of thread count.
// That makes plane accumulation reproducible while avoiding atomics in the
// eight-contribution CIC hot loop.
void build_x_plane_bins(
    std::span<const core::Real> pos_x,
    core::Real shift,
    const MeshGeometry& geom,
    const config::MemoryPolicyParams& policy,
    std::size_t thread_count,
    std::span<std::byte> loan,
    XPlaneBins& bins) {
    const std::size_t particle_count = pos_x.size();
    const std::size_t mesh_size = geom.grid_size();
    bins.particles.ensure(particle_count, policy, loan);
    bins.offsets.assign(mesh_size + 1, 0);
    bins.thread_cursors.assign(thread_count * mesh_size, 0);
    const CICCoordinateAxis axis(geom);

#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel num_threads(static_cast<int>(thread_count)) \
        if(thread_count > 1)
#endif
    {
#ifdef HYOWON_HAS_OPENMP
        const auto thread = static_cast<std::size_t>(omp_get_thread_num());
        const auto team = static_cast<std::size_t>(omp_get_num_threads());
#else
        const std::size_t thread = 0;
        const std::size_t team = 1;
#endif
        const std::size_t begin = particle_count * thread / team;
        const std::size_t end = particle_count * (thread + 1) / team;
        std::size_t* const cursors =
            bins.thread_cursors.data() + thread * mesh_size;
        for (std::size_t particle = begin; particle < end; ++particle) {
            ++cursors[axis(pos_x[particle] - shift).base];
        }

#ifdef HYOWON_HAS_OPENMP
        #pragma omp barrier
        #pragma omp single
#endif
        {
            // Replace each count by the first cursor of that thread and bin.
            std::size_t next = 0;
            for (std::size_t bin = 0; bin < mesh_size; ++bin) {
                for (std::size_t owner = 0; owner < thread_count; ++owner) {
                    next += std::exchange(
                        bins.thread_cursors[owner * mesh_size + bin], next);
                }
                bins.offsets[bin + 1] = next;
            }
        }

        for (std::size_t particle = begin; particle < end; ++particle) {
            bins.particles.set(cursors[axis(pos_x[particle] - shift).base]++, particle);
        }
    }
}

void zero_buffer(std::span<core::Real> values) {
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) \
        if(runtime::should_use_host_parallel_team(values.size()))
#endif
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = core::Real{0.0};
    }
}

} // namespace
} // namespace detail

struct CICDepositWorkspace::Impl {
    detail::XPlaneBins bins;
    std::span<std::byte> loan;
};

CICDepositWorkspace::CICDepositWorkspace()
    : impl_(std::make_unique<Impl>()) {}

CICDepositWorkspace::~CICDepositWorkspace() = default;

void CICDepositWorkspace::release() noexcept {
    *impl_ = {};
}

void CICDepositWorkspace::set_transient_stable_index_storage(
    std::span<std::byte> storage) noexcept {
    impl_->loan = storage;
}

CICMassAssignment::CICMassAssignment(
    const MeshGeometry& geom,
    config::MemoryPolicyParams memory_policy,
    core::Real deposition_mass_unit)
    : geom_(geom),
      memory_policy_(std::move(memory_policy)),
      deposition_mass_unit_(deposition_mass_unit) {}

void CICMassAssignment::deposit(
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    RealField& field,
    RealField* right_ghost,
    CICDepositWorkspace* workspace,
    core::Real shift) const {
    detail::XPlaneBins local_bins;
    detail::XPlaneBins& bins = workspace ? workspace->impl_->bins : local_bins;
    // A loan is valid only for this deposit.
    const std::span<std::byte> loan = workspace
        ? std::exchange(workspace->impl_->loan, {})
        : std::span<std::byte>{};

    const std::size_t n_part = pos_x.size();
    const std::size_t N = geom_.grid_size();
    const std::size_t local_planes = geom_.local_n0();
    const std::size_t local_start = geom_.local_0_start();

    // Use a thread for binning only when its average particle work covers at
    // least one mesh row.
    detail::build_x_plane_bins(
        pos_x, shift, geom_, memory_policy_,
        runtime::host_parallel_worker_capacity(n_part / N), loan, bins);

    // Particles of another slab would be lost or counted in another plane.
    if (bins.offsets[local_start] != 0
        || bins.offsets[local_start + local_planes] != n_part) {
        throw std::invalid_argument(
            "CIC particle base cell is outside the local mesh slab");
    }

    detail::zero_buffer(field);
    if (right_ghost) detail::zero_buffer(*right_ghost);

    const detail::CICCoordinateAxis axis(geom_);
    const auto deposit_plane = [&](std::size_t local_x) {
        core::Real* const plane = local_x < local_planes
            ? field.data() + local_x * N * N
            : right_ghost->data();
        const auto accumulate_source_bin =
            [&](std::size_t base_x, bool upper_x_weight) {
                for (std::size_t cursor = bins.offsets[base_x];
                     cursor < bins.offsets[base_x + 1];
                     ++cursor) {
                    const std::size_t particle = bins.particles.at(cursor);
                    const auto x = axis(pos_x[particle] - shift);
                    const auto y = axis(pos_y[particle] - shift);
                    const auto z = axis(pos_z[particle] - shift);
                    const core::Real x_weight =
                        upper_x_weight ? x.fraction : (1.0 - x.fraction);
                    const auto wy = detail::cic_gather_axis_weights(y.fraction);
                    const auto wz = detail::cic_gather_axis_weights(z.fraction);
                    const core::Real mass =
                        (uniform_mass ? *uniform_mass : masses[particle])
                        / deposition_mass_unit_;

                    for (int y_offset = 0; y_offset < 2; ++y_offset) {
                        const std::size_t gy =
                            geom_.wrap_index(y.base + y_offset);
                        for (int z_offset = 0; z_offset < 2; ++z_offset) {
                            const std::size_t gz =
                                geom_.wrap_index(z.base + z_offset);
                            plane[gy * N + gz] +=
                                mass * x_weight * wy[y_offset] * wz[z_offset];
                        }
                    }
                }
            };

        // A destination plane receives lower-x contributions from particles
        // based in that plane and upper-x contributions from the previous plane.
        const auto global_x = static_cast<std::int64_t>(local_start + local_x);
        accumulate_source_bin(geom_.wrap_index(global_x), false);
        accumulate_source_bin(geom_.wrap_index(global_x - 1), true);
    };

    // One thread writes a plane, in the particle order of the bins, so the team
    // size does not change the result. The upper cells of the last plane of a slab
    // lie in the plane after it.
    const std::size_t planes = local_planes + (right_ghost ? 1 : 0);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(dynamic) \
        if(runtime::should_use_host_parallel_team(n_part))
#endif
    for (std::size_t local_x = 0; local_x < planes; ++local_x) deposit_plane(local_x);
}

namespace detail {

namespace {

// The CIC-weighted sum of the eight mesh values of a stencil.
core::Real gather_cic(const CICStencil& stencil) {
    core::Real sum = 0.0;
    for (int ox = 0; ox < 2; ++ox) {
        for (int oy = 0; oy < 2; ++oy) {
            for (int oz = 0; oz < 2; ++oz) {
                const core::Real weight = stencil.weight[0][ox]
                    * stencil.weight[1][oy] * stencil.weight[2][oz];
                sum += stencil.value[ox][oy][oz] * weight;
            }
        }
    }
    return sum;
}

} // namespace
} // namespace detail

core::Accum CICMassAssignment::interpolate_mass_weighted_sum(
    const RealField& field,
    const RealField* right_ghost,
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    core::Accum scale) const {
    const detail::CICCoordinateAxis axis(geom_);
    return math::deterministic_blocked_sum(
        pos_x.size(),
        [&](std::size_t i) -> core::Accum {
            const core::Real mass = uniform_mass ? *uniform_mass : masses[i];
            return scale * mass * detail::gather_cic(detail::gather_cic_stencil(
                geom_, axis, field, right_ghost, pos_x[i], pos_y[i], pos_z[i]));
        });
}

void CICMassAssignment::interpolate_add(
    const RealField& field,
    const RealField* right_ghost,
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<core::Real> out_values) const {
    const detail::CICCoordinateAxis axis(geom_);
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) \
        if(runtime::should_use_host_parallel_team(pos_x.size()))
#endif
    for (std::size_t particle = 0; particle < pos_x.size(); ++particle) {
        out_values[particle] += detail::gather_cic(detail::gather_cic_stencil(
            geom_, axis, field, right_ghost,
            pos_x[particle], pos_y[particle], pos_z[particle]));
    }
}

} // namespace mesh
} // namespace hyowon
