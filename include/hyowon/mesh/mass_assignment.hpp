#pragma once

#include "hyowon/config/memory_policy.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/mesh/mesh_field.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>

namespace hyowon {
namespace gravity {
class PMSolver;
}
namespace mesh {

// Reusable deterministic-deposit storage for sequential force refreshes. A
// workspace must not be shared by concurrent deposits.
class CICDepositWorkspace {
public:
    CICDepositWorkspace();
    ~CICDepositWorkspace();

    CICDepositWorkspace(const CICDepositWorkspace&) = delete;
    CICDepositWorkspace& operator=(const CICDepositWorkspace&) = delete;

    void release() noexcept;

private:
    // PMSolver alone may lend its dead serial/replicated FFT output storage to
    // the next CIC deposit.
    void set_transient_stable_index_storage(
        std::span<std::byte> storage) noexcept;

    struct Impl;
    std::unique_ptr<Impl> impl_;

    friend class CICMassAssignment;
    friend class gravity::PMSolver;
};

// Planes of the potential next to a slab, in periodic order: one before its
// first plane and two after its last one. Not used with a full mesh.
struct PotentialHalo {
    const RealField* left{nullptr};
    const RealField* right{nullptr};
    const RealField* second_right{nullptr};
};

// Positions and masses are those of a core::ParticleStore, so nothing here checks
// that they are finite. The particles of a gather on a slab have been deposited on
// it before.
class CICMassAssignment {
public:
    // Masses are deposited in units of deposition_mass_unit.
    explicit CICMassAssignment(
        const MeshGeometry& geom,
        config::MemoryPolicyParams memory_policy = {},
        core::Real deposition_mass_unit = 1.0);

    // With `workspace` the particle-index and bin storage is kept for the next
    // call; the result is the same. The shift is subtracted from coordinates
    // before periodic wrapping, without materializing shifted arrays.
    // On a slab, the base x-cell of every particle must lie in it, and the plane
    // after the slab receives the upper-cell masses of its last plane.
    void deposit(
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        RealField& field,
        RealField* right_ghost = nullptr,
        CICDepositWorkspace* workspace = nullptr,
        core::Real shift = 0.0) const;

    // Add gathered values directly, avoiding an N-particle temporary.
    void interpolate_add(
        const RealField& field,
        const RealField* right_ghost,
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<core::Real> out_values) const;

    // Gather with local/right-plane CIC arithmetic and reduce scale*m_i*f_i in
    // deterministic particle order without materializing gathered values.
    core::Accum interpolate_mass_weighted_sum(
        const RealField& field,
        const RealField* right_ghost,
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        core::Accum scale) const;

    // Differentiate the CIC-gathered scalar field with respect to particle
    // position and contract it with a caller-supplied particle direction. The
    // result is sum_i m_i direction_i . grad S_i[field], without a particle-sized
    // gradient buffer. On an exact CIC cell boundary the selected-cell one-sided
    // derivative is used.
    core::Accum interpolate_mass_weighted_directional_derivative(
        const RealField& field,
        const RealField* right_ghost,
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        std::span<const core::Real> direction_x,
        std::span<const core::Real> direction_y,
        std::span<const core::Real> direction_z) const;

    // Add the centered-difference gradient -d(potential)/dx of all three axes,
    // taken at the mesh nodes and gathered with CIC weights. `potential` is
    // the full mesh or a slab; a slab also needs the halo planes. Particles
    // may be gathered in parallel, so the outputs must not overlap each other
    // or an input.
    void interpolate_centered_gradient3_add(
        const RealField& potential,
        const PotentialHalo& halo,
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<core::Real> out_x,
        std::span<core::Real> out_y,
        std::span<core::Real> out_z) const;

private:
    MeshGeometry geom_;
    config::MemoryPolicyParams memory_policy_;
    core::Real deposition_mass_unit_;
};

} // namespace mesh
} // namespace hyowon
