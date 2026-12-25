#pragma once

#include "hyowon/config/memory_policy.hpp"
#include "hyowon/core/types.hpp"
#include "hyowon/gravity/distributed_pm_solver.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/mesh/green_function.hpp"
#include "hyowon/mesh/mass_assignment.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/mesh/pm_force_method.hpp"
#include "hyowon/runtime/raw_scratch_buffer.hpp"
#include "hyowon/runtime/real_scratch_buffer.hpp"

#include <array>
#include <memory>
#include <optional>
#include <span>

namespace hyowon {
namespace gravity {

class TreePMSolver;

// FFT meshes of a single process, in memory or, by memory.evolution_scratch_mode,
// in a scratch file. The view `field` is released before its storage.
struct RealMesh {
    std::unique_ptr<runtime::RealScratchBuffer> storage;
    mesh::RealField field;
};
struct ComplexMesh {
    std::unique_ptr<runtime::RawScratchBuffer> storage;
    mesh::ComplexField field;
};

class PMSolver {
public:
    // PMForceMethod binds the Green function, gradient, split, and CIC choices.
    // mpi_global_reduce makes force entrypoints collective over MPI_COMM_WORLD;
    // distributed FFT workspace destruction is likewise collective before finalize.
    PMSolver(
        const mesh::MeshGeometry& geom,
        mesh::PMForceMethod method,
        bool mpi_global_reduce,
        config::MemoryPolicyParams memory_policy);

    // Adds the force to the given arrays. With collect_energies the energies are
    // measured too, summed over all ranks, and returned. A deposition
    // workspace is reused between calls; on a full mesh the deposit may also
    // borrow the complex mesh, which holds nothing at that time.
    std::optional<PMEnergies> compute_forces_in_place(
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        std::span<core::Real> force_x,
        std::span<core::Real> force_y,
        std::span<core::Real> force_z,
        bool collect_energies,
        mesh::CICDepositWorkspace* deposition_workspace = nullptr);

    // For pure PM, right after a force calculation without collect_energies and
    // before anything else changes the particles, except their momenta: the
    // energies in the potential that it left on the mesh, and their derivatives
    // along the momenta. The first call may overwrite that potential.
    PMEnergies measure_post_force_energy_diagnostics_in_place(
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        std::span<const core::Real> momentum_x,
        std::span<const core::Real> momentum_y,
        std::span<const core::Real> momentum_z);

    // Release the force grids of a full mesh, or the separate spectral force
    // fields of the slabs. The next refresh reacquires them; distributed FFT
    // plan-owned slabs remain.
    void retire_output_grids() noexcept;

private:
    friend class TreePMSolver;

    mesh::MeshGeometry geom_;
    mesh::PMForceMethod method_;
    bool mpi_global_reduce_{false};
    config::MemoryPolicyParams memory_policy_;
    bool workspace_initialized_{false};

    std::unique_ptr<DistributedPMSolver> distributed_solver_;
    std::unique_ptr<mesh::FFTBackend> fft_;
    std::unique_ptr<mesh::CICMassAssignment> mass_assign_;
    std::unique_ptr<mesh::GreenFunction> green_fn_;
    std::optional<RealMesh> real_;
    std::optional<ComplexMesh> modes_;
    std::optional<ComplexMesh> phi_modes_;

    std::optional<std::array<core::Real, 27>> self_kernel_;

    void ensure_workspace();
    std::array<core::Real, 27> make_self_kernel();
    PMEnergies measure_energies(
        int mpi_size,
        const std::array<std::span<const core::Real>, 3>& position,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        const std::array<std::span<const core::Real>, 3>* momentum);
};

} // namespace gravity
} // namespace hyowon
