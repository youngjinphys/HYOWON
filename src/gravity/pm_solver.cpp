#include "hyowon/gravity/pm_solver.hpp"

#include "../mesh/cic_self_energy.hpp"
#include "hyowon/math/mpi_exact_nonnegative_sum.hpp"
#include "hyowon/math/mpi_rank_order_sum.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "pm_mesh_loops.hpp"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace hyowon {
namespace gravity {

namespace {

// `label` names the scratch file.
RealMesh make_real_mesh(
    const mesh::MeshGeometry& geometry, const config::MemoryPolicyParams& policy,
    const char* label) {
    if (!config::uses_file_backed_scratch(policy.evolution_scratch_mode)) {
        return {nullptr, mesh::RealField(geometry.real_size())};
    }
    auto storage = std::make_unique<runtime::RealScratchBuffer>(
        geometry.real_size(), policy.evolution_scratch_mode, policy.scratch_directory,
        label);
    mesh::RealField field(storage->data(), storage->size(), mesh::external_mesh_storage);
    return {std::move(storage), std::move(field)};
}

ComplexMesh make_complex_mesh(
    const mesh::MeshGeometry& geometry, const config::MemoryPolicyParams& policy,
    const char* label) {
    using Mode = std::complex<core::Real>;
    const std::size_t count = geometry.complex_size();
    if (!config::uses_file_backed_scratch(policy.evolution_scratch_mode)) {
        return {nullptr, mesh::ComplexField(count)};
    }
    auto storage = std::make_unique<runtime::RawScratchBuffer>(
        count * sizeof(Mode), policy.evolution_scratch_mode, policy.scratch_directory, label);
    auto* data = static_cast<Mode*>(storage->data());
    std::uninitialized_value_construct_n(data, count);
    return {std::move(storage), mesh::ComplexField(data, count, mesh::external_mesh_storage)};
}

// Text for a std::bad_alloc while the meshes are being requested.
std::string mesh_allocation_failure(
    const mesh::MeshGeometry& geometry, bool two_complex_meshes) {
    return "PM mesh workspace allocation failed (std::bad_alloc) for box.pm_mesh_per_dimension = "
        + std::to_string(geometry.grid_size()) + ". It needs one real mesh of "
        + std::to_string(geometry.real_size() * sizeof(core::Real)) + " bytes, "
        + (two_complex_meshes ? "two complex meshes" : "one complex mesh") + " of "
        + std::to_string(geometry.complex_size() * sizeof(std::complex<core::Real>))
        + " bytes and smaller arrays. Use a smaller mesh, a host with more memory, or "
          "file-backed scratch with memory.evolution_scratch_mode = \"disk\" and "
          "memory.scratch_directory.";
}

} // namespace

PMSolver::PMSolver(
    const mesh::MeshGeometry& geom,
    mesh::PMForceMethod method,
    bool mpi_global_reduce,
    config::MemoryPolicyParams memory_policy)
    : geom_(geom),
      method_(method),
      mpi_global_reduce_(mpi_global_reduce),
      memory_policy_(std::move(memory_policy)) {}

void PMSolver::retire_output_grids() noexcept {
    // Distributed plans own their slab buffers.
    if (distributed_solver_) {
        distributed_solver_->release_force_fields();
        return;
    }
    real_.reset();
    modes_.reset();
    phi_modes_.reset();
    workspace_initialized_ = false;
}

void PMSolver::ensure_workspace() {
    if (workspace_initialized_) return;
#ifdef HYOWON_HAS_FFTW_MPI
    if (mpi_global_reduce_) {
        distributed_solver_ = DistributedPMSolver::create(
            geom_.box_size(), geom_.grid_size(), method_);
        workspace_initialized_ = true;
        return;
    }
#endif
    const bool spectral_gradient = method_.treepm_long_range();
    try {
        if (!fft_) {
            fft_ = std::make_unique<mesh::FFTBackend>(
                geom_, memory_policy_.evolution_scratch_mode,
                memory_policy_.scratch_directory);
            mass_assign_ = std::make_unique<mesh::CICMassAssignment>(geom_, memory_policy_);
            green_fn_ = std::make_unique<mesh::GreenFunction>(geom_, method_);
        }
        real_ = make_real_mesh(geom_, memory_policy_, "pm_real_1");
        modes_ = make_complex_mesh(geom_, memory_policy_, "pm_complex");
        if (spectral_gradient) {
            phi_modes_ = make_complex_mesh(geom_, memory_policy_, "pm_phi");
        }
        workspace_initialized_ = true;
    } catch (const std::bad_alloc&) {
        throw std::runtime_error(mesh_allocation_failure(geom_, spectral_gradient));
    }
}

std::array<core::Real, 27> PMSolver::make_self_kernel() {
    mesh::RealField& real = real_->field;
    mesh::ComplexField& modes = modes_->field;
    const std::array<core::Real, 1> origin{0.0};
    mass_assign_->deposit(origin, origin, origin, {}, 1.0, real);
    detail::normalize_density({real.data(), real.size()}, 1.0, geom_);
    fft_->forward(real, modes);
    green_fn_->apply(modes);
    fft_->inverse(modes, real);
    return mesh::detail::cic_self_kernel(geom_, {real.data(), real.size()});
}

PMEnergies PMSolver::measure_energies(
    int mpi_size,
    const std::array<std::span<const core::Real>, 3>& position,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    const std::array<std::span<const core::Real>, 3>* momentum) {
    const PMPotential potential = distributed_solver_
        ? distributed_solver_->potential()
        : PMPotential{geom_, *mass_assign_, real_->field, nullptr};
    core::Accum energy = 0.0;
    core::Accum directional = 0.0;
    core::Accum self_energy = 0.0;
    core::Accum self_directional = 0.0;
    runtime::run_mpi_stage(mpi_size, "PM energy interpolation", [&] {
        energy = potential.mass_assignment.interpolate_mass_weighted_sum(
            potential.field, potential.right_plane,
            position[0], position[1], position[2], masses, uniform_mass, 0.5);
        if (momentum) {
            directional =
                potential.mass_assignment.interpolate_mass_weighted_directional_derivative(
                    potential.field, potential.right_plane,
                    position[0], position[1], position[2], masses, uniform_mass,
                    (*momentum)[0], (*momentum)[1], (*momentum)[2]);
        }
    });
    // The kernel is made once, on the mesh of the potential, which has been read.
    if (!self_kernel_) {
#ifdef HYOWON_HAS_FFTW_MPI
        if (distributed_solver_) self_kernel_ = distributed_solver_->make_self_kernel();
        else
#endif
        runtime::run_mpi_stage(
            mpi_size, "PM self-energy kernel", [&] { self_kernel_ = make_self_kernel(); });
    }
    runtime::run_mpi_stage(mpi_size, "PM self-energy", [&] {
        self_energy = mesh::detail::cic_self_energy_sum(
            potential.geometry, *self_kernel_, position, masses, uniform_mass);
        if (momentum) {
            self_directional = mesh::detail::cic_self_energy_sum(
                potential.geometry, *self_kernel_, position, masses, uniform_mass, momentum);
        }
    });
    const auto total = [&](core::Accum local, const char* quantity) {
        return static_cast<core::Real>(math::mpi_rank_order_sum(local, mpi_size, quantity));
    };
    return {
        .potential_energy_comoving = total(energy, "PM potential energy"),
        .cic_self_energy_comoving = total(self_energy, "PM CIC self-energy"),
        .directional_potential_energy_comoving =
            total(directional, "PM potential energy directional derivative"),
        .directional_cic_self_energy_comoving =
            total(self_directional, "PM CIC self-energy directional derivative")};
}

PMEnergies PMSolver::measure_post_force_energy_diagnostics_in_place(
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    std::span<const core::Real> momentum_x,
    std::span<const core::Real> momentum_y,
    std::span<const core::Real> momentum_z) {
    const std::array momentum{momentum_x, momentum_y, momentum_z};
    return measure_energies(
        runtime::mpi_world_size(mpi_global_reduce_),
        {pos_x, pos_y, pos_z}, masses, uniform_mass, &momentum);
}

std::optional<PMEnergies> PMSolver::compute_forces_in_place(
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    std::span<core::Real> force_x,
    std::span<core::Real> force_y,
    std::span<core::Real> force_z,
    bool collect_energies,
    mesh::CICDepositWorkspace* deposition_workspace) {
    const int mpi_size = runtime::mpi_world_size(mpi_global_reduce_);
    runtime::run_mpi_stage(
        mpi_size, "PMSolver private force setup", [&] { ensure_workspace(); });
#ifdef HYOWON_HAS_FFTW_MPI
    if (distributed_solver_) {
        distributed_solver_->compute_forces(
            pos_x, pos_y, pos_z, masses, uniform_mass,
            force_x, force_y, force_z, collect_energies, deposition_workspace);
        if (!collect_energies) return std::nullopt;
        return measure_energies(mpi_size, {pos_x, pos_y, pos_z}, masses, uniform_mass, nullptr);
    }
#endif

    mesh::RealField& real = real_->field;
    mesh::ComplexField& modes = modes_->field;

    // The serial/replicated complex field has no live numerical value before
    // deposition, and the subsequent forward FFT overwrites its full extent.
    // Lend it to this deposit for the particle order; if it is too small, the
    // workspace uses its own storage.
    if (deposition_workspace) {
        deposition_workspace->set_transient_stable_index_storage(
            std::as_writable_bytes(std::span{
                modes.data(), modes.size()}));
    }

    runtime::run_mpi_stage(mpi_size, "PMSolver CIC deposition", [&] {
        mass_assign_->deposit(
            pos_x, pos_y, pos_z, masses, uniform_mass,
            real, nullptr, deposition_workspace);
    });

    const core::Real input_mass =
        math::exact_nonnegative_sum(pos_x.size(), masses, uniform_mass, mpi_size);

#ifdef HYOWON_HAS_MPI
    if (mpi_size > 1) {
        constexpr std::size_t largest_count = std::numeric_limits<int>::max();
        for (std::size_t offset = 0; offset < real.size(); offset += largest_count) {
            MPI_Allreduce(
                MPI_IN_PLACE,
                real.data() + offset,
                static_cast<int>(std::min(largest_count, real.size() - offset)),
                MPI_DOUBLE,
                MPI_SUM,
                MPI_COMM_WORLD);
        }
    }
#endif

    runtime::run_mpi_stage(mpi_size, "PMSolver replicated backend post-reduction processing", [&] {
        detail::normalize_density({real.data(), real.size()}, input_mass, geom_);
        fft_->forward(real, modes);
        green_fn_->apply(modes);

        if (method_.treepm_long_range()) {
            // Density is dead after the forward transform. Reuse its grid for
            // each inverse transform, gathering one component before the next.
            mesh::ComplexField& phi_modes = phi_modes_->field;
            std::copy(modes.begin(), modes.end(), phi_modes.begin());
            int axis = 0;
            for (const std::span<core::Real> force : {force_x, force_y, force_z}) {
                detail::spectral_gradient_modes(geom_, axis++, phi_modes, modes);
                fft_->inverse(modes, real);
                mass_assign_->interpolate_add(
                    real, nullptr, pos_x, pos_y, pos_z, force);
            }
            // phi_modes is not needed any more, so its inverse transform may
            // destroy it.
            if (collect_energies) fft_->inverse(phi_modes, real);
        } else {
            fft_->inverse(modes, real);
            mass_assign_->interpolate_centered_gradient3_add(
                real, {}, pos_x, pos_y, pos_z, force_x, force_y, force_z);
        }
    });
    if (!collect_energies) return std::nullopt;
    return measure_energies(mpi_size, {pos_x, pos_y, pos_z}, masses, uniform_mass, nullptr);
}

} // namespace gravity
} // namespace hyowon
