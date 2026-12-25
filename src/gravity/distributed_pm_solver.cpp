#ifdef HYOWON_HAS_FFTW_MPI
#include "hyowon/gravity/distributed_pm_solver.hpp"

#include "../mesh/cic_self_energy.hpp"

#include "hyowon/math/mpi_exact_nonnegative_sum.hpp"
#include "hyowon/mesh/mpi_slab_layout.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "pm_mesh_loops.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include <mpi.h>

namespace hyowon {
namespace gravity {

std::unique_ptr<DistributedPMSolver> DistributedPMSolver::create(
    core::Real box_size,
    std::size_t mesh_size,
    const mesh::PMForceMethod& method) {
    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    // Its destruction is collective. Until every rank has its solver, the
    // transforms belong to this function, which all ranks leave together.
    auto fft = std::make_unique<mesh::MpiFFTBackend>(mesh_size);
    std::unique_ptr<DistributedPMSolver> solver;
    runtime::run_mpi_stage(size, "DistributedPMSolver rank-local allocation", [&] {
        solver.reset(new DistributedPMSolver(
            box_size, mesh_size, method, *fft, rank, size));
    });
    solver->fft_ = std::move(fft);
    return solver;
}

DistributedPMSolver::DistributedPMSolver(
    core::Real box_size,
    std::size_t mesh_size,
    const mesh::PMForceMethod& method,
    mesh::MpiFFTBackend& fft,
    int rank,
    int size)
    : use_exact_gradient_(method.treepm_long_range()),
      rank_(rank),
      size_(size),
      geometry_(
          box_size,
          mesh_size,
          mesh::mpi_slab_layout(mesh_size, rank, size).count,
          mesh::mpi_slab_layout(mesh_size, rank, size).start,
          fft.modes().size()),
      mass_assignment_(geometry_),
      green_(geometry_, method),
      density_(
          fft.cells().data(), fft.cells().size(), mesh::external_mesh_storage),
      phi_modes_(fft.modes()),
      real_force_(0),
      force_modes_(0),
      exchange_plane_(mesh_size * mesh_size),
      recv_left_plane_(mesh_size * mesh_size),
      recv_right_plane_(mesh_size * mesh_size) {}

void DistributedPMSolver::exchange_deposit_planes() {
    if (size_ == 1) return;
    const int left = (rank_ - 1 + size_) % size_;
    const int right = (rank_ + 1) % size_;
    const int count = static_cast<int>(exchange_plane_.size());
    MPI_Sendrecv(
        exchange_plane_.data(), count, MPI_DOUBLE, right, 4101,
        recv_left_plane_.data(), count, MPI_DOUBLE, left, 4101,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    for (std::size_t index = 0; index < recv_left_plane_.size(); ++index) {
        density_[index] += recv_left_plane_[index];
    }
}

void DistributedPMSolver::exchange_field_planes(
    const mesh::RealField& field) {
    if (size_ == 1) return;
    const int left = (rank_ - 1 + size_) % size_;
    const int right = (rank_ + 1) % size_;
    const int count = static_cast<int>(recv_right_plane_.size());
    MPI_Sendrecv(
        field.data(), count, MPI_DOUBLE, left, 4201,
        recv_right_plane_.data(), count, MPI_DOUBLE, right, 4201,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

mesh::PotentialHalo DistributedPMSolver::exchange_potential_halo() {
    if (size_ == 1) return {};
    exchange_field_planes(density_);
    const int left = (rank_ - 1 + size_) % size_;
    const int right = (rank_ + 1) % size_;
    const int count = static_cast<int>(exchange_plane_.size());
    const std::size_t planes = geometry_.local_n0();
    MPI_Sendrecv(
        density_.data() + geometry_.real_index(planes - 1, 0, 0),
        count, MPI_DOUBLE, right, 4202,
        recv_left_plane_.data(), count, MPI_DOUBLE, left, 4202,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    // The plane after a slab of one plane is the first one of the right
    // neighbour, which has just arrived.
    const core::Real* second_plane = planes > 1
        ? density_.data() + geometry_.real_index(1, 0, 0)
        : recv_right_plane_.data();
    MPI_Sendrecv(
        second_plane, count, MPI_DOUBLE, left, 4203,
        exchange_plane_.data(), count, MPI_DOUBLE, right, 4203,
        MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    return {&recv_left_plane_, &recv_right_plane_, &exchange_plane_};
}

void DistributedPMSolver::compute_axis_spectral(
    int axis,
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<core::Real> acceleration) {
    detail::spectral_gradient_modes(geometry_, axis, phi_modes_, force_modes_);
    fft_->inverse(force_modes_, {real_force_.data(), real_force_.size()});
    exchange_field_planes(real_force_);
    runtime::run_mpi_stage(size_, "Distributed PM force interpolation", [&] {
        mass_assignment_.interpolate_add(
            real_force_, size_ == 1 ? nullptr : &recv_right_plane_,
            pos_x, pos_y, pos_z, acceleration);
    });
}

std::array<core::Real, 27> DistributedPMSolver::make_self_kernel() {
    const std::array<core::Real, 1> origin{0.0};
    const std::span<const core::Real> origin_span(
        origin.data(), geometry_.local_0_start() == 0 ? 1U : 0U);
    runtime::run_mpi_stage(size_, "Distributed PM self-energy CIC impulse deposition", [&] {
        mass_assignment_.deposit(
            origin_span,
            origin_span,
            origin_span,
            std::span<const core::Real>{},
            std::optional<core::Real>{1.0},
            density_,
            size_ == 1 ? nullptr : &exchange_plane_);
    });
    exchange_deposit_planes();

    detail::normalize_density({density_.data(), density_.size()}, 1.0, geometry_);
    fft_->forward();
    green_.apply(phi_modes_);
    fft_->inverse(phi_modes_, fft_->cells());

    // Each x plane belongs to one rank; the others add zero.
    auto kernel = mesh::detail::cic_self_kernel(
        geometry_, {density_.data(), density_.size()});
    if (size_ > 1) {
        MPI_Allreduce(
            MPI_IN_PLACE, kernel.data(), static_cast<int>(kernel.size()),
            MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }
    return kernel;
}

void DistributedPMSolver::compute_forces(
    std::span<const core::Real> pos_x,
    std::span<const core::Real> pos_y,
    std::span<const core::Real> pos_z,
    std::span<const core::Real> masses,
    std::optional<core::Real> uniform_mass,
    std::span<core::Real> acc_x,
    std::span<core::Real> acc_y,
    std::span<core::Real> acc_z,
    bool keep_potential,
    mesh::CICDepositWorkspace* deposition_workspace) {
    const core::Real total_mass = math::exact_nonnegative_sum(
        pos_x.size(), masses, uniform_mass, size_);
    runtime::run_mpi_stage(size_, "Distributed PM CIC deposition", [&] {
        mass_assignment_.deposit(
            pos_x,
            pos_y,
            pos_z,
            masses,
            uniform_mass,
            density_,
            size_ == 1 ? nullptr : &exchange_plane_,
            deposition_workspace);
    });

    exchange_deposit_planes();

    detail::normalize_density({density_.data(), density_.size()}, total_mass, geometry_);
    fft_->forward();
    green_.apply(phi_modes_);

    if (use_exact_gradient_) {
        runtime::run_mpi_stage(size_, "Distributed PM force field allocation", [&] {
            real_force_ = mesh::RealField(geometry_.real_size());
            force_modes_ = mesh::ComplexField(geometry_.complex_size());
        });
        compute_axis_spectral(0, pos_x, pos_y, pos_z, acc_x);
        compute_axis_spectral(1, pos_x, pos_y, pos_z, acc_y);
        compute_axis_spectral(2, pos_x, pos_y, pos_z, acc_z);
        if (keep_potential) {
            fft_->inverse(phi_modes_, fft_->cells());
            exchange_field_planes(density_);
        }
    } else {
        // The density source is dead after the forward transform. Reuse its slab
        // for the inverse-transformed potential and gather the gradient from it.
        fft_->inverse(phi_modes_, fft_->cells());
        const mesh::PotentialHalo halo = exchange_potential_halo();
        runtime::run_mpi_stage(size_, "Distributed PM centered-gradient gather", [&] {
            mass_assignment_.interpolate_centered_gradient3_add(
                density_, halo, pos_x, pos_y, pos_z, acc_x, acc_y, acc_z);
        });
    }
}

} // namespace gravity
} // namespace hyowon
#endif
