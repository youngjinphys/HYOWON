#pragma once

#include "hyowon/core/types.hpp"
#include "hyowon/mesh/green_function.hpp"
#include "hyowon/mesh/mass_assignment.hpp"
#include "hyowon/mesh/mesh_field.hpp"
#include "hyowon/mesh/mesh_geometry.hpp"
#include "hyowon/mesh/mpi_fft_backend.hpp"
#include "hyowon/mesh/pm_force_method.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>

namespace hyowon {
namespace gravity {

class PMSolver;

// Energies of the particles in the mesh potential, before the factor 1/a.
struct PMEnergies {
    // Sum_i 0.5 m_i phi_i.
    core::Real potential_energy_comoving{0.0};
    // CIC cloud self interaction through the same mesh operator. This
    // position-dependent term can dominate the potential energy of a coarse mesh
    // and is subtracted for the Layzer-Irvine measurement.
    core::Real cic_self_energy_comoving{0.0};
    // Derivatives of both along the momenta of the particles, if these are given.
    // They are derivatives of the CIC energies above, not of the centered-grid
    // force.
    core::Real directional_potential_energy_comoving{0.0};
    core::Real directional_cic_self_energy_comoving{0.0};
};

// The potential that a force calculation leaves on the mesh.
struct PMPotential {
    const mesh::MeshGeometry& geometry;
    const mesh::CICMassAssignment& mass_assignment;
    const mesh::RealField& field;
    const mesh::RealField* right_plane; // after a slab; null with a full mesh
};

// Particle-mesh solver on a mesh that the ranks share in slabs. PMSolver selects
// and calls it.
class DistributedPMSolver {
public:
    // With keep_potential, potential() is valid afterwards. Pure PM always keeps it.
    void compute_forces(
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<const core::Real> masses,
        std::optional<core::Real> uniform_mass,
        std::span<core::Real> acc_x,
        std::span<core::Real> acc_y,
        std::span<core::Real> acc_z,
        bool keep_potential,
        mesh::CICDepositWorkspace* deposition_workspace);

    PMPotential potential() const {
        return {geometry_, mass_assignment_, density_, size_ == 1 ? nullptr : &recv_right_plane_};
    }

private:
    friend class PMSolver;

    // Construction and destruction are collective over MPI_COMM_WORLD.
    static std::unique_ptr<DistributedPMSolver> create(
        core::Real box_size,
        std::size_t mesh_size,
        const mesh::PMForceMethod& method);

    DistributedPMSolver(
        core::Real box_size,
        std::size_t mesh_size,
        const mesh::PMForceMethod& method,
        mesh::MpiFFTBackend& fft,
        int rank,
        int size);

    bool use_exact_gradient_;
    int rank_;
    int size_;

    mesh::MeshGeometry geometry_;
    mesh::CICMassAssignment mass_assignment_;
    mesh::GreenFunction green_;

    std::unique_ptr<mesh::MpiFFTBackend> fft_;
    // The cells and the modes of the transforms, stored in fft_.
    mesh::RealField density_;
    mesh::ComplexField& phi_modes_;
    // Used only with the spectral gradient.
    mesh::RealField real_force_;
    mesh::ComplexField force_modes_;

    mesh::RealField exchange_plane_;
    mesh::RealField recv_left_plane_;
    mesh::RealField recv_right_plane_;

    // Add the deposit of the left neighbour's last cells to the first plane.
    void exchange_deposit_planes();
    // Receive the first plane of the right neighbour into recv_right_plane_.
    void exchange_field_planes(const mesh::RealField& field);
    // Receive the planes of the potential in density_ that a centered gradient
    // needs beyond this slab. They stay valid until the next exchange.
    mesh::PotentialHalo exchange_potential_halo();
    void release_force_fields() noexcept {
        real_force_ = mesh::RealField(0);
        force_modes_ = mesh::ComplexField(0);
    }
    void compute_axis_spectral(
        int axis,
        std::span<const core::Real> pos_x,
        std::span<const core::Real> pos_y,
        std::span<const core::Real> pos_z,
        std::span<core::Real> acceleration);
    // Collective. Overwrites the potential.
    std::array<core::Real, 27> make_self_kernel();
};

} // namespace gravity
} // namespace hyowon
