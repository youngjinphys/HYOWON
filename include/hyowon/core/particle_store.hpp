// Particle storage (Structure of Arrays).
#pragma once

#include "hyowon/core/types.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace hyowon {
namespace core {

// Positions are finite and in [0, L), momenta are finite and masses are finite and
// positive: require_admitted_particles sees to it where particles enter, the
// integrator where they move, and nothing else checks. On several MPI ranks the IDs
// of the owned particles increase on every rank and are unique over all.
class ParticleStore {
public:
    ParticleStore() = default;

    // Positions, IDs and explicit masses hold every local force source: the
    // owned prefix, then the read-only ghost suffix. Momenta and accelerations
    // exist only for owned particles.
    std::span<Real> get_positions_x() { return positions_x; }
    std::span<Real> get_positions_y() { return positions_y; }
    std::span<Real> get_positions_z() { return positions_z; }

    std::span<Real> get_momenta_x() { return momenta_x; }
    std::span<Real> get_momenta_y() { return momenta_y; }
    std::span<Real> get_momenta_z() { return momenta_z; }

    // The accelerations are omitted while the initial conditions are built, and
    // when the owned particles outgrow them. New elements are zero.
    std::span<Real> get_accelerations_x() { return owned(accelerations_x); }
    std::span<Real> get_accelerations_y() { return owned(accelerations_y); }
    std::span<Real> get_accelerations_z() { return owned(accelerations_z); }

    std::span<Real> get_masses() {
        if (uniform_mass.has_value()) {
            throw std::logic_error(
                "Masses are uniform; per-particle mass storage is not available");
        }
        return masses;
    }

    std::span<ParticleId> get_ids() { return ids; }

    std::span<const Real> get_positions_x() const { return positions_x; }
    std::span<const Real> get_positions_y() const { return positions_y; }
    std::span<const Real> get_positions_z() const { return positions_z; }
    Vec3 position(std::size_t index) const {
        return {positions_x[index], positions_y[index], positions_z[index]};
    }

    std::span<const Real> get_momenta_x() const { return momenta_x; }
    std::span<const Real> get_momenta_y() const { return momenta_y; }
    std::span<const Real> get_momenta_z() const { return momenta_z; }

    std::span<const Real> get_accelerations_x() const { return accelerations_x; }
    std::span<const Real> get_accelerations_y() const { return accelerations_y; }
    std::span<const Real> get_accelerations_z() const { return accelerations_z; }

    std::span<const Real> get_masses() const {
        if (uniform_mass.has_value()) {
            throw std::logic_error(
                "Masses are uniform; per-particle mass storage is not available");
        }
        return masses;
    }
    std::span<const ParticleId> get_ids() const { return ids; }

    std::optional<Real> get_uniform_mass() const { return uniform_mass; }
    // A uniform mass releases the per-source masses. Without one, every source
    // keeps the mass it had.
    void set_uniform_mass(std::optional<Real> value) {
        if (value.has_value()) {
            std::vector<Real>{}.swap(masses);
        } else if (uniform_mass.has_value()) {
            masses.assign(size(), *uniform_mass);
        }
        uniform_mass = value;
    }

    // Total local force-source count (owned prefix + ghost suffix).
    std::size_t size() const { return positions_x.size(); }
    std::size_t num_owned_particles() const { return num_owned_particles_; }
    std::size_t num_ghost_particles() const { return size() - num_owned_particles_; }

    Real mass_at(std::size_t index) const {
        return uniform_mass.has_value() ? *uniform_mass : masses[index];
    }

    // Changes the number of owned particles; the rows below it keep their values.
    // The accelerations lose their meaning. They keep their storage if it is
    // large enough, and are released before the other columns grow otherwise, so
    // that the old and the new storage do not add up to the peak.
    void resize(std::size_t n) {
        if (num_ghost_particles() != 0) {
            throw std::logic_error(
                "ParticleStore resize requires ghost sources to be cleared first");
        }
        for (auto* column : {&accelerations_x, &accelerations_y, &accelerations_z}) {
            if (column->capacity() < n) {
                std::vector<Real>{}.swap(*column);
            } else {
                column->resize(n);
            }
        }
        for_each_column([n](auto& column) {
            column.reserve(n);
            column.resize(n);
        });
        num_owned_particles_ = n;
    }

    // Copies an owned row, without its acceleration.
    void copy_row(std::size_t from, std::size_t to) {
        for_each_column([=](auto& column) { column[to] = column[from]; });
    }

    // Moves the owned row order[i] to row i, one column at a time, without the
    // accelerations. Not for a store with ghosts.
    void reorder_rows(std::span<const std::uint32_t> order) {
        for_each_column([order](auto& column) {
            const auto previous = column;
            for (std::size_t i = 0; i < order.size(); ++i) {
                column[i] = previous[order[i]];
            }
        });
    }

    void clear_ghosts() {
        for_each_source_column(
            [this](auto& column) { column.resize(num_owned_particles_); });
    }

    void reserve_ghost_capacity(std::size_t ghost_count) {
        for_each_source_column([this, ghost_count](auto& column) {
            column.reserve(num_owned_particles_ + ghost_count);
        });
    }

    void append_ghost_particle(const Vec3& pos, Real mass, ParticleId id) {
        positions_x.push_back(pos.x);
        positions_y.push_back(pos.y);
        positions_z.push_back(pos.z);
        if (!uniform_mass.has_value()) masses.push_back(mass);
        ids.push_back(id);
    }

private:
    // The columns of a force source, owned or ghost.
    template <class Visit>
    void for_each_source_column(Visit visit) {
        visit(positions_x);
        visit(positions_y);
        visit(positions_z);
        if (!uniform_mass.has_value()) visit(masses);
        visit(ids);
    }

    // The columns of an owned particle, except the accelerations.
    template <class Visit>
    void for_each_column(Visit visit) {
        for_each_source_column(visit);
        visit(momenta_x);
        visit(momenta_y);
        visit(momenta_z);
    }

    std::span<Real> owned(std::vector<Real>& column) {
        column.resize(num_owned_particles_);
        return column;
    }

    // Source fields: owned prefix plus compact read-only ghost suffix.
    std::vector<Real> positions_x;
    std::vector<Real> positions_y;
    std::vector<Real> positions_z;
    std::vector<Real> masses;
    std::vector<ParticleId> ids;

    // Integration fields: owned prefix only; ghosts never carry these values.
    std::vector<Real> momenta_x;
    std::vector<Real> momenta_y;
    std::vector<Real> momenta_z;
    std::vector<Real> accelerations_x;
    std::vector<Real> accelerations_y;
    std::vector<Real> accelerations_z;

    std::optional<Real> uniform_mass;

    std::size_t num_owned_particles_{0};
};

} // namespace core
} // namespace hyowon
