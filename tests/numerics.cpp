#include "hyowon/cosmology/units.hpp"
#include "hyowon/cosmology/cosmology_model.hpp"
#include "hyowon/cosmology/drift_kick_factors.hpp"
#include "hyowon/gravity/pm_solver.hpp"
#include "../src/mesh/cic_self_energy.hpp"
#include "hyowon/mesh/mass_assignment.hpp"
#include "hyowon/mesh/mpi_slab_layout.hpp"
#include "hyowon/math/decimal_real.hpp"
#include "hyowon/math/deterministic_sum.hpp"
#include "hyowon/math/gauss_legendre.hpp"
#include "hyowon/math/exact_binary64_product_sum.hpp"
#include "hyowon/validation/conservation_checks.hpp"
#include "hyowon/validation/layzer_irvine_ratio.hpp"
#include "hyowon/time/time_stepper.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace {
hyowon::config::SimulationParameters kinetic_config() {
    using namespace hyowon;
    return config::SimulationParameters(
        {.h=.7,.omega_m=1.,.omega_lambda=0.,.omega_b=0.,.sigma8=.8,.n_s=1.},
        {.L=4.,.N=4,.N_mesh=4}, {.solver="PM"},
        {.z_start=9.,.z_final=8.,.delta_ln_a=.01},
        {.mode="snapshot"}, {}, {}, {}, {});
}
} // namespace

int main() {
    using namespace hyowon;
    {
        using math::decimal_real;
        if (decimal_real("+.5e1") != 5. || decimal_real("5e-324") != 0x1p-1074
            || decimal_real("1e-400") != 0. || decimal_real("1e400") || decimal_real("")
            || decimal_real("0x10") || decimal_real(" 1") || decimal_real("0,5")) {
            throw std::runtime_error("decimal_real read a number or another text wrongly");
        }
    }
    {
        using validation::layzer_irvine_ratio;
        if (layzer_irvine_ratio(-2., 1., -4.) != .5 || layzer_irvine_ratio(2., 4., -1.) != .5
            || layzer_irvine_ratio(0., 0., 0.) != 0.) {
            throw std::runtime_error("Layzer-Irvine ratio finite-input normalization mismatch");
        }
    }
    {
        const auto close = [](double value,double expected,double tolerance) {
            return std::isfinite(value)
                && std::abs(value-expected)<=tolerance*std::abs(expected);
        };
        constexpr double tol=64.*std::numeric_limits<double>::epsilon();
        const cosmology::CosmologyModel eds(
            {.h=.7,.omega_m=1.,.omega_lambda=0.,.omega_b=0.,.sigma8=.8,.n_s=1.});
        // Matter-only analytic solution in the code units H0=100.
        const std::array a{.0625,.25,1.};
        const std::array H{6400.,800.,100.};
        for (std::size_t i=0;i<a.size();++i) {
            if (!close(eds.H(a[i]),H[i],tol)
                || !close(eds.Omega_m(a[i]),1.,tol)
                || !close(eds.D1(a[i]),a[i],tol)
                || !close(eds.f1(a[i]),1.,tol)
                || !close(eds.D2(a[i]),-3.*a[i]*a[i]/7.,tol)
                || !close(eds.f2(a[i]),2.,tol))
                throw std::runtime_error("EdS expansion or growth differs from the analytic solution");
        }
        // D=2(1/sqrt(a1)-1/sqrt(a2))/100 and
        // K=2(sqrt(a2)-sqrt(a1))/100.
        cosmology::DriftKickIntegrator factors(eds);
        const std::array D{.06,.02},K{.015,.01};
        for (std::size_t i=0;i<D.size();++i) {
            if (!close(factors.drift_factor(a[i],1.),D[i],tol)
                || !close(factors.kick_factor(a[i],1.),K[i],tol)
                || !close(factors.drift_factor(1.,a[i]),-D[i],tol)
                || !close(factors.kick_factor(1.,a[i]),-K[i],tol)
                || factors.drift_factor(a[i],a[i])!=0.
                || factors.kick_factor(a[i],a[i])!=0.)
                throw std::runtime_error("EdS drift or kick differs from its analytic integral");
        }
        // With this Lambda the growth is that of EdS to rounding.
        const cosmology::CosmologyModel tiny_lambda(
            {.h=.7,.omega_m=0x1.fffffffffffffp-1,.omega_lambda=0x1p-53,
             .omega_b=0.,.sigma8=.8,.n_s=1.});
        if (tiny_lambda.D1(.25)!=.25 || tiny_lambda.f1(.25)!=1.)
            throw std::runtime_error("Growth with a tiny Lambda differs from EdS");

        const cosmology::CosmologyModel lambda(
            {.h=.7,.omega_m=.3,.omega_lambda=.7,.omega_b=.05,.sigma8=.8,.n_s=1.});
        // Independent growing-mode integral: E(a)=sqrt(Om/a^3+OL),
        // I(a)=integral_0^a da'/(a'^3 E(a')^3), D1=E I/(E(1) I(1)),
        // f1=-3 Omega_m(a)/2 + a I'(a)/I(a).
        // Constants rounded from high-precision quadrature using the represented
        // densities .3 and .7; the tolerance is a regression criterion.
        constexpr std::array epochs{.25,.5,1.};
        constexpr std::array linear{0x1.467e191cd79fbp-2,0x1.393e9a8bdc8b5p-1,1.};
        constexpr std::array rate{0x1.f6177b7689d25p-1,0x1.bd12f07cc72b2p-1,0x1.068d3ad306990p-1};
        constexpr std::array hubble{0x1.be181ae671110p+8,0x1.6022e6ff35bc7p+7,100.};
        constexpr std::array matter{0x1.edfd6d58c389ap-1,0x1.8c6318c6318c6p-1,0x1.3333333333333p-2};
        constexpr double lambda_tol=1.e-10;
        for (std::size_t i=0;i<epochs.size();++i) {
            if (!close(lambda.H(epochs[i]),hubble[i],lambda_tol)
                || !close(lambda.Omega_m(epochs[i]),matter[i],lambda_tol)
                || !close(lambda.D1(epochs[i]),linear[i],lambda_tol)
                || !close(lambda.f1(epochs[i]),rate[i],lambda_tol))
                throw std::runtime_error("Matter-Lambda expansion or linear growth differs from independent reference");
        }
        // With t=sqrt(a), integrate 2/(100 sqrt(Om+OL t^6)),
        // with an additional t^-2 for D, from t=1/2 to 1.
        cosmology::DriftKickIntegrator lambda_factors(lambda);
        if (!close(lambda_factors.drift_factor(.25,1.),0x1.01e4e42b286c1p-5,lambda_tol)
            || !close(lambda_factors.kick_factor(.25,1.),0x1.e6489d2fd99b5p-7,lambda_tol))
            throw std::runtime_error("Matter-Lambda drift or kick differs from independent integral");
    }
    {
        const std::array stops{.75,1.5,2.};
        const std::array intermediate{.75,1.5};
        const time::TimeStepper schedule(.5,2.,.2,stops);
        const time::TimeStepper implicit_final(.5,2.,.2,intermediate);
        const auto& boundaries = schedule.boundaries();
        if (boundaries != implicit_final.boundaries()
            || boundaries.front()!=.5 || boundaries.back()!=2.) {
            throw std::runtime_error("TimeStepper changed exact stops or boundary count");
        }
        for (double stop : stops) {
            if (std::find(boundaries.begin(),boundaries.end(),stop)==boundaries.end())
                throw std::runtime_error("TimeStepper omitted explicit stop");
        }
        for (std::size_t i=0;i<boundaries.size();++i) {
            time::TimeStepper restored(.5,2.,.2,stops);
            restored.restore_state(i,boundaries[i]);
            const auto next=restored.next_step();
            if (i+1==boundaries.size()) {
                if (next) throw std::runtime_error("TimeStepper did not exhaust at final stop");
            } else if (!next || next->a_begin()!=boundaries[i]
                || next->a_end()!=boundaries[i+1]
                || !(next->a_begin()<next->a_half() && next->a_half()<next->a_end())) {
                throw std::runtime_error("TimeStepper lost restored boundary or midpoint");
            }
        }
        const double huge=std::numeric_limits<double>::max();
        const time::TimeStepper one(1.,1.+0x1p-51,huge);
        const time::TimeStep half(1.,1.+0x1p-51);
        if (one.num_steps()!=1 || half.a_half()!=1.+0x1p-52) {
            throw std::runtime_error("TimeStepper lost valid very small step ratio");
        }
        const time::TimeStepper fine(1.,1.+0x1p-48,0x1p-50);
        if (fine.num_steps()!=4 || fine.boundaries().back()!=1.+0x1p-48)
            throw std::runtime_error("TimeStepper changed minimum cadence");
        // Here the hundredth multiple of delta_ln_a lies a few ulp below a = 1.
        if (time::TimeStepper(1./128.,1.,std::log(128.)/100.).num_steps()!=100)
            throw std::runtime_error("TimeStepper added a step that only rounding makes");
    }
    mesh::MeshGeometry geometry(4., 4);
    mesh::RealField mass(geometry.real_size());
    std::array<double, 3> x{0., .25, 3.875}, y{.5, 2.25, 0.}, z{.5, .625, 3.25};
    mesh::CICMassAssignment(geometry).deposit(x, y, z, {}, 2., mass);
    double total = 0;
    for (std::size_t i=0; i<mass.size(); ++i) total += mass[i];
    if (total != 6.) throw std::runtime_error("CIC lost mass across a periodic seam");
    // FFTW-MPI message lengths are int: a 2048^3 mesh needs more than two ranks.
    bool refused = false;
    try { mesh::require_fftw_mpi_message_counts(2048, 2); }
    catch (const std::overflow_error&) { refused = true; }
    if (!refused) throw std::runtime_error("Accepted a transpose longer than INT_MAX");
    mesh::require_fftw_mpi_message_counts(2048, 4);
    mesh::require_fftw_mpi_message_counts(1024, 2);
    const auto sum = math::deterministic_blocked_sum(4, [](auto i) {
        return std::array{1.e20, 1., -1.e20, 0.}[i];
    }, 2);
    if (sum != 1.) throw std::runtime_error("Lost low part of a block sum");
    // Distinct nodes within one cell and across neighboring cells.
    for (const int ulps : {22,78}) {
        bool collapsed = false;
        try {
            (void)math::gauss_legendre(math::gauss_legendre_16,
                [](double){return 1.;}, 1., 1.+ulps*0x1p-52, 2, "test");
        } catch (const std::underflow_error&) { collapsed=true; }
        if (!collapsed) throw std::runtime_error("Gauss-Legendre accepted repeated nodes");
    }
    const auto poly = [](double x){return static_cast<long double>(x)*x;};
    if (!(std::abs(math::gauss_legendre(
                math::gauss_legendre_8,poly,0.,1.,2,"test")-1.L/3)<1.e-14L)
        || !(std::abs(math::roundoff_resolved_integral(poly,0.,1.,"test")-1./3.)<1.e-14)) {
        throw std::runtime_error("Wrong Gauss-Legendre integral");
    }
    {
        // On binary64-only long double, the two rule estimates of this
        // constant differ by more than one spacing at successive refinements.
        constexpr double constant = 0x1.9afe3c69d24d5p+0;
        constexpr double width = 0x1.24114fc4abbf2p+0;
        std::size_t evaluations = 0;
        const double integral = math::roundoff_resolved_integral(
            [&](double) {
                if (++evaluations > 168)
                    throw std::runtime_error("Constant quadrature did not settle promptly");
                return constant;
            }, 0., width, "constant");
        if (!(std::abs(integral / (constant * width) - 1.) < 1.e-15))
            throw std::runtime_error("Wrong integral of a constant");
    }
    bool bad_integrand=false;
    try {
        (void)math::gauss_legendre(math::gauss_legendre_8,
            [](double){return std::numeric_limits<double>::quiet_NaN();},
            0.,1.,1,"test");
    } catch (const std::overflow_error&) { bad_integrand=true; }
    if (!bad_integrand) throw std::runtime_error("Gauss-Legendre accepted nonfinite integrand");

    // A predicate must not require the magnitude of its exact result to fit.
    using Product = math::ExactBinary64ProductTerm;
    const double tiny = std::numeric_limits<double>::denorm_min();
    const std::array<Product, 1> below{{{{tiny, 0.5}, 2}}};
    const std::array<Product, 1> above{{{{0x1p513, 0x1p513}, 2}}};
    const std::array<Product, 2> cancelled{{
        {{0x1p513, 0x1p513}, 2}, {{-0x1p513, 0x1p513}, 2}}};
    if (math::exact_binary64_product_sum_sign(below) != 1
        || math::exact_binary64_product_sum_sign(above) != 1
        || math::exact_binary64_product_sum_sign(cancelled) != 0) {
        throw std::runtime_error("Lost exact product sign");
    }

    // The eight corners of a cell centre get equal shares of a mass, in the
    // deposition unit.
    const std::array<double, 1> centre{.5};
    mesh::CICMassAssignment(geometry, {}, 2.).deposit(centre, centre, centre, {}, 8., mass);
    for (int i : {0, 1, 4, 5, 16, 17, 20, 21}) {
        if (mass[i] != .5) throw std::runtime_error("Wrong CIC corner share");
    }

    // Independent signed-mode sum for two adjacent particles on a 4^3
    // mesh with the pure PM Laplacian and centered gradient. In dyadic
    // homologies the force is 31 pi G m/(80 h^2), or 7 pi G m/(96 h^2)
    // for both particles centered in their respective cells.
    const auto check_force = [](int h_exp, double m, bool centered) {
        const double h = std::scalbn(1., h_exp);
        mesh::MeshGeometry grid(4. * h, 4);
        gravity::PMSolver solver(grid, mesh::PMForceMethod{}, false, {});
        const double offset = centered ? 0.5 : 0.0;
        std::array<double, 2> xs{offset*h, (offset+1.)*h},
            ys{offset*h,offset*h}, zs=ys, fx{}, fy{}, fz{};
        solver.compute_forces_in_place(xs, ys, zs, {}, m, fx, fy, fz, false);
        const double expected = (centered ? 7./96. : 31./80.)
            * std::numbers::pi * cosmology::units::G * std::scalbn(m, -2*h_exp);
        if (!(std::abs(fx[0]/expected-1.) < 2.e-13
                && std::abs(fx[1]/expected+1.) < 2.e-13))
            throw std::runtime_error("PM dyadic force homology failed");
    };
    check_force(0, 1., false);
    check_force(20, 0x1p40, false);
    check_force(-20, 0x1p-40, false);
    check_force(-20, 8., true);

    // A gather is the CIC-weighted sum of the eight nodes around a position,
    // exact here for a field that is linear between the nodes.
    mesh::RealField stencil_field(geometry.real_size());
    for (std::size_t ix = 0; ix < 4; ++ix) {
        for (std::size_t iy = 0; iy < 4; ++iy) {
            for (std::size_t iz = 0; iz < 4; ++iz) {
                stencil_field[geometry.real_index(ix, iy, iz)] =
                    static_cast<double>(ix + 10 * iy + 100 * iz);
            }
        }
    }
    const mesh::CICMassAssignment cic(geometry);
    const std::array<double,1> px{1.25}, py{1.5}, pz{1.75};
    std::array<double,1> gathered{2.};
    cic.interpolate_add(stencil_field,nullptr,px,py,pz,gathered);
    if (gathered[0] != 193.25 || cic.interpolate_mass_weighted_sum(
            stencil_field,nullptr,px,py,pz,{},3.,.5) != 286.875) {
        throw std::runtime_error("Wrong CIC gather");
    }

    // CIC self energy (1/2) m m phi of particles on node 0, and its
    // derivative along a particle direction.
    const auto self = [&](double m, double k, std::size_t n) {
        std::array<double,27> kernel{};
        kernel[13] = k;
        const std::vector<double> zero(n,0.);
        const std::array<std::span<const double>,3> pos{zero,zero,zero};
        return mesh::detail::cic_self_energy_sum(geometry,kernel,pos,{},m);
    };
    if (self(1.25,-2.,1) != -1.5625 || self(2.,16.,8192) != 262144.)
        throw std::runtime_error("Wrong CIC self energy");
    {
        std::array<double,27> kernel{};
        kernel[13] = 16.;
        // At offsets (1/4,1/2,3/4), center-only stencil weight is
        // 25/128 and its x derivative is -5/16 for dx=1 and p_x=1.
        const std::array<double,1> xx{.25}, yy{.5}, zz{.75}, one{1.}, z{};
        const std::array<std::span<const double>,3> offset{xx,yy,zz};
        const std::array<std::span<const double>,3> dir{one,z,z};
        if (mesh::detail::cic_self_energy_sum(geometry,kernel,offset,{},2.) != 6.25
            || mesh::detail::cic_self_energy_sum(geometry,kernel,offset,{},2.,&dir)
                != -10.) {
            throw std::runtime_error("CIC self energy directional derivative failed");
        }
    }
    {
        const double L=4.;
        gravity::PMSolver pm(mesh::MeshGeometry(L,4),{},false,{});
        const std::array<double,1> zero{}, direction{L};
        std::array<double,1> gx{},gy{},gz{};
        // Fourier mode sum: sum_{k != 0} 1/(sin²x+sin²y+sin²z)=1517/30.
        const double unit=-std::numbers::pi*cosmology::units::G
            * (1517./30.)/(32.*L);
        // At node 0 the selected right-cell CIC derivative uses the adjacent
        // potential difference: sum_{k != 0} (1-cos(k_x h))/S = 42.
        // With h=L/4 and p_x=L this gives dU/dx · p = +(21/2) π G m²/L,
        // where S=sum_j sin²(k_j h/2). The two symmetric assignments cancel
        // the factor 1/2 in the self-energy derivative.
        const double unit_direction = (21./2.)*std::numbers::pi*cosmology::units::G/L;
        for (const double m : {1.,1024.,0x1p-20}) {
            pm.compute_forces_in_place(zero,zero,zero,{},m,gx,gy,gz,false);
            const auto d = pm.measure_post_force_energy_diagnostics_in_place(
                zero,zero,zero,{},m,direction,zero,zero);
            const double expected=unit*m*m, expected_direction=unit_direction*m*m;
            if (!(std::abs(d.potential_energy_comoving/expected-1.)<2.e-14
                && std::abs(d.cic_self_energy_comoving/expected-1.)<2.e-14
                && std::abs(d.directional_potential_energy_comoving/expected_direction-1.)<2.e-14
                && std::abs(d.directional_cic_self_energy_comoving/expected_direction-1.)<2.e-14)) {
                throw std::runtime_error("PM self energy violates single-cloud scale identity");
            }
        }
    }

    // K = sum m |p/a|^2 / 2.
    validation::ConservationChecks kinetic(kinetic_config(),1);
    core::ParticleStore moving;
    moving.resize(3);
    moving.set_uniform_mass(1.25);
    std::fill(moving.get_momenta_x().begin(),moving.get_momenta_x().end(),-9./16.);
    std::fill(moving.get_momenta_y().begin(),moving.get_momenta_y().end(),9./32.);
    std::fill(moving.get_momenta_z().begin(),moving.get_momenta_z().end(),9./8.);
    if (kinetic.compute_kinetic_energy(moving,.75)!=3.*945./512.)
        throw std::runtime_error("Wrong kinetic energy");
}
