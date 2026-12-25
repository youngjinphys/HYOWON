#include "hyowon/analysis/analysis_request.hpp"
#include "hyowon/analysis/bispectrum.hpp"
#include "hyowon/analysis/filament_statistics.hpp"
#include "hyowon/analysis/fourier_density_field.hpp"
#include "hyowon/analysis/field_cross_correlation.hpp"
#include "hyowon/mesh/fft_backend.hpp"
#include "hyowon/analysis/matter_power_spectrum.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <cmath>
#include <complex>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
// Logarithmic shells between the fundamental wavenumber and `ratio` times it.
void check_shells(const auto& bins, double box, double ratio) {
    const double fundamental = 2 * std::numbers::pi / box;
    const auto edge = [&](std::size_t i) {
        return fundamental * std::pow(ratio, static_cast<double>(i) / bins.size());
    };
    for (std::size_t i = 0; i < bins.size(); ++i) {
        if (!(std::abs(bins[i].k_low / edge(i) - 1) < 1e-14
              && std::abs(bins[i].k_high / edge(i + 1) - 1) < 1e-14)) {
            throw std::runtime_error("Incorrect edges of a logarithmic shell");
        }
    }
}

// Whether an analysis with --field-mesh 150 accepts this limit and cross mesh.
bool cross_mesh_is_accepted(const char* fraction, const char* cross_mesh) {
    const std::vector<std::string> arguments{
        "hyowon_analyze", "a.hdf5", "--output-directory", "out", "--field-mesh", "150",
        "--bins", "4", "--field-interlacing", "single-grid", "--field-shot-noise", "raw",
        "--field-max-k-fraction-nyquist", fraction, "--skip-halos",
        "--cross-snapshot", "b.hdf5", "--cross-mesh", cross_mesh};
    try {
        (void)hyowon::analysis::parse_analysis_request(arguments);
        return true;
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()).find("--cross-mesh cannot represent") == std::string::npos)
            throw;
        return false;
    }
}

// Whether an analysis with these --standard-so parameters is accepted.
bool standard_so_is_accepted(const char* fof_min_particles, const char* neighbors) {
    const std::vector<std::string> arguments{
        "hyowon_analyze", "a.hdf5", "--output-directory", "out", "--field-mesh", "8",
        "--bins", "4", "--field-interlacing", "single-grid", "--field-shot-noise", "raw",
        "--field-max-k-fraction-nyquist", "1", "--fof-linking-length-b", "0.2",
        "--fof-min-particles", fof_min_particles, "--standard-so",
        "--peak-density-k-neighbors", neighbors, "--deblended-min-particles", "4",
        "--peak-saddle-merge-ratio", "0.5", "--shape-tensor", "standard",
        "--shape-max-iterations", "1", "--shape-convergence-tolerance", "0.1"};
    try {
        (void)hyowon::analysis::parse_analysis_request(arguments);
        return true;
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// The equilateral bispectrum against its definition. Its modes come from the
// Fourier sum over the CIC weights of the particles, its averages from a list
// of all ordered triads n1 + n2 + n3 = 0 with the three modes in one shell:
//   B_raw = V^2 <d1 d2 d3>, k_mean = <k1>,
//   B_corrected = V^2 <d1 d2 d3 / (W1 W2 W3)>
//                 - P_shot <P1 + P2 + P3> - P_shot^2,
// where W is the CIC window, the product of sinc^2(pi n / mesh) over the axes,
// P_shot = V / N_particles, and P is the power less P_shot times the sum of
// W^2 over all alias images, divided by W^2.
void check_bispectrum(int mesh, double fraction, int shells) {
    using Wide = long double;
    using Z = std::complex<Wide>;
    constexpr Wide pi = std::numbers::pi_v<Wide>;
    constexpr double box = 7.0;
    constexpr int count = 40;

    hyowon::core::ParticleStore particles;
    particles.resize(count);
    particles.set_uniform_mass(2.5);
    for (int i = 0; i < count; ++i) {
        particles.get_positions_x()[i] = box * std::fmod(0.1 + 0.7548776662 * i * i, 1.0);
        particles.get_positions_y()[i] = box * std::fmod(0.2 + 0.5698402910 * i * i, 1.0);
        particles.get_positions_z()[i] = box * std::fmod(0.3 + 0.4301597090 * i, 1.0);
        particles.get_ids()[i] = i;
    }

    const auto sinc = [](Wide x) { return x == 0.0L ? 1.0L : std::sin(x) / x; };
    const auto axis_window = [&](int n) { return std::pow(sinc(pi * n / mesh), 2); };
    const auto axis_factor = [&](double position, int n) {
        const Wide scaled = static_cast<Wide>(position) / box * mesh;
        const Wide node = std::floor(scaled);
        return (1.0L - (scaled - node)) * std::polar(1.0L, -2.0L * pi * n * node / mesh)
            + (scaled - node) * std::polar(1.0L, -2.0L * pi * n * (node + 1.0L) / mesh);
    };

    struct Mode {
        int shell;
        Wide radius, power;
        Z raw, deconvolved;
    };
    const Wide volume = std::pow(static_cast<Wide>(box), 3);
    const Wide shot = volume / count;
    const Wide limit = static_cast<Wide>(fraction) * mesh / 2;
    const int top = static_cast<int>(limit);
    // The squared windows of the images n + image * mesh of an axis mode n.
    std::vector<Wide> axis_noise(top + 1);
    for (int n = 0; n <= top; ++n)
        for (int image = -10000; image <= 10000; ++image)
            axis_noise[n] += std::pow(axis_window(n + image * mesh), 2);
    std::map<std::array<int, 3>, Mode> modes;
    for (int x = -top; x <= top; ++x) for (int y = -top; y <= top; ++y)
        for (int z = -top; z <= top; ++z) {
            const Wide radius = std::sqrt(static_cast<Wide>(x * x + y * y + z * z));
            if (radius == 0.0L || radius > limit) continue;
            Z raw{};
            for (int i = 0; i < count; ++i)
                raw += axis_factor(particles.get_positions_x()[i], x)
                    * axis_factor(particles.get_positions_y()[i], y)
                    * axis_factor(particles.get_positions_z()[i], z)
                    / static_cast<Wide>(count);
            const Wide window = axis_window(x) * axis_window(y) * axis_window(z);
            const Wide noise = shot * axis_noise[std::abs(x)] * axis_noise[std::abs(y)]
                * axis_noise[std::abs(z)];
            modes[{x, y, z}] = {
                static_cast<int>(shells * std::log(radius) / std::log(limit)), radius,
                (volume * std::norm(raw) - noise) / (window * window), raw, raw / window};
        }

    const auto bins = hyowon::analysis::compute_equilateral_bispectrum(
        box, mesh, particles, {shells, fraction});
    for (int shell = 0; shell < shells; ++shell) {
        Wide triads = 0.0L, radius = 0.0L, power = 0.0L;
        Wide raw = 0.0L, raw_size = 0.0L, deconvolved = 0.0L, size = 0.0L;
        for (const auto& [na, a] : modes) for (const auto& [nb, b] : modes) {
            if (a.shell != shell || b.shell != shell) continue;
            const auto third = modes.find({-na[0] - nb[0], -na[1] - nb[1], -na[2] - nb[2]});
            if (third == modes.end() || third->second.shell != shell) continue;
            const Mode& c = third->second;
            const Z raw_product = a.raw * b.raw * c.raw;
            const Z product = a.deconvolved * b.deconvolved * c.deconvolved;
            triads += 1.0L;
            radius += a.radius;
            power += a.power + b.power + c.power;
            raw += raw_product.real();
            raw_size += std::abs(raw_product);
            deconvolved += product.real();
            size += std::abs(product);
        }
        const auto& bin = bins.at(shell);
        bool correct;
        if (triads == 0.0L) {
            // No mode or no closed triad: the shell stays zero.
            correct = bin.closed_triad_count_estimate == 0.0 && bin.k_mean == 0.0
                && bin.B_raw == 0.0 && bin.B_corrected == 0.0;
        } else {
            // The triads cancel, so the tolerance follows their absolute sum.
            const auto near = [](double value, Wide expected, Wide scale) {
                return std::abs(value - expected) <= 1e-12L * scale;
            };
            const Wide square = volume * volume / triads;
            const Wide k_mean = 2.0L * pi / box * radius / triads;
            const Wide noise = shot * power / triads + shot * shot;
            correct = near(bin.closed_triad_count_estimate, triads, triads)
                && near(bin.k_mean, k_mean, k_mean)
                && near(bin.B_raw, square * raw, square * raw_size)
                && near(bin.B_corrected, square * deconvolved - noise,
                        square * size + std::abs(noise));
        }
        if (!correct) {
            throw std::runtime_error("Bispectrum shell " + std::to_string(shell) + " of "
                + std::to_string(shells) + " on mesh " + std::to_string(mesh)
                + " differs from the sum over its closed triads");
        }
    }
}

} // namespace

int main() {
    using namespace hyowon;
    try {
        // The binary64 product 0.56 * 150 is 84.00000000000001.
        if (!cross_mesh_is_accepted("0.56", "84") || cross_mesh_is_accepted("0.56", "83")
            || cross_mesh_is_accepted("0.5600001", "84")) {
            throw std::runtime_error("Incorrect limit of --cross-mesh");
        }

        // Counts may carry a plus sign. Every FoF candidate must be larger than
        // the number of neighbors of its density peaks.
        if (!standard_so_is_accepted("+17", "16") || standard_so_is_accepted("16", "16")) {
            throw std::runtime_error("Incorrect relation of the FoF and neighbor counts");
        }
        for (const char* count : {"+-17", " 17", "17 ", "0", "-17", "1e3", "++17", "+",
                                  "99999999999999999999"}) {
            if (standard_so_is_accepted(count, "16"))
                throw std::runtime_error(std::string("Accepted the count ") + count);
        }

        // One wide shell, whose triads include squeezed and collinear ones;
        // narrow shells, of which some hold no mode or close no triad; and an
        // odd mesh.
        check_bispectrum(12, 0.65, 1);
        check_bispectrum(12, 0.65, 8);
        check_bispectrum(9, 0.6, 2);

        // Six axial fundamental modes. With positive dyadic node masses,
        // the total per node is 2 + ax*cos(x) + ay*cos(y) + az*cos(z).
        // The normalized nonzero axial Fourier coefficient is alpha/4.
        // Large signed contributions cancel, leaving a small positive term.
        {
            const auto make_field = [](double ax, double ay, double az) {
                core::ParticleStore particles;
                particles.resize(192);
                constexpr std::array<double,4> c{1.,0.,-1.,0.};
                std::size_t i = 0;
                for (int x=0; x<4; ++x) for (int y=0; y<4; ++y)
                    for (int z=0; z<4; ++z) {
                        const double m = .5 + ax*c[x] + ay*c[y] + az*c[z];
                        for (double mass : {1.,.5,m}) {
                            particles.get_positions_x()[i] = x;
                            particles.get_positions_y()[i] = y;
                            particles.get_positions_z()[i] = z;
                            particles.get_masses()[i] = mass;
                            particles.get_ids()[i] = i;
                            ++i;
                        }
                    }
                return particles;
            };
            constexpr double tiny = 0x1p-40;
            const double window = 8. / (std::numbers::pi * std::numbers::pi);
            const double expected_cross = 4. * tiny * tiny / (3. * window * window);
            const double expected_delta = tiny * tiny / (.125*.125 + .25*.25);
            const analysis::FieldComparisonOptions options{1,false,1.125};
            auto a = make_field(.125,.125,tiny);
            auto b = make_field(-.125,.125,tiny);
            const auto cross = analysis::compare_fields(4.,4,std::move(a),b,options);
            const auto& cb = cross.bins.at(0);
            const double expected_r = tiny*tiny / (2.*.125*.125 + tiny*tiny);
            if (cb.mode_count != 6 || !cb.correlation_defined
                || !(std::abs(cb.p_cross/expected_cross - 1.) < 1.e-12
                     && std::abs(cb.r/expected_r - 1.) < 1.e-12)) {
                throw std::runtime_error("Lost signed cross-power shell contribution");
            }
            check_shells(analysis::compare_fields(
                4.,4,make_field(.125,.125,tiny),b,{3,false,2.}).bins, 4., 2.);
            a = make_field(.125,.25,0.);
            b = make_field(.25,.125,tiny);
            const auto difference = analysis::compare_fields(4.,4,std::move(a),b,options);
            const auto& db = difference.bins.at(0);
            if (db.mode_count != 6 || !db.relative_metrics_defined
                || !(std::abs(db.delta_p_fraction/expected_delta - 1.) < 1.e-12)) {
                throw std::runtime_error("Lost signed power-difference shell contribution");
            }

            // A field compared with itself, in the smallest and largest boxes.
            for (double L : {0x1p-29, 0x1p29}) {
                core::ParticleStore point;
                point.resize(1);
                point.set_uniform_mass(1.);
                auto copy = point;
                const auto self = analysis::compare_fields(L,4,std::move(copy),point,options);
                const auto& bin = self.bins.at(0);
                const double expected_power = (L/window) * (L/window) * L;
                if (bin.mode_count != 6 || !bin.correlation_defined
                    || !bin.relative_metrics_defined
                    || !(std::abs(bin.p_a/expected_power - 1.) < 1.e-12
                         && std::abs(bin.r - 1.) < 1.e-12
                         && std::abs(bin.transfer_amplitude_ratio - 1.) < 1.e-12)
                    || bin.e_delta != 0. || bin.delta_p_fraction != 0.
                    || self.residual_rms != 0.) {
                    throw std::runtime_error("Incorrect scale-invariant self comparison");
                }
            }
        }

        // Mesh 24 has 7149 integer vectors with 0 < |n| <= 12. The shell of a
        // mode must not depend on the box through rounding of 2 pi n / L.
        for (const double box : {64.0, 100.0}) {
            core::ParticleStore particles;
            particles.resize(2);
            particles.get_positions_x()[1] = 0.3 * box;
            particles.get_ids()[1] = 1;
            particles.set_uniform_mass(1.0);
            analysis::PowerSpectrumOptions options;
            options.num_bins = 1;
            options.subtract_shot_noise = false;
            options.interlaced = false;
            options.max_k_fraction_nyquist = 1.0;
            const auto bins = analysis::compute_pk(box, 24, particles, options);
            if (bins.at(0).mode_count != 7149) {
                std::fprintf(stderr, "box %g: %zu modes\n", box, bins[0].mode_count);
                return 1;
            }
        }
        // At an axial Nyquist index, the two CIC grids give real
        // A=1-2u and B=2*min(u,1-u), with the interlacing phase -i.
        // Composite Simpson integrates each piecewise quadratic squared
        // amplitude exactly. The complex estimator has mean norm²=1/6.
        {
            const mesh::MeshGeometry g(4.,4);
            mesh::FFTBackend fft(g);
            core::ParticleStore point;
            point.resize(1);
            point.set_uniform_mass(1.);
            analysis::PowerSpectrumOptions options;
            options.num_bins=5;
            options.interlaced=true;
            options.subtract_shot_noise=true;
            options.max_k_fraction_nyquist=1.;
            constexpr std::array<double,5> weights{1.,4.,2.,4.,1.};
            double raw_mean=0.,corrected_mean=0.;
            for (std::size_t i=0; i<weights.size();++i) {
                const double u=static_cast<double>(i)/4.;
                point.get_positions_x()[0]=u;
                point.get_positions_y()[0]=u;
                point.get_positions_z()[0]=u;
                const auto field=analysis::FourierDensityBuilder::build(point,true,fft);
                const std::complex<double> expected{.5*(1.-2.*u),-std::min(u,1.-u)};
                for (const auto& axis : {std::array<std::size_t,3>{2,0,0},
                                        std::array<std::size_t,3>{0,2,0},
                                        std::array<std::size_t,3>{0,0,2}}) {
                    if (!(std::abs(field.modes[g.complex_index(axis[0],axis[1],axis[2])]
                            - expected) < 2.e-14)) {
                        throw std::runtime_error("Incorrect interlaced axial Nyquist phase");
                    }
                }
                const auto bins=analysis::compute_pk(4.,4,point,options);
                check_shells(bins, 4., 2.);
                const auto& top=bins.back();
                if (top.mode_count!=3
                    || !(std::abs(top.p_raw/64.-std::norm(expected)) < 2.e-14)) {
                    throw std::runtime_error("Incorrect axial Nyquist shell count or power");
                }
                raw_mean+=weights[i]*top.p_raw/(12.*64.);
                corrected_mean+=weights[i]*top.p_corrected/(12.*64.);
            }
            if (!(std::abs(raw_mean-1./6.)<2.e-14
                && std::abs(corrected_mean)<2.e-12)) {
                throw std::runtime_error("Incorrect interlaced axial shot-noise expectation");
            }
            options.max_k_fraction_nyquist=.9;
            std::size_t count=0;
            for (const auto& bin:analysis::compute_pk(4.,4,point,options))
                count+=bin.mode_count;
            if (count!=26) throw std::runtime_error("Unexpected sub-Nyquist mode count");
        }

        // A quarter-cell point has an independent, signed CIC DFT. The
        // shifted grid has conjugate amplitudes; the positive Nyquist
        // phase is not generally real. Check all stored modes at two scales.
        for (double L : {4., 0x1p-29}) {
            mesh::MeshGeometry g(L, 4);
            mesh::FFTBackend fft(g);
            core::ParticleStore point;
            point.resize(1);
            point.get_positions_x()[0] = L/16;
            point.get_positions_y()[0] = L/16;
            point.get_positions_z()[0] = L/16;
            point.set_uniform_mass(1.);
            const auto field = analysis::FourierDensityBuilder::build(point, true, fft);
            using Z = std::complex<long double>;
            for (int ix=0; ix<4; ++ix) for (int iy=0; iy<4; ++iy)
                for (int iz=0; iz<3; ++iz) {
                    const int nx = ix <= 2 ? ix : ix-4;
                    const int ny = iy <= 2 ? iy : iy-4;
                    const auto factor = [](int n) {
                        return (Z(3.,0.) + std::polar(1.L,
                            -std::numbers::pi_v<long double>*n/2.L))/4.L;
                    };
                    const Z a = factor(nx)*factor(ny)*factor(iz);
                    const Z phase = std::polar(1.L,
                        -std::numbers::pi_v<long double>*(nx+ny+iz)/4.L);
                    const Z expected = (nx || ny || iz)
                        ? (a+phase*std::conj(a))/2.L : Z{};
                    const auto actual = field.modes[g.complex_index(ix,iy,iz)];
                    if (!(std::abs(Z(actual.real(),actual.imag())-expected) < 2e-14L))
                        throw std::runtime_error("Incorrect signed interlaced Fourier mode");
                }

            core::ParticleStore checker;
            checker.resize(64);
            auto slot = 0U;
            for (int x=0; x<4; ++x) for (int y=0; y<4; ++y)
                for (int z=0; z<4; ++z, ++slot) {
                    checker.get_positions_x()[slot] = x*(L/4);
                    checker.get_positions_y()[slot] = y*(L/4);
                    checker.get_positions_z()[slot] = z*(L/4);
                    checker.get_masses()[slot] = (x+y+z)%2 ? .5 : 1.5;
                }
            analysis::TidalWebOptions check;
            check.mesh_size=4;
            for (bool smooth : {false,true}) {
                check.gaussian_smoothing_radius = smooth ? L/4 : 0.;
                check.lambda_threshold = smooth ? 1e-8 : .1;
                auto web = analysis::classify_tidal_web(L, checker, check);
                if (web.void_volume_fraction != .5 || web.node_volume_fraction != .5)
                    throw std::runtime_error("T-web failed scale-invariant Gaussian classification");
            }
            // For R=h the positive diagonal eigenvalue is
            // exp(-3*pi*pi/2)/6, about 6.20e-8. A threshold above
            // this must classify every cell as void, unlike R=0.
            check.lambda_threshold = 1e-7;
            const auto smoothed = analysis::classify_tidal_web(L, checker, check);
            if (smoothed.void_volume_fraction != 1.0)
                throw std::runtime_error("T-web Gaussian smoothing was not resolved");
        }
        // The signed interlaced phase on an odd mesh.
        {
            mesh::MeshGeometry g(3.,3);
            mesh::FFTBackend fft(g);
            core::ParticleStore point;
            point.resize(1);
            point.set_uniform_mass(1.);
            const auto f = analysis::FourierDensityBuilder::build(point,true,fft);
            if (!(std::abs(f.modes[g.complex_index(1,0,0)]
                    - std::complex<double>(.75,0.)) < 2e-14))
                throw std::runtime_error("Incorrect odd-grid signed phase");
        }

        // The density pattern 3,3,1,1 along (1,1,1) has an exact rank-one
        // represented tensor on a 4-cell mesh. Negative cells have two zero
        // eigenvalues, neither of which is above threshold zero.
        core::ParticleStore rank_one;
        rank_one.resize(128);
        std::size_t index = 0;
        for (int x = 0; x < 4; ++x) for (int y = 0; y < 4; ++y)
            for (int z = 0; z < 4; ++z) {
                const int count = (x + y + z) % 4 < 2 ? 3 : 1;
                for (int i = 0; i < count; ++i) {
                    rank_one.get_positions_x()[index] = x;
                    rank_one.get_positions_y()[index] = y;
                    rank_one.get_positions_z()[index] = z;
                    rank_one.get_ids()[index] = index;
                    ++index;
                }
            }
        rank_one.set_uniform_mass(1.0);
        analysis::TidalWebOptions rank_options;
        rank_options.mesh_size = 4;
        rank_options.lambda_threshold = 0.0;
        const auto rank_web = analysis::classify_tidal_web(4.0, rank_one, rank_options);
        if (rank_web.void_volume_fraction != 0.5
            || rank_web.sheet_volume_fraction != 0.5
            || rank_web.filament_volume_fraction != 0.0
            || rank_web.node_volume_fraction != 0.0) {
            std::fprintf(stderr, "T-web counted an exact null eigenvalue\n");
            return 1;
        }

        // Cells by the number of T-web eigenvalues above the threshold, for a
        // density of 0 or 1 particle per cell. A square wave along (1,1,1) has
        // tensors with all entries equal and one non-zero eigenvalue, +1 or -1.
        // The counts of the irregular field come from an independent
        // calculation in which no eigenvalue is closer to 0.2 than 5e-4.
        const auto check_web = [](
            const char* name, auto occupied, core::Real threshold,
            const std::array<int, 4>& expected) {
            core::ParticleStore particles;
            particles.resize(512);
            std::size_t count = 0;
            for (int cell = 0; cell < 512; ++cell) {
                const int x = cell / 64;
                const int y = cell / 8 % 8;
                const int z = cell % 8;
                if (!occupied(x, y, z)) continue;
                particles.get_positions_x()[count] = x;
                particles.get_positions_y()[count] = y;
                particles.get_positions_z()[count] = z;
                particles.get_ids()[count] = count;
                ++count;
            }
            particles.resize(count);
            particles.set_uniform_mass(1.0);
            analysis::TidalWebOptions options;
            options.mesh_size = 8;
            options.gaussian_smoothing_radius = 0.0;
            options.lambda_threshold = threshold;
            const auto web = analysis::classify_tidal_web(8.0, particles, options);
            const std::array<core::Real, 4> cells{
                512 * web.void_volume_fraction, 512 * web.sheet_volume_fraction,
                512 * web.filament_volume_fraction, 512 * web.node_volume_fraction};
            for (std::size_t i = 0; i < 4; ++i) {
                if (cells[i] == expected[i]) continue;
                std::fprintf(stderr, "T-web of the %s: %g cells with %zu eigenvalues\n",
                             name, cells[i], i);
                return false;
            }
            return true;
        };
        if (!check_web(
                "square wave", [](int x, int y, int z) { return (x + y + z) % 8 < 4; },
                0.9, {256, 256, 0, 0})
            || !check_web(
                "irregular field", [](int x, int y, int z) {
                    return (3 * x * x + 5 * y + z * z * z + 7 * x * y + 3 * y * z) % 11 < 4;
                }, 0.2, {129, 187, 186, 10})) {
            return 1;
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
