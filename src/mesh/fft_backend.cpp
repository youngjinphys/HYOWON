#include "hyowon/mesh/fft_backend.hpp"

#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/mesh/fftw_planning_record.hpp"
#include "hyowon/runtime/log_line.hpp"
#include "hyowon/runtime/raw_scratch_buffer.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dlfcn.h>

#ifdef HYOWON_HAS_OPENMP
#include <omp.h>
#endif

namespace hyowon::mesh {
namespace {

// Takes a string that FFTW allocated with malloc.
std::string take_fftw_text(char* text) {
    const std::unique_ptr<char, decltype(&std::free)> owner(text, &std::free);
    if (!owner) throw std::runtime_error("FFTW could not print a plan or its wisdom");
    return owner.get();
}

// The wisdom directory of the environment, or an empty path.
std::filesystem::path wisdom_directory() {
    const std::string name = "HYOWON_FFTW_WISDOM_DIRECTORY";
    const char* configured = std::getenv(name.c_str());
    if (!configured) return {};
    std::filesystem::path directory(configured);
    if (!directory.is_absolute() || !std::filesystem::is_directory(directory)) {
        throw std::invalid_argument(
            name + " must name an existing absolute directory: \"" + configured + "\"");
    }
    return directory;
}

std::optional<std::string> read_wisdom_file(const std::filesystem::path& path) {
    // On a filesystem without a no-replace rename, another process that
    // publishes this file first gives it its name while it is still empty.
    for (int wait = 0; wait < 100; ++wait) {
        if (!std::filesystem::exists(std::filesystem::symlink_status(path))) {
            return std::nullopt;
        }
        std::string bytes = io::read_regular_file(path, "FFTW wisdom file");
        if (!bytes.empty()) return bytes;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    throw std::runtime_error("FFTW wisdom file is empty: " + path.string());
}

} // namespace

std::vector<FftwPlanningRecord>& fftw_planning_records() {
    static std::vector<FftwPlanningRecord> records;
    return records;
}

int prepare_fftw_planner() {
    int threads = 1;
#ifdef HYOWON_HAS_FFTW_THREADS
    // Only the first call of fftw_init_threads has an effect.
    if (fftw_init_threads() == 0) {
        throw std::runtime_error("Failed to initialize FFTW thread support");
    }
#ifdef HYOWON_HAS_OPENMP
    threads = omp_get_max_threads();
#endif
    fftw_plan_with_nthreads(threads);
#endif
    fftw_forget_wisdom();
    return threads;
}

std::string fftw_libraries_sha256() {
    static const std::string digest = [] {
        const auto file_of = [](const void* address) {
            Dl_info image{};
            if (dladdr(address, &image) == 0 || !image.dli_fname) {
                throw std::runtime_error("Cannot find the file of the FFTW library in use");
            }
            return io::sha256_file(
                std::filesystem::canonical(image.dli_fname), "FFTW library");
        };
        std::string digests;
        for (const char* function :
             {"fftw_plan_dft_r2c_3d", "fftw_init_threads", "fftw_mpi_init"}) {
            if (const void* address = dlsym(RTLD_DEFAULT, function)) {
                digests += function + (" " + file_of(address)) + "\n";
            }
        }
        if (digests.empty()) digests = file_of(fftw_version);
        return io::sha256_text(digests);
    }();
    return digest;
}

FFTBackend::FFTBackend(
    const MeshGeometry& geometry,
    config::ScratchMode scratch_mode,
    const std::string& scratch_directory)
    : geometry_(geometry) {
    const auto n_real = static_cast<core::Real>(geometry.grid_size());
    norm_factor_ = 1.0 / (n_real * n_real * n_real);

    std::filesystem::path path = wisdom_directory();
    const unsigned planner_flags = path.empty() ? FFTW_ESTIMATE : FFTW_MEASURE;
    FftwPlanningRecord record;
    record.backend = "serial_fftw";
    record.planner_flags = path.empty() ? "FFTW_ESTIMATE" : "FFTW_MEASURE";
    record.grid_size = geometry.grid_size();
    record.thread_count = prepare_fftw_planner();
    record.fftw_version = fftw_version;
    record.fftw_libraries_sha256 = fftw_libraries_sha256();
    const std::string no_wisdom = take_fftw_text(fftw_export_wisdom_to_string());
    record.planner_configuration = no_wisdom.substr(0, no_wisdom.find('\n'));

    // FFTW needs arrays with the intended alignment when constructing plans.
    // Measured planning can write them.
    runtime::RawScratchBuffer cells(
        geometry.real_size() * sizeof(core::Real), scratch_mode, scratch_directory,
        "fftw_plan_real", true);
    runtime::RawScratchBuffer modes(
        geometry.complex_size() * sizeof(fftw_complex), scratch_mode, scratch_directory,
        "fftw_plan_complex", true);
    const int n = static_cast<int>(geometry.grid_size());
    const auto make_plans = [&](unsigned flags) {
        auto* const x = static_cast<core::Real*>(cells.data());
        auto* const k = static_cast<fftw_complex*>(modes.data());
        forward_.reset(fftw_plan_dft_r2c_3d(n, n, n, x, k, flags));
        inverse_.reset(fftw_plan_dft_c2r_3d(n, n, n, k, x, flags));
        return forward_ && inverse_;
    };

    const auto plan_from_file = [&] {
        const auto wisdom = read_wisdom_file(path);
        if (!wisdom) return false;
        fftw_forget_wisdom();
        if (!fftw_import_wisdom_from_string(wisdom->c_str())
            || !make_plans(FFTW_MEASURE | FFTW_WISDOM_ONLY)) {
            throw std::runtime_error(
                "FFTW does not accept this wisdom file for its transforms: " + path.string());
        }
        record.wisdom_sha256 = io::sha256_text(*wisdom);
        record.wisdom_publication_outcome = "imported_existing";
        return true;
    };
    if (!path.empty()) {
        path /= "fftw_wisdom_"
            + io::sha256_text(record.fftw_libraries_sha256 + "\n"
                              + record.planner_configuration + "\n" + record.planner_flags)
            + "_" + std::to_string(n) + "_" + std::to_string(record.thread_count) + ".bin";
        record.wisdom_path = path.string();
    }
    if (path.empty() || !plan_from_file()) {
        if (!make_plans(planner_flags)) {
            throw std::runtime_error(
                "FFTW cannot plan the transforms of a mesh of " + std::to_string(n) + "^3 cells");
        }
        if (!path.empty()) {
            const std::string wisdom = take_fftw_text(fftw_export_wisdom_to_string());
            try {
                io::publish_text(path, wisdom, "FFTW wisdom");
                record.wisdom_sha256 = io::sha256_text(wisdom);
                record.wisdom_publication_outcome = "created";
            } catch (const io::PublicationCollision&) {
                // Another process measured the same transforms and published
                // first. Later processes read its file, so use its plans.
                if (!plan_from_file()) throw;
                record.wisdom_publication_outcome =
                    "existing_won_race_replanned_from_winner";
            }
        }
    }
    record.plan_representation_sha256 = io::sha256_text(
        take_fftw_text(fftw_sprint_plan(forward_.get())) + "\n"
        + take_fftw_text(fftw_sprint_plan(inverse_.get())));

    runtime::log_line(
        "[fftw] mesh=", n, " threads=", record.thread_count,
#ifndef HYOWON_HAS_FFTW_THREADS
        " (this build has no threaded FFTW)",
#endif
        " planner_flags=", record.planner_flags,
        " planning_scratch_mode=", config::scratch_mode_name(scratch_mode),
        " wisdom=", record.wisdom_publication_outcome,
        path.empty() ? "" : " ", record.wisdom_path);
    fftw_planning_records().push_back(std::move(record));
}

void FFTBackend::forward(std::span<core::Real> in, ComplexField& out) const {
    fftw_execute_dft_r2c(forward_.get(), in.data(), fftw_modes(out));
}

void FFTBackend::inverse(ComplexField& in, std::span<core::Real> out) const {
    fftw_execute_dft_c2r(inverse_.get(), fftw_modes(in), out.data());
#ifdef HYOWON_HAS_OPENMP
    #pragma omp parallel for schedule(static) if(out.size() >= 32768)
#endif
    for (std::size_t index = 0; index < out.size(); ++index) {
        out[index] *= norm_factor_;
    }
}

} // namespace hyowon::mesh
