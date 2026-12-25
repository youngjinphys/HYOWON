#include "hyowon/io/runtime_provenance.hpp"

#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/json_escape.hpp"

#include <locale>
#include <sstream>
#include <string>

namespace hyowon::io {
namespace {

std::string execution_provenance_json(const runtime::RuntimeContext& context) {
    const auto& topology = context.topology();
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "{\n"
        << "  \"product_kind\": \"execution_provenance\",\n"
        << "  \"mpi_active\": "
        << (context.mpi_active() ? "true" : "false") << ",\n"
        << "  \"rank_count\": " << topology.rank_count << ",\n"
        << "  \"shared_memory_domain_count\": "
        << topology.shared_memory_domain_count << ",\n"
        << "  \"local_size_min\": " << topology.local_size_min << ",\n"
        << "  \"local_size_max\": " << topology.local_size_max << ",\n"
        << "  \"effective_threads_min\": "
        << topology.effective_threads_min << ",\n"
        << "  \"effective_threads_max\": "
        << topology.effective_threads_max << ",\n"
        << "  \"visible_cpu_count_min\": "
        << topology.visible_cpu_count_min << ",\n"
        << "  \"visible_cpu_count_max\": "
        << topology.visible_cpu_count_max << ",\n"
        << "  \"automatic_thread_ceiling_min\": "
        << topology.automatic_thread_ceiling_min << ",\n"
        << "  \"automatic_thread_ceiling_max\": "
        << topology.automatic_thread_ceiling_max << ",\n"
        << "  \"shared_unbound_affinity_rank_count\": "
        << topology.shared_unbound_affinity_rank_count << ",\n"
        << "  \"mpi_library_version\": ";
    if (context.mpi_active()) {
        out << '"' << json_escape(topology.mpi_library_version) << '"';
    } else {
        out << "null";
    }
    out << ",\n  \"mpi_library_version_uniform_across_ranks\": "
        << (topology.mpi_library_version_uniform ? "true" : "false") << "\n}\n";
    return out.str();
}

} // namespace

void write_execution_provenance(
    const std::filesystem::path& diagnostics_directory,
    const runtime::RuntimeContext& context) {
    const auto path = diagnostics_directory / "execution_provenance.json";
    publish_text(
        path,
        execution_provenance_json(context),
        "execution provenance");
}

} // namespace hyowon::io
