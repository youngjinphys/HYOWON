#include "hyowon/analysis/halo_membership_catalog.hpp"

#include "hyowon/halo/density_peak_deblender.hpp"
#include "hyowon/halo/standard_so_evaluator.hpp"
#include "hyowon/io/durable_publication.hpp"
#include "hyowon/io/hdf5_objects.hpp"
#include "hyowon/io/output_schema.hpp"

#include <hdf5.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hyowon::analysis {
namespace {

namespace schema = io::schema;

using Text = std::initializer_list<std::pair<std::string, std::string>>;

void write_text(hid_t location, Text attributes) {
    for (const auto& [name, value] : attributes) io::write_attr(location, name, value);
}

// A one-dimensional dataset that grows as rows are added, buffered up to one chunk.
template <typename T>
class Column {
public:
    Column(hid_t group, std::string name, hsize_t chunk_rows, const std::string& unit)
        : name_(std::move(name)), chunk_rows_(chunk_rows) {
        const std::string context = "create dataset " + name_;
        const hsize_t rows = 0;
        const hsize_t maximum_rows = H5S_UNLIMITED;
        const auto space = io::H5SpaceHandle::checked(
            H5Screate_simple(1, &rows, &maximum_rows), context);
        const auto properties = io::untimed_creation_properties(H5P_DATASET_CREATE);
        io::check_hdf5(H5Pset_chunk(properties.get(), 1, &chunk_rows), context);
        dataset_ = io::H5DatasetHandle::checked(
            H5Dcreate2(
                group, name_.c_str(), io::little_endian_type<T>().get(), space.get(),
                H5P_DEFAULT, properties.get(), H5P_DEFAULT),
            context);
        io::write_attr(dataset_.get(), schema::ATTR_UNIT, unit);
        buffer_.reserve(chunk_rows);
    }

    std::uint64_t size() const noexcept { return written_ + buffer_.size(); }

    void push_back(T value) { append({&value, 1}); }

    void append(std::span<const T> values) {
        if (buffer_.size() + values.size() > chunk_rows_) flush();
        if (values.size() > chunk_rows_) {
            write(values);
        } else {
            buffer_.insert(buffer_.end(), values.begin(), values.end());
        }
    }

    void flush() {
        write(buffer_);
        buffer_.clear();
    }

private:
    void write(std::span<const T> values) {
        if (values.empty()) return;
        const hsize_t rows = written_ + values.size();
        io::check_hdf5(H5Dset_extent(dataset_.get(), &rows), "extend dataset " + name_);
        io::write_rows(dataset_, name_, written_, values.size(), values.data());
        written_ = rows;
    }

    std::string name_;
    hsize_t chunk_rows_;
    io::H5DatasetHandle dataset_;
    std::vector<T> buffer_;
    std::uint64_t written_{0};
};

class MembershipTable {
public:
    // so_request is null for the deblended basins.
    MembershipTable(
        hid_t parent,
        const std::string& name,
        const std::string& view,
        const halo::SOMassRequest* so_request)
        : group_(io::create_group(parent, name)),
          candidate_ids_(column("CandidateIDs", schema::UNIT_DIMENSIONLESS)),
          seed_ids_(column("DeblendedSeedIDs", schema::UNIT_DIMENSIONLESS)),
          peak_ids_(column("PeakParticleIDs", schema::VAL_PARTICLE_ID_DATASET_UNIT)),
          offsets_(column("GroupOffsets", schema::UNIT_DIMENSIONLESS)),
          sizes_(column("GroupSizes", schema::UNIT_PARTICLES)),
          member_ids_(
              group_.get(), "MemberParticleIDs", 131072, schema::VAL_PARTICLE_ID_DATASET_UNIT) {
        write_text(group_.get(), {
            {"MembershipView", view},
            {"OffsetConvention", "zero_based_index_into_this_group_MemberParticleIDs"},
            {"MemberOrdering", "ascending_stable_particle_id_within_each_membership"}});
        if (so_request == nullptr) return;
        available_.emplace(
            group_.get(), "Available", metadata_chunk_rows, schema::UNIT_DIMENSIONLESS);
        const auto& threshold = so_request->fixed_overdensity_threshold;
        write_text(group_.get(), {
            {schema::ATTR_MASS_DEFINITION, std::string(so_request->name)},
            {"ReferenceDensityKind", std::string(
                halo::so_reference_density_name(so_request->reference_density_kind))},
            {"OverdensityThresholdConvention", threshold
                ? "fixed_multiple_of_reference_density"
                : "bryan_norman_1998_flat_lambda_cdm_relative_to_critical"},
            {"UnavailableConvention", "Available=0,GroupSize=0,no_member_particle_ids"}});
        if (threshold) io::write_attr(group_.get(), "FixedOverdensityThreshold", *threshold);
    }

    void append(
        std::uint64_t candidate_id,
        std::uint64_t seed_id,
        core::ParticleId peak_id,
        std::span<const core::ParticleId> members) {
        candidate_ids_.push_back(candidate_id);
        seed_ids_.push_back(seed_id);
        peak_ids_.push_back(peak_id);
        offsets_.push_back(member_ids_.size());
        sizes_.push_back(members.size());
        if (available_) available_->push_back(members.empty() ? 0 : 1);
        member_ids_.append(members);
    }

    void finalize() {
        for (auto* values : {&candidate_ids_, &seed_ids_, &peak_ids_, &offsets_, &sizes_,
                             &member_ids_}) {
            values->flush();
        }
        if (available_) available_->flush();
        io::write_attr(group_.get(), "MembershipCount", record_count());
        io::write_attr(group_.get(), "MemberParticleIDCount", member_count());
    }

    std::uint64_t record_count() const noexcept { return candidate_ids_.size(); }
    std::uint64_t member_count() const noexcept { return member_ids_.size(); }

private:
    static_assert(std::is_same_v<core::ParticleId, std::uint64_t>);
    static constexpr hsize_t metadata_chunk_rows = 4096;

    Column<std::uint64_t> column(const char* name, const std::string& unit) const {
        return {group_.get(), name, metadata_chunk_rows, unit};
    }

    io::H5GroupHandle group_;
    Column<std::uint64_t> candidate_ids_;
    Column<std::uint64_t> seed_ids_;
    Column<std::uint64_t> peak_ids_;
    Column<std::uint64_t> offsets_;
    Column<std::uint64_t> sizes_;
    Column<std::uint64_t> member_ids_;
    std::optional<Column<std::uint8_t>> available_;
};

} // namespace

struct HaloMembershipCatalogWriter::Impl {
    io::DurablePublication publication;
    io::H5FileHandle file;
    // The deblended basins, then one table per halo::standard_so_mass_requests.
    std::vector<MembershipTable> tables;
};

HaloMembershipCatalogWriter::HaloMembershipCatalogWriter(
    const std::filesystem::path& path,
    const AnalysisRequest& request,
    const io::SnapshotDescriptor& snapshot)
    : impl_(new Impl{
          .publication{
              path, "halo membership analysis catalog",
              io::ExistingOutput::Refuse},
          .file{}, .tables{}}) {
    impl_->file = io::create_hdf5_file(
        impl_->publication.staging_path(), "create halo membership analysis catalog");
    const hid_t file = impl_->file.get();
    write_text(file, {
        {"ProductKind", "analysis_halo_membership_views"},
        {"SourceSnapshot", request.snapshot_path},
        {"SourceNativeSnapshotObjectSHA256", snapshot.native_snapshot_object_sha256},
        {schema::ATTR_PRODUCT_LINEAGE, "derived_analysis"},
        {schema::ATTR_TRACER_SPECIES, std::string(schema::VAL_PARTICLE_SPECIES)},
        {"TracerInterpretation", std::string(schema::VAL_PARTICLE_INTERPRETATION)},
        {"MassNormalization", std::string(schema::VAL_PARTICLE_MASS_NORMALIZATION)},
        {"BaryonsSeparatelyEvolved", std::string(schema::VAL_BARYONS_SEPARATELY_EVOLVED)},
        {"DeblendedMembershipSelection",
         "retained_density_peak_basins_before_named_so_minimum_particle_cut"},
        {"NamedSOSeedSelection", "deblended_hosts_meeting_DeblendedMinParticles"},
        {"FoFCandidateMembershipProduct",
         schema::FILE_FOF_CANDIDATE_ALL + ":" + schema::GROUP_FOF_MEMBERSHIP},
        {"DensityPeakPropertiesProduct", "analysis_density_peaks_all.csv"},
        {"DeblendedHostPropertiesProduct", "analysis_deblended_hosts_all.csv"},
        {"StandardSOPropertiesProduct", "analysis_standard_so.csv"},
        {"StandardSODerivedPropertiesProduct", "analysis_standard_so_derived.csv"}});
    io::write_attr(file, schema::ATTR_SCALE_FACTOR, snapshot.scale_factor);
    io::write_attr(file, "FoFLinkingLengthB", *request.fof_linking_length_b);
    io::write_attr(file, "PeakSaddleMergeRatio", *request.peak_saddle_merge_ratio);
    io::write_attr(file, "PeakSaddleMergeRule", std::string(halo::peak_saddle_merge_rule));
    for (const auto& [name, value] : {
             std::pair{"FoFMinParticles", request.fof_min_particles},
             std::pair{"PeakDensityKNeighbors", request.peak_density_k_neighbors},
             std::pair{"DeblendedMinParticles", request.deblended_min_particles}}) {
        io::write_attr(file, name, std::uint64_t{value});
    }

    impl_->tables.emplace_back(
        file, "DeblendedDensityBasin", "deblended_density_basin_all", nullptr);
    const auto geometric_so = io::create_group(file, "GeometricSO");
    io::write_attr(geometric_so.get(), "MembershipView", std::string("geometric_so_all"));
    for (const auto& definition : halo::standard_so_mass_requests) {
        impl_->tables.emplace_back(
            geometric_so.get(), std::string(definition.name), "geometric_so_all", &definition);
    }
}

HaloMembershipCatalogWriter::~HaloMembershipCatalogWriter() = default;

void HaloMembershipCatalogWriter::append_deblended_density_basin(
    std::size_t candidate_id,
    std::size_t deblended_seed_id,
    core::ParticleId peak_particle_id,
    std::span<const core::ParticleId> member_ids) {
    impl_->tables.front().append(
        candidate_id, deblended_seed_id, peak_particle_id, member_ids);
}

void HaloMembershipCatalogWriter::append_geometric_so(
    std::size_t candidate_id,
    std::size_t deblended_seed_id,
    core::ParticleId peak_particle_id,
    std::size_t definition,
    std::span<const core::ParticleId> member_ids) {
    impl_->tables[1 + definition].append(
        candidate_id, deblended_seed_id, peak_particle_id, member_ids);
}

void HaloMembershipCatalogWriter::finalize() {
    std::uint64_t records = 0;
    std::uint64_t members = 0;
    for (auto& table : impl_->tables) {
        table.finalize();
        records += table.record_count();
        members += table.member_count();
    }
    impl_->tables.clear();
    const hid_t file = impl_->file.get();
    io::write_attr(file, "MembershipRecordCount", records);
    io::write_attr(file, "MemberParticleIDCount", members);
    io::check_hdf5(
        H5Fflush(file, H5F_SCOPE_GLOBAL), "flush halo membership analysis catalog");
    impl_->file.reset();
    impl_->publication.publish();
}

} // namespace hyowon::analysis
