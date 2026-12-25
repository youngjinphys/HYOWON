#include "hyowon/config/config_loader.hpp"
#include "hyowon/core/particle_admission.hpp"
#include "hyowon/io/checked_output_file.hpp"
#include "hyowon/io/restart_io.hpp"
#include "hyowon/io/snapshot_io.hpp"
#include "hyowon/io/snapshot_descriptor.hpp"
#include "hyowon/io/verified_snapshot_source.hpp"
#include "hyowon/io/content_hash.hpp"
#include "hyowon/io/hdf5_objects.hpp"
#include "hyowon/io/parallel_snapshot_io.hpp"
#include "hyowon/runtime/mpi_string_broadcast.hpp"
#include "hyowon/runtime/mpi_collective_stage.hpp"
#include "hyowon/validation/diagnostics.hpp"
#include "hyowon/validation/layzer_irvine_ratio.hpp"
#include "hyowon/validation/layzer_irvine_timeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <unistd.h>
#ifdef HYOWON_HAS_MPI
#include <mpi.h>
#endif

namespace {
using namespace hyowon;

struct TempDirectory {
    std::filesystem::path path;
    TempDirectory() {
        const auto pattern = (std::filesystem::temp_directory_path()
            / "hyowon-snapshot-contract-XXXXXX").string();
        std::vector<char> name(pattern.begin(),pattern.end());
        name.push_back('\0');
        const char* directory = ::mkdtemp(name.data());
        if (!directory) throw std::runtime_error("Could not make snapshot test directory");
        path=directory;
    }
    ~TempDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path,error);
    }
    TempDirectory(const TempDirectory&)=delete;
    TempDirectory& operator=(const TempDirectory&)=delete;
};

void require(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

config::SimulationParameters configuration(bool mpi=false,double omega_m=1.) {
    return config::SimulationParameters(
        {.h=.7,.omega_m=omega_m,.omega_lambda=1.-omega_m,.omega_b=0.,.sigma8=.8,.n_s=1.},
        {.L=4.,.N=4,.N_mesh=4}, {.solver="PM"},
        {.z_start=9.,.z_final=8.,.delta_ln_a=.01},
        {.mode="snapshot"}, {}, {.mpi_enabled=mpi}, {}, {});
}

core::ParticleStore particles(std::size_t n,double mass) {
    core::ParticleStore p;
    p.resize(n);
    p.set_uniform_mass(mass);
    std::iota(p.get_ids().begin(),p.get_ids().end(),core::ParticleId{0});
    return p;
}

void check_readback(const std::filesystem::path& path,double a,double mass,bool uniform) {
    io::VerifiedSnapshotSource source(path);
    const auto d=io::read_snapshot_descriptor(source);
    require(d.particle_count==64 && d.scale_factor==a && d.uniform_mass()==uniform,
        "Snapshot header did not round-trip");
    require(!d.unevolved_ic,"A run from a snapshot cannot vouch for unevolved particles");
    const auto p=io::read_snapshot_particles(source.hdf5_file_id(),d,4.,0,64);
    require(p.num_owned_particles()==64 && p.mass_at(0)==mass
        && p.mass_at(63)==mass && p.get_ids()[63]==63,
        "Snapshot payload did not round-trip");
    source.verify_unchanged();
}

// Deliberately dyadic phase-space values at a=0.1. Raw peculiar velocities
// and restored canonical momenta are checked independently for this fixture.
std::array<double,3> fixture_position(std::size_t id) {
    return {id%4+.125,(id/4)%4+.25,id/16+.375};
}

std::array<double,3> fixture_momentum(std::size_t id) {
    const double n=static_cast<double>(id+1);
    return {n*.125,-n*.25,n*.375};
}

core::ParticleStore positive_particles(std::size_t n,double mass,std::size_t first) {
    auto p=particles(n,mass);
    for (std::size_t j=0;j<n;++j) {
        const auto id=first+j;
        p.get_ids()[j]=id;
        const auto x=fixture_position(id),m=fixture_momentum(id);
        p.get_positions_x()[j]=x[0];
        p.get_positions_y()[j]=x[1];
        p.get_positions_z()[j]=x[2];
        p.get_momenta_x()[j]=m[0];
        p.get_momenta_y()[j]=m[1];
        p.get_momenta_z()[j]=m[2];
    }
    return p;
}

void check_positive_readback(const std::filesystem::path& path,double mass) {
    std::array<double,192> coords{},velocities{};
    std::array<std::uint64_t,64> ids{};
    {
        const auto file=io::H5FileHandle::checked(
            H5Fopen(path.c_str(),H5F_ACC_RDONLY,H5P_DEFAULT),"open positive snapshot");
        const auto group=io::H5GroupHandle::checked(
            H5Gopen2(file.get(),"/PartType1",H5P_DEFAULT),"open particle datasets");
        const auto read=[&](const char* name,hid_t type,int rank,void* data,
                            const char* unit,bool velocity=false) {
            const auto dataset=io::H5DatasetHandle::checked(
                H5Dopen2(group.get(),name,H5P_DEFAULT),"open positive dataset");
            const auto space=io::H5SpaceHandle::checked(
                H5Dget_space(dataset.get()),"get positive dataset shape");
            require(H5Sget_simple_extent_ndims(space.get())==rank,
                "Wrong positive dataset rank");
            hsize_t dims[2]{};
            require(H5Sget_simple_extent_dims(space.get(),dims,nullptr)==rank
                && dims[0]==64 && (rank==1 || dims[1]==3),
                "Wrong positive dataset dimensions");
            require(io::read_string_attr(dataset.get(),"Unit",128,"Test")==unit,
                "Wrong positive dataset unit");
            if (velocity) require(io::read_string_attr(
                dataset.get(),"VelocityConvention",128,"Test")=="v_pec_kms",
                "Wrong positive velocity convention");
            io::check_hdf5(H5Dread(dataset.get(),type,H5S_ALL,H5S_ALL,H5P_DEFAULT,data),
                "read positive dataset");
        };
        read("Coordinates",H5T_NATIVE_DOUBLE,2,coords.data(),"Mpc_per_h_comoving");
        read("Velocities",H5T_NATIVE_DOUBLE,2,velocities.data(),"km_per_s_peculiar",true);
        read("ParticleIDs",H5T_NATIVE_UINT64,1,ids.data(),"dimensionless_stable_particle_id");
    }
    std::array<bool,64> seen{};
    for (std::size_t j=0;j<64;++j) {
        const auto id=ids[j];
        require(id<64 && !seen[id],"Wrong raw positive particle IDs");
        seen[id]=true;
        const auto x=fixture_position(id);
        const double n=static_cast<double>(id+1);
        const std::array<double,3> v{1.25*n,-2.5*n,3.75*n};
        for (std::size_t axis=0;axis<3;++axis)
            require(coords[3*j+axis]==x[axis] && velocities[3*j+axis]==v[axis],
                "Wrong raw positive coordinates or peculiar velocities");
    }
    require(std::all_of(seen.begin(),seen.end(),[](bool found){return found;}),
        "Incomplete raw positive particle IDs");

    io::VerifiedSnapshotSource source(path);
    const auto d=io::read_snapshot_descriptor(source);
    require(d.particle_count==64 && d.scale_factor==.1 && d.uniform_mass(),
        "Wrong positive snapshot header");
    const auto p=io::read_snapshot_particles(source.hdf5_file_id(),d,4.,0,64);
    require(p.num_owned_particles()==64,"Wrong decoded positive particle count");
    seen.fill(false);
    for (std::size_t j=0;j<64;++j) {
        const auto id=p.get_ids()[j];
        require(id<64 && !seen[id],"Wrong decoded positive particle IDs");
        seen[id]=true;
        const auto x=fixture_position(id),m=fixture_momentum(id);
        require(p.get_positions_x()[j]==x[0] && p.get_positions_y()[j]==x[1]
            && p.get_positions_z()[j]==x[2] && p.get_momenta_x()[j]==m[0]
            && p.get_momenta_y()[j]==m[1] && p.get_momenta_z()[j]==m[2]
            && p.mass_at(j)==mass,"Wrong decoded positive particle phase space");
    }
    require(std::all_of(seen.begin(),seen.end(),[](bool found){return found;}),
        "Incomplete decoded positive particle IDs");
    source.verify_unchanged();
}

// Replaces one part of the RunMetadataJson of a snapshot.
void edit_metadata(const std::filesystem::path& path,const std::string& part,
                   const std::string& replacement) {
    const auto file=io::H5FileHandle::checked(
        H5Fopen(path.c_str(),H5F_ACC_RDWR,H5P_DEFAULT),"open test snapshot");
    const auto group=io::H5GroupHandle::checked(
        H5Gopen2(file.get(),"/Config",H5P_DEFAULT),"open test config");
    auto metadata=io::read_string_attr(
        group.get(),"RunMetadataJson",std::size_t{1}<<20,"Test");
    const auto at=metadata.find(part);
    require(at!=std::string::npos,"Unexpected metadata in the test snapshot");
    metadata.replace(at,part.size(),replacement);
    io::check_hdf5(H5Adelete(group.get(),"RunMetadataJson"),"drop the old metadata");
    io::write_attr(group.get(),"RunMetadataJson",metadata);
}

// Why the snapshot is refused; empty if it is read.
std::string refusal(const std::filesystem::path& path) {
    try { (void)io::read_snapshot_descriptor(io::VerifiedSnapshotSource(path)); }
    catch (const std::runtime_error& error) { return error.what(); }
    return {};
}

// Versions with a general background record it in RunMetadataJson. Here
// Omega_m and Omega_Lambda sum to one for every background.
void check_background(const std::filesystem::path& directory) {
    const auto path=directory/"background.hdf5";
    const auto read=[&](double omega_m,const std::string& background) {
        const auto config=configuration(false,omega_m);
        io::write_snapshot(config,particles(64,config.particle_mass()),.1,path,
            io::ExistingOutput::Replace);
        edit_metadata(path,"\"n_s\":1,","\"n_s\":1,"+background);
        return refusal(path);
    };
    require(read(.3,R"("omega_k":0,"w0":-1,"wa":-0,"radiation":"none",)").empty(),
        "Flat matter plus Lambda recorded as a general background was refused");
    require(read(1.,R"("omega_k":0,"w0":-0.9,"wa":0.1,"radiation":"none",)").empty(),
        "An equation of state without dark energy was refused");
    for (const auto& [background,reason] : {std::pair<const char*,const char*>
            {R"("omega_k":0,"w0":-0.9,"wa":0,"radiation":"none",)","dark energy"},
            {R"("omega_k":0,"w0":-1,"wa":0.1,"radiation":"none",)","dark energy"},
            {R"("omega_k":1e-18,"w0":-1,"wa":0,"radiation":"none",)","curvature"},
            {R"("omega_k":-8.5e-05,"w0":-1,"wa":0,"radiation":"cmb",)","curvature"},
            {R"("omega_k":0,"w0":-1,"wa":0,"radiation":"cmb",)","radiation"}}) {
        require(read(.3,background).find(reason)!=std::string::npos,
            "A background that is not flat matter plus Lambda was read");
    }
}

// Each fact that the file records twice must agree, and the integer attributes
// must have the width of the schema.
void check_records(const std::filesystem::path& directory) {
    const auto path=directory/"records.hdf5";
    const auto config=configuration();
    const auto write=[&] {
        io::write_snapshot(config,particles(64,config.particle_mass()),.1,path,
            io::ExistingOutput::Replace);
    };
    for (const auto& [part,replacement,reason] : {
            std::array<const char*,3>{"\"n_s\":1,","\"n_s\":2,",
                "n_s disagrees with RunMetadataJson"},
            {"\"z_start\":","\"z_first\":","missing required provenance field: z_start"},
            {"\"plummer_total","\"wendland_c2_total","softening kernel records"},
            {"\"z_final\":8,","\"z_final\":8,\"tree_multipole\":\"second_moment\",",
                "tree_multipole records"},
            {"\"z_final\":8,","\"z_final\":-1,","redshift lies outside the range"},
            {"\"z_final\":8,","\"z_final\":9,","redshift lies outside the range"},
            {"\"z_start\":9,","\"z_start\":-5,","redshift lies outside the range"}}) {
        write();
        edit_metadata(path,part,replacement);
        require(refusal(path).find(reason)!=std::string::npos,
            "A snapshot with disagreeing or missing records was read");
    }
    write();
    {
        const auto file=io::H5FileHandle::checked(
            H5Fopen(path.c_str(),H5F_ACC_RDWR,H5P_DEFAULT),"open test snapshot");
        const auto parameters=io::H5GroupHandle::checked(
            H5Gopen2(file.get(),"/Parameters",H5P_DEFAULT),"open test parameters");
        io::check_hdf5(H5Adelete(parameters.get(),"ParticlesPerDim"),"drop the old count");
        io::write_attr(parameters.get(),"ParticlesPerDim",std::uint64_t{4});
    }
    require(refusal(path).find("layout differs")!=std::string::npos,
        "An integer attribute of another width was read");
}

// Snapshots, checkpoints and generated initial conditions follow the same rules.
void check_admission(const std::filesystem::path& directory) {
    const auto config=config::ConfigLoader::load_with_identity("examples/quickstart_generate.toml");
    const auto& time=config.get_time();
    const double L=config.get_box().L,mass=config.particle_mass(),a=1./(1.+time.z_start);
    const auto refused=[](const char* rule,const auto& action) {
        try { action(); }
        catch (const std::runtime_error& error) {
            return std::string_view(error.what()).starts_with(rule);
        }
        return false;
    };
    for (const bool uniform:{true,false})
    for (std::size_t axis=0;axis<3;++axis) {
        const auto admit=[&](double x,double speed,double m) {
            auto p=particles(64,m);
            if (!uniform) p.set_uniform_mass(std::nullopt);
            std::array{p.get_positions_x(),p.get_positions_y(),p.get_positions_z()}[axis][63]=x;
            std::array{p.get_momenta_x(),p.get_momenta_y(),p.get_momenta_z()}[axis][63]=speed*a;
            core::require_admitted_particles(p,L,a,"Test");
        };
        admit(std::nextafter(L,0.),-1e100,1e-100);
        for (const double x:{-1.,L,HUGE_VAL,std::nan("")})
            require(refused("Test coordinates",[&]{ admit(x,0.,mass); }),"Wrong position admitted");
        for (const double speed:{1.1e100,-1.1e100,HUGE_VAL,std::nan("")})
            require(refused("Test velocities",[&]{ admit(0.,speed,mass); }),"Wrong speed admitted");
        for (const double m:{0.,-mass,.9e-100,HUGE_VAL,std::nan("")})
            require(refused("Test particle masses",[&]{ admit(0.,0.,m); }),"Wrong mass admitted");
    }
    auto fast=particles(64,mass);
    fast.get_momenta_x()[0]=1e101*a;
    const auto snapshot=directory/"fast.hdf5",shard=directory/"fast_shard.hdf5";
    io::write_snapshot(config,fast,a,snapshot);
    const io::VerifiedSnapshotSource source(snapshot);
    const auto descriptor=io::read_snapshot_descriptor(source);
    require(refused("Snapshot velocities",[&]{
        (void)io::read_snapshot_particles(source.hdf5_file_id(),descriptor,L,0,64); }),
        "A snapshot with a wrong speed was read");
    time::TimeStepper stepper(a,1./(1.+time.z_final),time.delta_ln_a,{});
    const auto record=io::write_restart_shard(config,fast,stepper,shard,0,1);
    require(refused("Restart velocities",[&]{
        (void)io::read_restart_shard(config,shard,record,0,1,stepper); }),
        "A checkpoint with a wrong speed was read");
}

// An analysis product with a number that is not finite is not published.
void check_finite_product(const std::filesystem::path& directory) {
    const auto path=directory/"product.csv";
    const auto publish=[&](double value) {
        io::CheckedOutputFile output(path,"test product");
        output << "value\n" << value << '\n';
        output.publish();
    };
    for (const double value:{HUGE_VAL,-HUGE_VAL,std::nan("")}) {
        bool refused=false;
        try { publish(value); }
        catch (const std::overflow_error&) { refused=true; }
        require(refused && !std::filesystem::exists(path),
            "A product with a number that is not finite was published");
    }
    publish(5e-324);
    require(std::filesystem::exists(path),"A finite product was refused");
}

// JSON has no infinity: the quotient of a residual and vanishing energies is null.
void check_energy_records(const std::filesystem::path& directory) {
    const auto path=directory/"timeline.json";
    const validation::LayzerIrvineSampleRecord sample{.residual=1.,
        .ratio=validation::layzer_irvine_ratio(1.,0.,0.),
        .force_energy_work=validation::ForceEnergyWorkIntervalRecord{.closure_residual=1.}};
    validation::write_layzer_irvine_timeline_atomic({&sample,1},1,path);
    std::ifstream file(path);
    const std::string text{std::istreambuf_iterator<char>(file),{}};
    for (const char* part:{"\"ratio\": null,","\"integrated_work_ratio\": 0,",
            "\"closure_ratio\": null}"})
        require(text.find(part)!=std::string::npos,"The energy timeline is not valid JSON");
    validation::DiagnosticReport report{io::RunMetadata{}};
    report.add_check({"ratio",sample.ratio,"",""});
    require(report.to_json().find("\"value\":null,")!=std::string::npos,
        "The diagnostic report is not valid JSON");
}

// Other versions generate ICs on a mesh that is not a multiple of N. The mesh
// must hold N modes and, for 2LPT, more than 3K.
void check_ic_mesh(const std::filesystem::path& directory) {
    const std::vector<std::string> settings{
        "box.particles_per_dimension=5","ic.mesh_per_dimension=10"}; // K = 2
    const auto generated=config::ConfigLoader::load_with_identity(
        "examples/quickstart_generate.toml",settings);
    const auto path=directory/"ic_mesh.hdf5";
    const auto read=[&](std::uint32_t mesh) {
        io::write_snapshot(generated,particles(125,generated.particle_mass()),.1,path,
            io::ExistingOutput::Replace);
        edit_metadata(path,"\"ic_mesh_per_dimension\":10,",
            "\"ic_mesh_per_dimension\":"+std::to_string(mesh)+',');
        {
            const auto file=io::H5FileHandle::checked(
                H5Fopen(path.c_str(),H5F_ACC_RDWR,H5P_DEFAULT),"open test snapshot");
            const auto parameters=io::H5GroupHandle::checked(
                H5Gopen2(file.get(),"/Parameters",H5P_DEFAULT),"open test parameters");
            io::check_hdf5(H5Adelete(parameters.get(),"ICMeshPerDim"),"drop the old mesh");
            io::write_attr(parameters.get(),"ICMeshPerDim",mesh);
        }
        return refusal(path);
    };
    require(read(10).empty() && read(7).empty(),
        "A snapshot with a valid IC mesh was refused");
    require(io::read_snapshot_descriptor(io::VerifiedSnapshotSource(path)).generation_provenance.ic_mesh_per_dimension==7,
        "IC mesh did not round-trip");
    require(read(6).find("M > 3*K")!=std::string::npos,
        "A 2LPT snapshot with an aliased quadratic source was read");
    require(read(4).find("at least the particle dimension")!=std::string::npos,
        "A snapshot with an IC mesh below its lattice was read");
}

void serial() {
    TempDirectory dir;
    check_background(dir.path);
    check_records(dir.path);
    check_ic_mesh(dir.path);
    check_admission(dir.path);
    check_finite_product(dir.path);
    check_energy_records(dir.path);
    auto config=configuration();
    const double mass=config.particle_mass();
    const double a_start=1./10.,a_final=1./9.;
    auto p=particles(64,mass);
    const auto path=dir.path/"valid.hdf5";
    io::write_snapshot(config,p,a_start,path);
    check_readback(path,a_start,mass,true);
    const std::string digest=io::sha256_file(path,"Test");
    const auto positive=dir.path/"positive.hdf5";
    io::write_snapshot(config,positive_particles(64,mass,0),a_start,positive);
    check_positive_readback(positive,mass);
    auto reject=[&](const core::ParticleStore& input,double a,
                    const std::filesystem::path& target,io::ExistingOutput existing) {
        std::string result="unchanged";
        bool refused=false;
        try { io::write_snapshot(config,input,a,target,existing,&result); }
        catch (const std::invalid_argument&) { refused=true; }
        require(refused && result=="unchanged","Invalid snapshot write was not refused");
    };
    const auto absent=dir.path/"absent.hdf5";
    const auto wrong_count=particles(1,mass);
    reject(wrong_count,a_start,absent,io::ExistingOutput::Refuse);
    require(!std::filesystem::exists(absent),"Count mismatch produced a snapshot");
    reject(wrong_count,a_start,path,io::ExistingOutput::Replace);
    require(io::sha256_file(path,"Test")==digest,"Invalid replacement altered the valid snapshot");
    const double close=std::nextafter(mass,2.*mass);
    p.set_uniform_mass(close);
    const auto low=dir.path/"low.hdf5", high=dir.path/"high.hdf5";
    const double a_low=std::nextafter(a_start,0.),a_high=std::nextafter(a_final,1.);
    io::write_snapshot(config,p,a_low,low);
    io::write_snapshot(config,p,a_high,high);
    check_readback(low,a_low,close,true);
    check_readback(high,a_high,close,true);
    p.set_uniform_mass(std::nullopt);
    std::fill(p.get_masses().begin(),p.get_masses().end(),2.*mass);
    const auto variable=dir.path/"variable.hdf5";
    io::write_snapshot(config,p,a_start,variable);
    check_readback(variable,a_start,2.*mass,false);
    // Generated configuration metadata and the epoch comparison classify an
    // unevolved IC without measuring actual lattice proximity.
    const auto generated=config::ConfigLoader::load_with_identity(
        "examples/quickstart_generate.toml");
    const auto lattice=particles(64,generated.particle_mass());
    const auto start=dir.path/"start.hdf5",later=dir.path/"later.hdf5";
    io::write_snapshot(generated,lattice,a_start,start);
    io::write_snapshot(generated,lattice,a_final,later);
    require(io::read_snapshot_descriptor(io::VerifiedSnapshotSource(start)).unevolved_ic
        && !io::read_snapshot_descriptor(io::VerifiedSnapshotSource(later)).unevolved_ic,
        "Wrong generated start-epoch metadata classification");
    // The deconvolution is refused next to the lattice only on a finer mesh.
    for (const int mesh:{3,4,5,8}) {
        const std::vector<std::string> overrides{"gravity.deconvolve_cic=true",
            "box.pm_mesh_per_dimension="+std::to_string(mesh)};
        require(config::ConfigLoader::load_with_identity("examples/quickstart_generate.toml",
                overrides).lattice_start_needs_permission()==(mesh>4),
            "Wrong meshes need a permission for a deconvolved lattice start");
    }
}

#ifdef HYOWON_HAS_MPI
void distributed(int argc,char** argv) {
    int level=0,rank=0,size=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&level);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    try {
        require(size==2 && level>=MPI_THREAD_FUNNELED,"Expected two MPI ranks");
        runtime::start_mpi_agreements();
        std::optional<TempDirectory> dir;
        runtime::run_mpi_stage(size,"Snapshot test directory",[&]{
            if (rank==0) dir.emplace();
        });
        const auto path=runtime::broadcast_string_collective(
            rank==0 ? dir->path.string() : std::string{},size,"Snapshot test path");
        io::RunArtifactLayout layout(path);
        runtime::run_mpi_stage(size,"Snapshot test layout",[&]{
            if (rank==0) layout.prepare_directories_exclusive();
        });
        const auto config=configuration(true);
        const double mass=config.particle_mass(),a=.1;
        const auto p=particles(rank==0 ? 64 : 0,mass);
        io::write_parallel_snapshot(config,p,a,0,layout);
        runtime::run_mpi_stage(size,"Valid collective snapshot readback",[&]{
            if (rank==0) check_readback(layout.snapshot_path(0),a,mass,true);
        });
        // Every rank ends with the failure of rank 0.
        bool refused=false;
        try { io::write_parallel_snapshot(config,particles(rank==0 ? 64 : 1,mass),a,1,layout); }
        catch (const std::exception&) { refused=true; }
        runtime::run_mpi_stage(size,"Refused collective snapshot",[&]{
            require(refused && (rank!=0 || !std::filesystem::exists(layout.snapshot_path(1))),
                "A collective snapshot with too many particles was published");
        });
        const auto positive=positive_particles(rank==0 ? 17 : 47,mass,rank==0 ? 0 : 17);
        io::write_parallel_snapshot(config,positive,a,3,layout);
        runtime::run_mpi_stage(size,"Positive collective snapshot readback",[&]{
            if (rank==0) check_positive_readback(layout.snapshot_path(3),mass);
        });
        MPI_Finalize();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD,1);
    }
}
#endif
} // namespace

int main(int argc,char** argv) {
    try {
#ifdef HYOWON_HAS_MPI
        if (argc==2 && std::string_view(argv[1])=="--mpi") {
            distributed(argc,argv);
            return 0;
        }
#endif
        if (argc!=1) throw std::invalid_argument("Unexpected snapshot test arguments");
        (void)argv;
        serial();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
