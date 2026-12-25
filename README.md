# HYOWON

HYOWON is a C++20 cosmological N-body code for collisionless structure formation
in a periodic box with a spatially flat matter–Λ background. It provides:

- Particle–Mesh (PM) gravity and an experimental TreePM solver.
- 1LPT and projected 2LPT initial conditions from an external linear spectrum.
- Cosmological kick–drift–kick evolution, HDF5 snapshots and checkpoint restart.
- CPU/OpenMP execution, optional MPI/FFTW-MPI, and snapshot analysis.

**Version 0.2.1** strengthens restart checks, reports the causes of MPI failures and
changes growth interpolation and energy diagnostics. TreePM adds two compact
softening kernels and the second moment of tree nodes. The analyzer can
subtract the CIC Poisson term from an interlaced power spectrum.

**Upgrading from v0.1.2:** the same configuration and seed can give different
velocities, trajectories and diagnostics. Growth rates are interpolated
directly and reductions retain more precision. A TreePM configuration must now
name `gravity.softening_kernel`, and a TreePM node that is not opened also acts
through its second moment of mass. `softening_kernel = "plummer"` with
`tree_multipole = "monopole"` gives the forces of v0.1.2 up to rounding (the
release notes list rare exceptions). To isolate
evolution changes, start both runs from one native v0.1.2 IC file. Differences at
rounding level remain where the FFT plans differ, also between two runs of v0.1.2,
which chose its plans by timing. See the [release notes](CHANGELOG.md) for changes
to checkpoints, numerical conventions and output fields.

[User guide](docs/user_guide.md) | [Architecture](docs/architecture.md) of the
source code (not installed) | [License](LICENSE) | [Citation](CITATION.cff) |
[Third-party notices](THIRD_PARTY_NOTICES.md)

## Requirements and build

HYOWON targets POSIX systems (tested on x86-64 Linux and Intel macOS 12.7.6;
Windows is not supported). It requires CMake 3.20+, C and C++20 compilers, the
FFTW 3 and HDF5 (1.10 or newer) C libraries, and Boost headers for the analyzer.
The default build enables OpenMP and threaded FFTW; MPI is optional. On
Debian/Ubuntu:

```sh
sudo apt install build-essential cmake git libfftw3-dev libhdf5-dev libboost-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
```

toml++ 3.5 or a later 3.x is needed. CMake takes it from a local source tree if
one is given, else from an installed package, else by fetching a pinned commit
(an installed 3.4 is not used). For an offline build with tests,
supply a local checkout and a Python interpreter with h5py and NumPy:

```sh
cmake -S . -B build-test -DHYOWON_BUILD_TESTING=ON \
  -DHYOWON_FETCH_TOMLPLUSPLUS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON \
  -DFETCHCONTENT_SOURCE_DIR_TOMLPLUSPLUS=/path/to/tomlplusplus \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-test --parallel 2
ctest --test-dir build-test --output-on-failure
```

The tests compare 1LPT and 2LPT displacements with direct sums over the modes,
TreePM forces with an Ewald sum and halo properties with analytic values, and
require a restart to continue bit for bit. MPI builds repeat the restart with two
ranks, check ghost selection and particle IDs, and compare a run on three ranks
with a serial one. With Open MPI on fewer than three cores, configure with
`-DMPIEXEC_PREFLAGS=--oversubscribe`.
Serial builds, dependency selection and installation are described under [build
options](docs/user_guide.md#build-options).

| Program | Purpose |
|---|---|
| `hyowon` | Evolve generated ICs or a native snapshot; resume checkpoints. |
| `hyowon_make_ic` | Write a reusable native IC snapshot and optional evidence. |
| `hyowon_analyze` | Measure fields and halo properties from native snapshots. |

Each program accepts `--help` and `--version`.

## Quick start

Run commands from the repository root. **Relative paths, including paths inside
TOML files, resolve from the process working directory.**

```sh
build/hyowon examples/quickstart_generate.toml
```

This 64-particle example evolves from `z=9` to `z=8` and writes snapshots,
checkpoints and diagnostics under `runs/quickstart_generate/`. A run directory
must be new, so choose another run label to repeat it:

```sh
build/hyowon examples/quickstart_generate.toml \
  --set output.run_label=quickstart_second
```

The example uses a bundled CAMB spectrum; its provenance and small background
mismatch are described in the [user
guide](docs/user_guide.md#bundled-example-spectrum).

## Initial conditions

To generate a reusable IC and evolve it separately:

```sh
mkdir run
cp examples/quickstart_generate.toml run/generate.toml
cp examples/minimal_snapshot.toml run/snapshot.toml

build/hyowon_make_ic run/generate.toml \
  --output run/ic.hdf5 --evidence run/ic.json

build/hyowon run/snapshot.toml \
  --set ic.snapshot_file=run/ic.hdf5 \
  --set output.root_directory=run/output
```

For a custom calculation, start from the same two files: replace the spectrum
table, and keep cosmology, box, particle sampling and start epoch consistent
between them. The examples write a checkpoint and energy diagnostics after every
step and use one thread; [change this for a larger
run](docs/user_guide.md#settings-for-a-larger-run). The guide also lists all
[configuration keys](docs/user_guide.md#configuration) and the [IC
requirements](docs/user_guide.md#initial-condition-requirements): spectrum
header, units and Fourier support. Keep the IC file: restart and multi-rank runs
read it.

## Analysis

Analyze the final snapshot of the two-stage example:

```sh
build/hyowon_analyze run/output/minimal_snapshot/snapshots/snapshot_1.hdf5 \
  --output-directory run/analysis \
  --field-mesh 8 --bins 4 \
  --field-interlacing interlaced \
  --field-shot-noise raw \
  --field-max-k-fraction-nyquist 0.5 \
  --skip-halos
```

The output directory must not exist yet; its parent must. Further products
include field cross-comparisons, FoF candidates, spherical-overdensity
measurements, mass functions, two-point correlations, equilateral-shell
bispectra, shapes, spin, pairwise snapshot links and tidal-web classification.
See [analysis semantics](docs/user_guide.md#analysis-semantics) for their
definitions.

## Restart

Periodic checkpoints are off by default. The examples set
`output.restart_cadence_steps=1` for a checkpoint after each step.
`memory.low_memory_checkpoints=true` lowers the memory that a pure-PM run holds
while it writes a checkpoint. To resume the two-stage example from its third step:

```sh
build/hyowon run/snapshot.toml \
  --restart run/output/minimal_snapshot/checkpoints/restart_step_3 \
  --set ic.snapshot_file=run/ic.hdf5 \
  --set output.root_directory=run/output \
  --set output.run_label=resumed
```

Keep the original IC file and configuration; see
[restart](docs/user_guide.md#restart) for what must stay fixed.

## MPI execution

With FFTW-MPI the ranks share the force mesh in slabs, and every rank needs at
least one mesh plane (see [MPI builds](docs/user_guide.md#mpi-builds)). Use the
same executable and MPI libraries on each node. A run on several ranks starts
from a native IC snapshot, because IC generation is serial. After generating
`run/ic.hdf5` as above:

```sh
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release \
  -DHYOWON_ENABLE_MPI=ON -DHYOWON_ENABLE_FFTW_MPI=ON
cmake --build build-mpi --parallel 2

mpiexec -n 2 build-mpi/hyowon run/snapshot.toml \
  --set ic.snapshot_file=run/ic.hdf5 \
  --set runtime.mpi_enabled=true \
  --set output.root_directory=run/output \
  --set output.run_label=mpi
```

On Debian/Ubuntu install `libopenmpi-dev`, `openmpi-bin` and `libfftw3-mpi-dev`
first. Start an MPI build through `mpiexec` even for one rank: some MPI
installations do not initialize a program that is started directly.

## Scope and limitations

Pure PM is the primary solver. Experimental TreePM softens the force with
`wendland_c2` (recommended), `cubic_spline` or `plummer`; the configuration must
name one. The user guide gives the [softening and cutoff
constraints](docs/user_guide.md#treepm-softening) and [measured force
errors](docs/user_guide.md#treepm-opening-angle-and-node-expansion) for the
opening angle. HYOWON evolves one collisionless matter fluid and omits
hydrodynamics, baryonic feedback, radiation evolution and massive-neutrino
clustering.

Particle sampling, force mesh, IC support and timestep are set separately but
their errors interact. A finer force mesh needs a smaller `time.delta_ln_a`;
refining one of them alone can hide an error or look converged by cancellation
(see [choosing mesh and timestep](docs/user_guide.md#choosing-mesh-and-timestep)).
The particle number limits the power near the particle Nyquist wavenumber, most at
high redshift (see [particle number](docs/user_guide.md#particle-number)).
Requested output epochs terminate steps and **reset the logarithmic
cadence anchor**, so changing the snapshot schedule can change the trajectory.
Hold that schedule fixed when comparing other numerical choices.

Scientific accuracy requires convergence checks for the chosen observable; the
tiny examples exercise execution only. A different FFT plan, FFTW library, thread
count or MPI decomposition can change floating-point results, and a restart
continues bit for bit only with the same build, libraries, plans and execution
settings. By default FFT plans are chosen without timing them; the
[FFTW wisdom cache](docs/user_guide.md#fftw-wisdom-cache) keeps measured plans for
long runs and matched comparisons.

Outputs get their final names once they are complete and follow the process umask.
What an earlier run wrote is replaced only by `hyowon_make_ic --overwrite`; see
[output files and failures](docs/user_guide.md#output-files-and-failures).

## Citation

Cite the version that made the calculation. [CITATION.cff](CITATION.cff) holds the
citation data of this one, without a DOI.
**The Paper 0 release baseline is [v0.1.0](https://github.com/youngjinphys/HYOWON/releases/tag/v0.1.0).**
