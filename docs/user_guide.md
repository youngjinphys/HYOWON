# HYOWON user guide

The [README](../README.md) covers the model, build, quick start, separate IC
generation, analysis, restart and MPI execution. This guide is the reference for
build options, input requirements, numerical definitions and output behaviour.
All example commands run from the repository root; relative paths, including
paths inside TOML files, resolve from the process working directory.

## Build options

The default build enables OpenMP/FFTW threading and disables MPI. Useful CMake
options are `HYOWON_ENABLE_OPENMP`, `HYOWON_ENABLE_FFTW_THREADS`,
`HYOWON_ENABLE_MPI`, `HYOWON_ENABLE_FFTW_MPI` and `HYOWON_BUILD_ANALYZER`.
`HYOWON_FFTW_ROOT` and `HYOWON_BOOST_INCLUDE_DIR` select dependency
installations. The analyzer uses Boost headers for exact-integer arithmetic. With
Apple Clang, OpenMP needs `libomp`. The build takes it from the directory
`HYOWON_OPENMP_ROOT` if that is set, and otherwise from where CMake finds it or
from Homebrew.

For a serial build:

```sh
cmake -S . -B build-serial -DCMAKE_BUILD_TYPE=Release \
  -DHYOWON_ENABLE_OPENMP=OFF -DHYOWON_ENABLE_FFTW_THREADS=OFF
cmake --build build-serial --parallel 2
```

Use `build-serial/` in place of `build/` in the examples. A serial build refuses
`runtime.num_threads` above 1.

With GCC, Clang and Apple Clang the C++ targets disable fast-math and
floating-point reassociation: exact boundary predicates and deterministic
reductions depend on ordinary IEEE-754 evaluation order. Do not add such flags
through `CMAKE_CXX_FLAGS`.

To install:

```sh
cmake --install build --prefix "$HOME/.local"
```

This also installs the examples. The paths inside them are relative, so copy them
to the directory in which you run the programs:

```sh
mkdir hyowon-example && cd hyowon-example
cp -R "$HOME/.local/share/doc/HYOWON/examples" .
"$HOME/.local/bin/hyowon" examples/quickstart_generate.toml
```

The installed programs look for HDF5 and FFTW in the directories they were
linked from, so those libraries must remain available after installation.
Configure HYOWON as a project of its own: building it inside another CMake
project is not tested.

## MPI builds

Distributed FFT execution requires both `HYOWON_ENABLE_MPI=ON` and
`HYOWON_ENABLE_FFTW_MPI=ON`; the [README](../README.md#mpi-execution) gives the
packages and the commands. An MPI build without FFTW-MPI also runs on several
ranks, but every rank then holds the whole force mesh.

Use one coherent FFTW installation for its base, threaded and MPI libraries,
compatible with the selected MPI runtime. If several installations coexist,
configure a fresh build directory with explicit prefixes. A base `libfftw3`
from one installation and `libfftw3_mpi` from another fail at start-up with an
undefined-symbol error. On Linux with a shared FFTW-MPI library, configuration
therefore links a small probe against the selected HDF5 and FFTW libraries,
runs it, and stops if they cannot be loaded together. The probe does not start
MPI and does not tell which file the loader chose for a library name:
`ldd build-mpi/hyowon`, which also reflects `LD_LIBRARY_PATH`, shows that. If
the build host cannot run programs linked against the selected libraries (a
build for other nodes), configure with `-DHYOWON_FFTW_MPI_LOADER_PROBE=OFF`.
For a custom MPI installation, select `MPI_CXX_COMPILER` and use its matching
`mpiexec`. Use the same HYOWON executable and compatible library builds on all
ranks. At start-up the ranks compare the HYOWON version, a digest of the program
sources (`hyowon --version` prints it), the FFTW build options, the configuration
with its `--set` arguments, the restart path, the time-step table and, with
threaded FFTW-MPI, the number of threads, and stop if they differ; a rank that
runs v0.0.3 to v0.1.2 is refused as well.

FFTW-MPI counts the numbers in one message with a C `int`. A mesh so large that
two ranks would exchange more than 2147483647 at once is refused at start-up;
use more ranks.

The `M` planes of the force mesh along x are divided among `R` ranks in blocks of
`ceil(M/R)`, and each rank holds the particles of its planes. For some `R` the
last ranks get no plane, for example one of 5 ranks with `M = 8`. With FFTW-MPI
such a rank count is refused. Without it the run starts, but a rank without a
plane holds no particle and adds no speed, so prefer an `R` with
`(R - 1) * ceil(M/R) < M`. Particle and ghost counts may be uneven even when
plane counts are equal.

Every rank writes and reads its own checkpoint file, so on several nodes the run
directory must be on a file system that all of them share. Without one the run
stops at the first checkpoint; set `output.restart_cadence_steps = 0` there.
Snapshots, logs and diagnostics are written by rank 0. Initial conditions are
generated in one process, so a multi-rank run starts from an IC snapshot written
by `hyowon_make_ic` (see [its memory use](#projected-2lpt-ic-mesh-and-lattice)).

## Restart

Restart verifies the initial conditions again, so keep their source: an IC
snapshot is read again and its SHA-256 compared with the recorded one, and for
generated ICs the SHA-256 of the power-spectrum table is part of the restart
identity. Preserve the cosmology, box, force and IC settings, time interval,
timestep, snapshot schedule, `runtime.mpi_enabled` and number of MPI ranks, and
select a fresh output directory or run label. A restarted run continues bit for
bit only with the same build, libraries, FFT plans and execution settings (see
[FFTW wisdom cache](#fftw-wisdom-cache)).

A checkpoint is the directory `checkpoints/restart_step_<n>`. `--restart` takes
this directory, also through a symbolic link. Its manifest
`checkpoint.meta` is written last, after the particle files; a directory
without it belongs to an interrupted write and is refused as not committed.
`output.restart_cadence_steps = 0` (default) disables periodic writes. A positive
cadence counts completed KDK steps, including shortened steps at snapshot
epochs. Checkpoints do not split steps or remove older checkpoints. A checkpoint
of v0.1.2 is refused if its step is not in the step table of this version, which
has no step of a few binary64 spacings before an output.

## Configuration

A configuration is a TOML file. `hyowon CONFIG --set section.key=value` replaces
a value for one run; the option can be repeated, once per key, and does not
apply to arrays. Unknown sections and keys are errors. Every value must have the
listed type: a boolean is refused for a number, a number for a boolean, and a
value written as `2.0` for an integer. A real number can be written as an integer.

**Required** keys have no default. The sections `[cosmology]`, `[box]`,
`[gravity]`, `[time]`, `[ic]` and `[output]` must be present.

### [cosmology] and [box]

| Key | Type | Value |
|---|---|---|
| `cosmology.h` | real | Required, > 0. |
| `cosmology.omega_m`, `cosmology.omega_lambda` | real | Required, `omega_m >= 1e-9`, `omega_lambda >= 0`, sum 1. |
| `cosmology.omega_b` | real | Required, from 0 to `omega_m`. |
| `cosmology.sigma8` | real | Required, >= 0; from 1e-9 to 1e9 for IC generation. |
| `cosmology.n_s` | real | Required. |
| `box.comoving_size_Mpc_h` | real | Required, from 1e-9 to 1e9: the side L in Mpc/h. |
| `box.particles_per_dimension` | integer | Required: N, with N^3 at most 4294967295. |
| `box.pm_mesh_per_dimension` | integer | Required, >= 3: cells of the force mesh per side. |

### [gravity]

| Key | Type | Value |
|---|---|---|
| `solver` | string | Required: `PM` or `TreePM`. |
| `deconvolve_cic` | boolean | Required for PM ([effect](#force-accuracy-on-a-lattice-start)). TreePM always uses `true` and refuses `false`. |
| `allow_amplified_lattice_images` | boolean | PM only. Default `false`. `true` permits a [start that is otherwise refused](#force-accuracy-on-a-lattice-start). |
| `softening_comoving_Mpc_h` | real | Required for TreePM, from 1e-9 to 1 times the box side. |
| `softening_kernel` | string | Required for TreePM: `wendland_c2` ([recommended](#treepm-softening)), `cubic_spline` or `plummer`. |
| `theta` | real | Required for TreePM, >= 0: [opening parameter](#treepm-opening-angle-and-node-expansion). |
| `tree_multipole` | string | `second_moment` (default) or `monopole`: the force of a tree node that is not opened. TreePM only. |
| `split_scale_cells` | real | Required for TreePM: force split in mesh cells, at least 1e-9 of the box. |
| `cutoff_multiplier` | real | Required for TreePM, > 0: cutoff in units of the split. |

Each solver refuses the keys that are only for the other. See [TreePM
softening](#treepm-softening) and [TreePM
nodes](#treepm-opening-angle-and-node-expansion).

### [ic]

| Key | Type | Value |
|---|---|---|
| `mode` | string | Required: `generate` or `snapshot`. |
| `snapshot_file` | string | Required with `snapshot`: a native IC snapshot. |
| `expected_snapshot_sha256` | string | Optional with `snapshot`: refuse a file with another SHA-256 digest. |

The other keys belong to `mode = "generate"` and are required there, except
`max_mode_per_axis`:

| Key | Type | Value |
|---|---|---|
| `lpt_order` | integer | `1` or `2`. |
| `seed` | integer | From 0 to 9223372036854775807. |
| `mesh_per_dimension` | integer | IC mesh M: a multiple of N, or `0` for the [automatic choice](#projected-2lpt-ic-mesh-and-lattice). |
| `max_mode_per_axis` | integer | Largest mode K on each axis, `K > 0` and `2K < N`. Default `floor((N-1)/2)`. |
| `power_spectrum_file` | string | Two-column linear P(k) table, at most 64 MiB. It is read once, together with the configuration. |
| `power_spectrum_redshift` | real | Redshift of the table, from 0 to 1e9. |
| `power_spectrum_fidelity` | string | `precision_boltzmann`. |
| `amplitude_mode` | string | `gaussian` or `fixed`. |
| `phase_pairing` | string | `independent`, `pair_a` or `pair_b`. |

### [time] and [output]

| Key | Type | Value |
|---|---|---|
| `time.start_redshift`, `time.final_redshift` | real | Required, `1e9 >= start_redshift > final_redshift >= 0`. |
| `time.delta_ln_a` | real | Required, > 0: largest step in ln a. A remainder below a millionth of a step lengthens the last one, so ln((1+z_start)/(1+z_final))/n gives n steps. A run of more than 10^7 steps is refused. |
| `time.step_policy` | string | `global` (default). |
| `output.snapshot_scale_factors` | array of reals | Required, may be empty. Increasing scale factors after the start and not after the end. They are step boundaries, so runs that are compared need the same list. |
| `output.format` | string | `hdf5` (default). |
| `output.restart_cadence_steps` | integer | Steps between checkpoints. Default 0: none. |
| `output.root_directory` | string | Default `runs`. |
| `output.run_label` | string | Default empty: an automatic name. |
| `output.timestamped_run_directory` | boolean | Put the UTC time before the label. Default `true`. |
| `output.snapshot_batch_particles` | integer | Particles per write, >= 1. Default 65536; a larger number counts as 65536. Does not change the content. |

### [diagnostics], [runtime] and [memory]

| Key | Type | Value |
|---|---|---|
| `diagnostics.write_diagnostics` | boolean | Default `false`. Expensive with TreePM; see [settings for a larger run](#settings-for-a-larger-run). |
| `diagnostics.cadence_steps` | integer | Steps between the energy and force-balance measurements of `write_diagnostics`, >= 1. Default 1: every step. See [Diagnostics](#diagnostics). |
| `runtime.num_threads` | integer | OpenMP threads per process. Default 0: the number OpenMP offers; MPI ranks of one node that may all run on the same CPUs each take at most an equal share of them. Threaded FFTW-MPI needs the same number on every rank. Builds without OpenMP accept 0 and 1. |
| `runtime.mpi_enabled` | boolean | Default `false`; `true` is needed with more than one rank. |
| `memory.ic_scratch_mode`, `memory.evolution_scratch_mode` | string | `memory` (default) or `disk`. |
| `memory.scratch_directory` | string | Default empty: the system temporary directory. |
| `memory.low_memory_checkpoints` | boolean | Pure PM: release the force grids before checkpoint-only writes too ([numerical setup](#numerical-setup)). Default `false`. |

## Initial-condition requirements

`hyowon_make_ic`, and `hyowon` with `ic.mode = "generate"`, build 1LPT or
projected 2LPT ICs from an external linear cold-plus-baryon spectrum. They do
not invoke CAMB or CLASS and do not renormalize the table to the configured σ8.

Each row of the table holds `k [h/Mpc]` and `P(k) [(Mpc/h)^3]`, two decimal
numbers from 1e-60 to 1e60, and optionally a comment after `#`. P(k) is interpolated with a natural cubic spline in `(ln k, ln P)`,
which oscillates between rows if the table samples a sharp feature coarsely or
if rounding decides how much P differs between two close rows. k must therefore
increase from row to row by a relative 1.5e-8 or more. That is enough only for a
table with all binary64 digits: with P given to 6 digits and 100 rows per
decade, two rows 1e-6 apart still changed P by up to 1.8 %. Supply a smooth,
well sampled table; if it joins two k grids, keep one row of each nearly equal
pair. The required `# key=value` header is illustrated in the [bundled
table](../examples/quickstart_camb/linear_cb_z0.dat). Accepted semantics are
synchronous-gauge `cold_plus_baryon`, `fidelity=precision_boltzmann`,
`normalization=sigma8_z0`, `nonlinear=false` and zero massive-neutrino mass.
Header cosmology, normalization value and spectrum redshift must equal the
configured values exactly (binary64 comparison). A header may also give
`omega_k`, `w0` and `wa`, each once and before the first row like the other keys;
for flat matter plus Lambda they are 0, -1 and 0. The header is not compared with
the table itself, so it has to describe the spectrum truthfully. Input bytes are
hashed; editing metadata alone cannot make a different spectrum compatible.

The table must cover the requested Fourier modes, from `2π/L` to `sqrt(3) K 2π/L`;
a table that does not is refused. The σ8 diagnostic integrates over the supplied
table, rescaled to z=0, and reports its difference from the declared value. It
does not renormalize the table. A value far below the declared one, as for a table
that holds only large k, is approximate.

Match cosmology, box, particle sampling and start redshift between generation
and snapshot configurations. Regenerate ICs when particle count, box size, seed,
LPT order, IC mesh, K, spectrum bytes, cosmology, spectrum epoch, start
redshift, amplitude mode or phase pairing changes.

With `ic.mode = "snapshot"` the file must be a HYOWON snapshot of `N^3` particles
that records how its initial conditions were generated, as files of
`hyowon_make_ic` and of runs do. Its box size, cosmological parameters and scale
factor must agree with the configuration to a relative 64 binary64 epsilons, and
its total mass with `N³` times `ρ_crit Ω_m (L/N)³` to 320: 64 for the mass, for
`Ω_m` and for each factor `L`. The run evolves the stored masses, whether one for
all particles or one for each. No program reads a snapshot with a velocity component
above 1e100 km/s or a particle mass below 1e-90 Msun/h.

### Projected 2LPT, IC mesh and lattice

The generated density uses the modes with `|m_x|,|m_y|,|m_z| <= K`, without the
zero mode. K is below N/2, so no Nyquist mode of the particle lattice is used.
After its FFT, the quadratic 2LPT source is projected back to these modes, so
HYOWON implements a projected 2LPT map rather than the untruncated second-order
solution. A quadratic term `p+q` of two retained modes can alias into a retained
mode k only if every component of `p+q-k` is a multiple of the IC mesh size M,
and not all of them are zero. No component is larger than 3K, so the strict
condition `M > 3K` excludes every such alias. Representing the complete
`[-2K,2K]` convolution would require `M > 4K`; it is not needed because modes
outside K are discarded before any further nonlinear product. The shells in
`diagnostics/initial_conditions.json` hold only the generated modes with
`|m| < N/2`.

The separate condition `M % N == 0` comes from sampling the IC mesh directly at
particle-lattice nodes. With `ic.mesh_per_dimension = 0`, 1LPT uses `M=N`;
projected 2LPT uses `M=N` when `N > 3K`, otherwise `M=2N`. A snapshot that
records another `M >= N` (with `M > 3K` for 2LPT) is read as well.

`hyowon_make_ic` runs in one process, so one computer must hold the whole
problem. With `ic_scratch_mode = "memory"` the peak for 64^3 to 192^3 particles
was 21 MB plus 313 bytes per particle for 2LPT with `M=2N`, and 21 MB plus 80
bytes per particle for 1LPT with `M=N`. At these rates 512^3 particles need about
42 GB and 11 GB.

LPT uses the corner lattice `q_i = i L/N`, recorded as
`ic_lattice_convention="corner"`. Its phase relative to the evolution mesh is
part of the numerical setup: for force-resolution comparisons, keep the
generated IC fixed.

To compare particle resolutions with one common IC map, use the same explicit M
at every resolution (divisible by every N, with `M > 3K` for 2LPT) and fix the
spectrum bytes, cosmology, spectrum and start redshifts, seed, amplitude mode,
phase pairing and K; for example N = 16 and 32 with `mesh_per_dimension = 64`
and `max_mode_per_axis = 7`. Compare both positions and velocities, because
coincident lattice coordinates can still differ in floating point at different
lattice ratios. Native snapshots record the requested `ic_max_mode_per_axis`
(null when omitted) and the applied `ic_effective_max_mode_per_axis`.

### Bundled example spectrum

`examples/quickstart_camb/linear_cb_z0.dat` is CAMB 2.0.4 output with 2048
samples over `1e-5 <= k <= 50 h/Mpc` of the synchronous-gauge linear
cold-plus-baryon spectrum for h=0.7, Ω_m=0.3, Ω_b=0.05, n_s=1, zero
massive-neutrino mass and σ8(z=0)=0.8. The CAMB parameter dump and the hashes of
the table and its inputs are recorded beside it in `camb_parameters.txt` and
`provenance.json`.

CAMB includes photons and massless neutrinos, so its flat background has
Ω_Λ=0.6999146412354531. The examples use HYOWON's matter–Λ background with
Ω_Λ=0.7 and backscale the z=0 table with that background. This projection is
explicit and is not validated by the tiny example runs.

## Numerical setup

`box.particles_per_dimension=N` sets particle sampling;
`box.pm_mesh_per_dimension` sets the independent force mesh and must be at least
3, because a periodic mesh of one or two nodes has no non-zero gradient mode.
The global KDK cadence and its dependence on output times are described in the
[README](../README.md#scope-and-limitations). The table of step boundaries is
built before the run directory is created; an interval whose two redshifts give
the same binary64 scale factor, or a run of more than 10^7 steps, is refused
there.

Test the convergence of your observable in start redshift, timestep, force mesh,
particle sampling, box size and IC support. A finer mesh or `deconvolve_cic = true`
alone does not always improve the force, as the next sections show.

With the scratch mode `disk`, work arrays are kept in temporary files in
`memory.scratch_directory` in place of memory. The results are the same. The
setting does not limit the resident memory or the page cache. Prefer a disk of the
node itself. The directory is created if absent and may be a symbolic link.
With FFTW-MPI the arrays of the mesh force always stay in memory:
`memory.evolution_scratch_mode = "disk"` has no effect on them.

Pure PM releases its CIC deposition storage and its force grids before each
snapshot and at the last step; with `memory.low_memory_checkpoints = true` also
before checkpoint-only writes. FFTW-MPI keeps its slabs. The next force
computation allocates the grids again. This lowers the memory held during a
write. It did not lower the maximum over the run in our tests: that was reached
in the force calculation or, for generated initial conditions, during their
generation. TreePM releases its force grids after every mesh force, before it
builds the tree, so the setting does not change it.

### Settings for a larger run

The files in `examples/` are set for 64 particles. For a larger run change these
keys as well as the box, the mesh and the
[timestep](#choosing-mesh-and-timestep):

- `output.restart_cadence_steps = 1` writes a checkpoint after every step, and
  none is removed. One holds 56 bytes per equal-mass particle, so 128^3 particles
  and 400 steps write 47 GB. Choose the number of steps that you can afford to
  repeat, or 0 for no checkpoints.
- `diagnostics.write_diagnostics = true` measures the energy after every step.
  With TreePM this sum visits every pair within the cutoff, also where the force
  uses a tree node, so its cost grows with clustering: for 96^3 particles in
  64 Mpc/h at z=0.5 (mesh 384^3, `split_scale_cells = 1.25`,
  `cutoff_multiplier = 4.5`, `theta = 0.5`, four threads) the energy took 27 s and
  the force 13 s. Leave it off unless you need the energy record, or measure less
  often: with `diagnostics.cadence_steps = 10` at the start, after every tenth
  step and after the last.
- `runtime.num_threads`: the examples set 1. The default 0 uses as many threads as
  OpenMP offers; a positive number is used as given, up to the OpenMP thread
  limit.

### Force accuracy on a lattice start

For pure PM, the ratio of the force mesh to the particle lattice matters most
at the start of a run, while the particles are close to the lattice. The table
gives the PM force divided by the linear-theory force for a 1LPT start at z=49
(32^3 particles, 64 Mpc/h). Columns are shells that end at the given fraction
of the particle Nyquist wavenumber. The last column is the rms difference from the
linear force over all particles, divided by the rms linear force (mean of two
realizations).

| mesh cells per particle spacing | `deconvolve_cic` | 0.22 | 0.41 | 0.66 | 0.84 | 1.00 | rms error |
|---|---|---|---|---|---|---|---|
| 1 | false | 0.96 | 0.86 | 0.63 | 0.36 | 0.20 | 0.19 |
| 1 | true | 1.00 | 1.00 | 0.99 | 0.93 | 0.88 | 0.29 |
| 2 (examples) | false | 1.01 | 1.05 | 1.12 | 1.18 | 1.19 | 0.13 |
| 2 | true | 1.63 | 2.57 | 4.02 | 5.18 | 5.25 | 2.5 |
| 4 | false | 1.00 | 1.00 | 0.99 | 0.96 | 0.90 | 0.06 |
| 4 | true | 0.54 | 0.26 | 0.16 | 0.17 | -0.15 | 1.3 |
| exact pair force | | 0.99 | 0.97 | 0.92 | 0.84 | 0.75 | 0.06 |

Use `false` with two or more cells per spacing, or TreePM.

The exact force between the particles (last row) is itself below linear theory,
because the particles sit on a lattice; see [particle number](#particle-number). A
mesh of four cells per spacing softens the force between neighbours and is
therefore closer to linear theory.

A shell averages over the directions of the waves. With `true` at one cell per
spacing, the linear response in the last shell runs from 0.05 along a mesh axis to
2.0 along a body diagonal, so the force as a whole is less accurate than with
`false` although every shell looks better.

On a force mesh that does not divide the particle lattice, which includes every
finer mesh, the periodic images of the lattice appear as additional density
waves, and `deconvolve_cic = true` amplifies them. A pure-PM run on a finer mesh
refuses `deconvolve_cic = true` when it starts from generated initial conditions or
from a file of `hyowon_make_ic`. To study the error or to repeat an earlier run,
permit the start with `--set gravity.allow_amplified_lattice_images=true`; a restart
does not need that. A start from a snapshot that a run wrote is not refused, even if
its particles are still close to the lattice; use `deconvolve_cic = false` there too.

With `deconvolve_cic = false`, two cells per spacing overestimate the early force
at small scales; when those scales matter, use four and test convergence. A mesh
only slightly finer than the lattice can be worse than an equal one, most of all
in a large box, where the displacements are a smaller part of the spacing. The
table gives the rms position difference from TreePM relative to that of equal
meshes (32^3 particles from z=49 to 9, `false`, three realizations).

| mesh cells per particle spacing | 1.125 | 1.25 | 1.5 | 1.75 | 2 | 4 |
|---|---|---|---|---|---|---|
| 64 Mpc/h | 2.1 | 2.7 | 1.6 | 0.7 | 0.7 | 0.3 |
| 250 Mpc/h | 4.4 | 6.2 | 1.6 | 1.0 | 1.1 | 0.5 |

With `true` on equal meshes the difference was 1.8 times as large in the first
box and 3.4 times in the second, although the power up to three quarters of the
particle Nyquist wavenumber was closer to that of TreePM.

A pure-PM run prints a note with `deconvolve_cic = true` on a mesh with as many
cells as the lattice or one that does not divide it, and with `false` on a mesh
between 1 and 1.75 times the lattice. TreePM always deconvolves, but its force
split suppresses the images: at two cells per spacing its values were those of
the exact force within 0.01.

The cutoff of the tree matters on a lattice start too, because neighbours at the
same distance contribute errors that add up. The tree leaves out 1.8 % of the
pair force just beyond the cutoff with `cutoff_multiplier = 4.5`, 0.6 % with 5
and 0.04 % with 6. With four mesh cells per spacing and
`split_scale_cells = 1.25`, a multiplier of 4.5 ends the tree 0.008 spacings
inside the twelve neighbours at 1.41 spacings. Only those that have moved closer
then enter the tree sum, which makes the force too strong, mostly near the
particle Nyquist wavenumber. With displacements far below 0.008 spacings none
enters, and the force is too weak. The table gives the largest error of the force
up to 0.92 of that wavenumber.

| rms displacement in particle spacings | multiplier 4.5 | 5 | 6 |
|---|---|---|---|
| 0.13 (48^3 particles in 64 Mpc/h at z=49) | +3.3 % | 0.3 % | 0.2 % |
| 0.09 (32^3 particles, as in the first table) | +5.6 % | 0.4 % | 0.6 % |
| 0.04 | +14 % | 1.3 % | 1.5 % |
| 0.02 | +17 % | 1.9 % | 2.0 % |
| 0.005 | -2.4 % | 2.3 % | 2.5 % |

For the particles of the first row, this split radius and 4.5 raised the power near
that wavenumber by 1 to 2 % at z=11. The volume inside the cutoff, and with it
roughly the number of pairs, is 1.4 and 2.4 times as large with 5 and 6.

### Choosing mesh and timestep

Refine the force mesh and `time.delta_ln_a` together. A finer mesh or a smaller
softening length resolves denser clumps, whose particles move further per
step in units of the resolution. With too long a step, refining space alone can
make results disagree more, or agree by cancellation.

The table compares z=0 matter power for 128^3 particles in a 64 Mpc/h box
(PM, one realization started at z=49). Entries are the largest difference over
all complete shells up to half the particle Nyquist wavenumber (3.1 h/Mpc).

| `delta_ln_a` | mesh 256^3 vs 512^3 | mesh 512^3 vs 1024^3 |
|---|---|---|
| 0.04 | 1.7 % | 4.6 % |
| 0.02 | 6.8 % | 1.5 % |
| 0.01 | 7.5 % | 2.4 % |

At 0.01 the difference falls with each refinement, as it should, but it is
not yet below 1 % at the highest wavenumbers. The 1.7 % entry is a
cancellation of mesh and timestep errors. Going from a step of 0.04 to 0.01
changed the power by 3 %, 11 % and 17 % on the three meshes.

Every run that takes a step prints the largest distance a particle moved in one
step, before periodic wrapping (`Peak pre-wrap KDK drift`). With
`diagnostics.write_diagnostics = true` it is also recorded as
`max_kdk_drift_displacement`, with its ratios `max_kdk_drift_over_mean_spacing`,
`max_kdk_drift_over_pm_cell` and, for TreePM, `max_kdk_drift_over_softening`.
In small runs (64^3 particles with PM, 32^3 with TreePM, one particle per
(Mpc/h)^3, power up to half the particle Nyquist wavenumber) the timestep error
followed these numbers:

| Solver | Largest drift per step | Timestep error in P(k) |
|---|---|---|
| PM | about 2 cells | 0.3 % |
| PM | about 4 cells | 1.4 % |
| TreePM | about 3 softening lengths | 0.04 to 0.24 % |
| TreePM | about 6 softening lengths | 1.4 to 2.4 % |

Use this as a starting point and repeat the run with half the step. These
numbers do not cover larger wavenumbers or other cosmologies. Halo centers need
shorter steps than the power spectrum, and softening and two-body relaxation
change them too: treat at least the inner 3 to 4 softening lengths of a profile
as unresolved.

### Particle number

Averaged over directions, waves near the particle Nyquist wavenumber `k_Ny` grow
too slowly on a particle lattice, until neighbouring particles have moved
relative to each other by a sizeable part of the spacing. Neither a finer mesh
nor a shorter step removes this. The table gives how far the matter power of
48^3 particles was below that of 96^3 with the same initial waves (TreePM,
64 Mpc/h, mesh 384^3, `theta = 0.4`, `cutoff_multiplier = 6`, 2LPT from z=49,
`delta_ln_a = 0.02` to z=3 and 0.01 after it, one realization, no shot-noise
subtraction).

| k / `k_Ny` of 48^3 | z=11 | z=3 | z=1 | z=0 |
|---|---|---|---|---|
| 0.10 | 0.3 % | 0.4 % | 0.3 % | 0.2 % |
| 0.23 | 1.4 % | 2.1 % | 1.3 % | 1.0 % |
| 0.51 | 6.2 % | 7.9 % | 3.7 % | 3.0 % |
| 0.75 | 12.3 % | 12.4 % | 4.8 % | 3.4 % |

At z=11 the linear theory of a displaced lattice
([Joyce and Marcos](https://arxiv.org/abs/0704.3697), for a matter-dominated
expansion) gives 0.3, 1.4, 6.4 and 13.1 % for the same shells. So the cause is the
lattice and not the force calculation: the exact pair force is too weak there
(see the [table above](#force-accuracy-on-a-lattice-start)). Other N-body codes
that start from a lattice share the error, and a comparison with them does not
show it.

The full error is larger than the table shows. The 96^3 run has it too, at the
same fraction of its own `k_Ny`: relative to a continuous fluid the theory gives
0.4, 1.9, 8.5 and 17.3 % for 48^3 at z=11. At low redshift, small-scale power
that does not follow the 96^3 run fills part of the gap. The part that does follow
it, from the cross spectrum, was low by 6.6 % at z=1 and 5.9 % at z=0 in the last
row. A step of 0.02 to the end raised the entries of that row by 1.3 percentage
points at both epochs. The columns after z=11 hold for this spacing of 1.33 Mpc/h.

In pure PM the mesh softens the force between neighbours, which hides part of the
error: with 96^3 particles at z=11 and 0.38 of their `k_Ny`, the power was 2.9 %
above that of TreePM with four mesh cells per spacing and 0.6 % with eight. With PM
on the same 384^3 mesh the entries of the table changed by less than 0.7 percentage
points.

Compare two particle numbers from one IC map (same box, seed,
`ic.mesh_per_dimension` and `ic.max_mode_per_axis`; see
[Projected 2LPT, IC mesh and lattice](#projected-2lpt-ic-mesh-and-lattice)) at the
epochs of interest. A later start shortens the phase of slow growth but increases
the error of 2LPT.

### TreePM softening

To try TreePM, replace the entire `[gravity]` section of the quick start with
the following example. Its small mesh is for checking the workflow only.

```toml
[gravity]
solver = "TreePM"
softening_kernel = "wendland_c2"
softening_comoving_Mpc_h = 0.8
theta = 0.0
split_scale_cells = 0.75
cutoff_multiplier = 4.5
```

The mesh part compensates both CIC deposition and gather. The split radius is
`r_s = split_scale_cells L / box.pm_mesh_per_dimension`, and
`r_cut = cutoff_multiplier r_s` must be smaller than `L/2`. Zero `theta`
opens the tree to direct short-range pairs. With a larger value the particles
of a distant [tree node](#treepm-opening-angle-and-node-expansion) act together.

The comoving length `eps` (`gravity.softening_comoving_Mpc_h`) is
Plummer-equivalent: the unsplit potential per
unit test mass at the origin is `-G m / eps` for all three kernels.

| `gravity.softening_kernel` | Radius H beyond which the target is Newtonian |
|---|---|
| `plummer` | No finite radius |
| `wendland_c2` | `3 eps` |
| `cubic_spline` | `2.8 eps` |

Both compact kernels require `H < r_cut`. Their conventions follow the
[SWIFT gravity kernels](https://github.com/SWIFTSIM/SWIFT/blob/v2026.04/src/kernel_gravity.h).
Inside the cutoff the tree adds the softened pair force minus the long-range
Newtonian force. The corresponding potential correction is shifted to zero
at the cutoff. The force generally jumps there. Outside it the mesh alone
remains. For Plummer the omitted correction can change sign and its relative
magnitude decays algebraically at large radii.

Vary the split scale and the cutoff as well as the mesh and softening in
convergence studies. The split scale in cells sets the error of the mesh part.
With 32^3 particles in 32 Mpc/h on a 64^3 mesh at z = 1, `theta = 0` and a cutoff
of 4.5, the rms force error was 0.8 % at 0.75 cells, 0.15 % at 1.25 and 0.04 %
at 2.

For a new run `wendland_c2` is recommended: its force law is exactly Newtonian
from `3 eps` on, while Plummer's is still 2.3 % too weak at `8 eps`.

A snapshot can seed a new run with a different kernel; resuming a checkpoint
requires the original one. v0.1.2 used Plummer without the key and monopole nodes,
so repeating or restarting such a run needs `softening_kernel = "plummer"` and
`tree_multipole = "monopole"`.

### TreePM opening angle and node expansion

The tree walk skips a node that lies wholly beyond `r_cut`. It uses a node of
side `l` as a whole if the node lies wholly within `r_cut`, does not hold the
particle, and has its center of mass farther from the particle than `l / theta`
plus the offsets of that center from the middle of the node along the three
axes, added up. It opens every other node, at `theta = 0` all that it does not
skip. `gravity.tree_multipole` chooses the force of a node that is used as a whole:

- `second_moment` (default): that of its mass at its center of mass, plus the
  term of its second moment of mass about that center,
  `S = sum m_a d_a d_a^T`. At a given distance the error of a node's force falls
  with the third power of `l`. The tree needs 24 more bytes per node, which
  was 36 bytes per particle in the test below.
- `monopole`: that of its mass alone. The error falls with the second power.
  This was the only choice up to v0.1.2.

The expansion includes the softening of all three kernels and the force split.
The table gives the rms difference from an Ewald sum in percent of the exact
force, and the CPU time of the tree walk on four threads relative to the first
row. It holds for 14,504 particles, one in 61, of a 96^3 run at z=0 in 64 Mpc/h
(384^3 mesh, `split_scale_cells = 1.25`, `cutoff_multiplier = 4.5`,
`wendland_c2`, `eps = 0.025` Mpc/h). R is the radius that holds 200 times the
mean density around a halo of at least 100 particles.

| `tree_multipole`, `theta` | Within R/4 | To R, and other group members | Elsewhere | CPU time |
|---|---:|---:|---:|---:|
| `monopole`, 0.5 | 0.522 | 0.651 | 0.373 | 1 |
| `monopole`, 0.25 | 0.186 | 0.405 | 0.273 | 1.30 |
| `second_moment`, 0.5 | 0.185 | 0.392 | 0.264 | 1.06 |
| either, 0 | 0.171 | 0.386 | 0.262 | not measured |

What remains at `theta = 0` comes from the mesh and the force split. The part
of the tree alone, measured against `theta = 0` over all particles, falls from
0.39 to 0.05 % at `theta = 0.5`. This is one snapshot; test the convergence in
`theta` for your own resolution.

TreePM snapshots record `second_moment` in the attributes `PhysicsFingerprint` and
`RunMetadataJson` of `/Config`, and readers refuse a snapshot in which the two
disagree. A TreePM snapshot without the record comes from `monopole`. A checkpoint
holds only a hash of its settings and continues only with the choice that it was
written with.

## Analysis semantics

Optional analysis products require explicit numerical settings; run
`build/hyowon_analyze --help` for the options. The output directory must not
exist yet; its parent must exist. CSV headers give the units and settings. An
analysis that would write a number that is not finite ends with an error instead.

| File | Written with |
|---|---|
| `analysis_pk.csv`, `analysis_build_provenance.json` | every run |
| `analysis_field_cross.csv` | `--cross-snapshot`, `--cross-mesh` |
| `analysis_phase_space_cross.csv` | the same and `--cross-phase-space-summary` |
| `analysis_bispectrum.csv` | `--bispectrum` and its two settings |
| `analysis_tidal_web.json` | `--tidal-web` and its two settings |
| `analysis_fof_candidate_all.hdf5` | `--fof-linking-length-b`, `--fof-min-particles` (not `--skip-halos`) |
| `analysis_fof_candidate_shapes.csv` | FoF, `--write-shapes` and the three `--shape-*` settings |
| `analysis_fof_candidate_hmf.csv`, `analysis_fof_candidate_xi.csv` | FoF and the `--hmf-*` or `--xi-*` settings |
| `analysis_pair_links.json` | FoF and `--progenitor-snapshot` (an earlier snapshot of the same run) |
| `analysis_density_peaks_all.csv`, `analysis_deblended_hosts_all.csv`, `analysis_standard_so.csv`, `analysis_standard_so_derived.csv`, `analysis_halo_membership_views.hdf5` | FoF, `--standard-so` with its three settings (`--fof-min-particles` above `--peak-density-k-neighbors`) and the three `--shape-*` settings |

For example, halos with spherical-overdensity masses, shapes, spins and `Vmax`:

```sh
build/hyowon_analyze snapshot.hdf5 --output-directory halos \
  --field-mesh 64 --bins 12 \
  --field-interlacing interlaced --field-shot-noise raw \
  --field-max-k-fraction-nyquist 0.5 \
  --fof-linking-length-b 0.2 --fof-min-particles 20 \
  --standard-so --peak-density-k-neighbors 16 \
  --deblended-min-particles 20 --peak-saddle-merge-ratio 0.5 \
  --shape-tensor reduced --shape-max-iterations 100 \
  --shape-convergence-tolerance 1e-3
```

- HMF and two-point-correlation products describe the retained FoF-candidate
  catalogue. Named `M200m`, `M200c` and `Mvir_BN98` measurements use retained
  density-peak seeds; their apertures may overlap and do not define a complete
  distinct-host/subhalo catalogue. The mass function accepts masses from 1e-100 to
  1e100 Msun/h, the two-point correlation radii up to `L/2`.
- Density-peak seeds come from a fixed-neighbour density estimate: the mass of a
  particle and its `k` nearest neighbours over the volume within the distance to
  the `k`-th neighbour. Where that distance exceeds half the box, which needs a
  group that spans the box, the volume is that of the periodic ball (the part of
  the sphere inside the cube of side `L` around the particle). Saddles between
  basins are taken from the densest down, and two groups of basins merge when the
  saddle density is at least `--peak-saddle-merge-ratio` times the lower of their
  two current peak densities. Products record this rule as `saddle_merge_rule`.
- SO masses include all geometric members without a gravitational unbinding
  step. Inspect `crossing_resolved` before using a radius or mass. The search
  stops at `L/2`; an unresolved crossing need not be caused by that limit.
  The crossing search uses one thread per center, up to the number of analysis
  threads. With `--analysis-memory-budget-gib` it uses only as many as fit if
  every aperture held every particle, and stops if not even one fits.
- `Vmax` uses the unsoftened enclosed mass at each positive shell radius,
  with no minimum particle count per shell. A single close neighbour can
  dominate a poorly resolved aperture. The physical radius enters the speed;
  the reported radius is comoving.
- The reduced tensor gives no shape for a group whose metric is or becomes flatter
  than `c/a` = 1e-9, such as three members about their center of mass.
- A shape that was not computed, or has `c/a = 1`, has no triaxiality. Ignore the
  zero placeholder when `triaxiality_defined=0`.
- `--analysis-memory-budget-gib` checks the memory of the particle columns of each
  input before loading it, and limits the workspace of the SO crossing search. It
  does not limit the memory of the process, which
  also holds the FFT meshes; the T-web holds six real fields on a mesh of
  `--field-mesh` cells per side at once.
- A FoF center is the point of the periodic box with the smallest mass-weighted sum
  of squared distances to the members (the Fréchet mean). It can differ from a
  density peak or potential minimum. If that point is not unique (possible only for
  groups that span the box), the analysis stops with an error.
- Bulk momenta, velocity dispersions, angular momenta and RMS radii of halos are
  summed exactly and rounded once.
- FoF links and aperture membership are exact for the stored binary64 positions:
  where rounding could change the comparison of a periodic distance with the
  linking length or radius, exact integer arithmetic decides. SO shells are
  ordered in the same way, but the crossing radius itself is rounded. Exact
  membership does not imply physical convergence.
- Pairwise particle-ID overlap links connect the FoF groups of two snapshots of
  the same run; they are not a full merger tree. The program checks that the
  cosmology and particle setup of the two files agree and that the progenitor is
  earlier. It cannot check that equal IDs are the same particles.
- Equilateral-shell bispectra require uniform-mass particles.
  The bispectrum uses one CIC grid. `B_corrected` divides out the primary
  window and subtracts an approximate continuum Poisson term weighted by
  triangle participation. `--bispectrum-max-k-fraction-nyquist` must be below 2/3,
  which excludes triangles that close only modulo the mesh; aliases of the signal
  and of the three-point shot noise remain. Repeat the measurement at higher mesh
  resolution before interpreting high-k bins.
- Power-spectrum, cross-correlation and bispectrum shells are logarithmic
  between `2 pi / L` and the requested fraction of the mesh Nyquist wavenumber.
  The cross comparison uses the shell edges of `--field-mesh` also on
  `--cross-mesh`, so its mode counts and means can differ from those of
  `analysis_pk.csv`. Which modes a shell holds depends on the mesh, the fraction
  and the number of shells, not on the box size.
- The T-web classifies the CIC overdensity mesh, optionally smoothed with a
  Gaussian, without deconvolution or interlacing. The class of a cell is the
  number of eigenvalues above the threshold, counted exactly for the computed
  tensor. On an even mesh the mixed derivatives leave out the modes in which either
  axis is at the Nyquist mode.
- The Bullock spin of a named aperture is a measurement only where
  `spin_status=computed`. An aperture with exactly one member has no angular
  momentum about its own position and velocity: it is written with
  `spin_status=single_member_aperture`, `spin_computed=0` and
  `bullock_lambda=0`.
- Power-spectrum shot-noise subtraction removes the CIC-aliased Poisson term of
  the selected estimator. With `x_i = k_i h / 2` for cells of side `h`, it is
  `shot_noise_reference` times `Π S(x_i)` for a single grid and times
  `[Π S(x_i) + Π A(x_i)] / 2` with interlacing, where `S = 1 - (2/3) sin²x` and
  `A = cos x (1 - sin²x / 6)`. The subtraction is meaningful only when particles
  sample the field as a Poisson process; a lattice start is not one.
- With an even `--field-mesh` M and `--field-max-k-fraction-nyquist 1`, the top
  shell can include the three axial Nyquist modes. A single grid cannot tell their
  `+M/2` and `-M/2` images apart, so their power depends on the phase of the wave;
  interlacing removes the opposite image. A fraction below 1 excludes these modes
  of `--field-mesh`, but a `--cross-mesh` of exactly that fraction of M still
  includes its own.

## Diagnostics

With `diagnostics.write_diagnostics = true` a run records memory use, force
balance and Layzer–Irvine quantities. In pure PM the centered-gradient force is not
exactly the gradient of the reported CIC potential energy with respect to the
particle positions, so the Layzer–Irvine `residual` includes more than timestep
error. A pure-PM run therefore also estimates the work of this difference, with a
trapezoid in `ln a` over the measured epochs; `closure_residual` is `residual`
minus that work. TreePM runs report no work measurement. `ratio`,
`integrated_work_ratio` and `closure_ratio` divide the absolute value of their
quantity by the larger of `|kinetic_energy|` and `|potential_energy_pair|` at the
end of the interval; `null` means that both vanish there and the quantity does
not. No threshold is applied to any of these values. End-of-run diagnostics are
written after the final snapshot, so a failure to write them cannot cost the
final snapshot; the run still exits with an error.

In `memory_timeline.json` the samples of a force calculation (`force_entry` to
`post_force`) carry the step and scale factor of the particle positions, which the
velocities reach only with the second kick.

The Layzer–Irvine integral uses a trapezoid in `ln a`, so the residual also
contains the errors of that quadrature, of the mesh, of the tree nodes and of the
measured energies.

With `diagnostics.cadence_steps = n`, energies and force balance are measured at
the start, after every step whose number is a multiple of `n`, and after the
last step. The particles do not change, and a restart may use another value. Step
numbers count from the start of the run, so a restarted run with the same `n`
samples the same steps. Its integral starts again at the restart, and a restart
from the last step records no interval. The timeline records `n` as
`sample_cadence_steps` and the run metadata as `diagnostics_cadence_steps`. The
trapezoid joins the measured epochs only, so its error grows with their distance
and is part of `residual` and `closure_residual`. In a PM run with 32^3
particles in 64 Mpc/h on a 64^3 mesh from z=49 to 0 in 196 steps, the largest
`closure_residual` was 0.06 %, 0.7 % and 8 % of the larger of the kinetic and the
potential energy for `n` = 1, 5 and 20.

The `TREEPM_RUNTIME_DIAGNOSTIC` line of each measured force refresh reports the
kernel, `tree_multipole` and the maximum elapsed seconds across ranks for the mesh
force and energies with the release of their grids (`pm_seconds_max`), tree
construction (`tree_build_seconds_max`) and the remaining short-range work
including synchronization (`short_completion_seconds_max`).
Different ranks may set each maximum; the sum is not a measurement of total wall
time. `traversal_exact_pairs_evaluated` counts the particle pairs that the
force calculation summed directly, each direction separately.
`short_range_pairwise_exact` is true if no tree node was used as a whole; it does
not describe the accuracy of the force.

A run on more than one rank prints at its end one `RUNTIME_PHASE_TIMING` line per
phase, with the number of calls and the seconds of the fastest and the slowest
rank.

## Output files and failures

A snapshot holds one species. Particle data are binary64 and the IDs `uint64`.

| HDF5 path | Content |
|---|---|
| `PartType1/Coordinates` | Comoving positions in `[0, L)`, Mpc/h |
| `PartType1/Velocities` | Peculiar velocities, km/s (without the `sqrt(a)` of the Gadget format) |
| `PartType1/ParticleIDs` | IDs that stay the same throughout a run |
| `Header/MassTable[1]` | Particle mass, 1e10 Msun/h; 0 if the masses are in `PartType1/Masses` |
| `PartType1/Masses` | Per-particle masses, 1e10 Msun/h; present when `MassTable[1]` is 0, even if all are equal |
| `Header/Time`, `Header/Redshift` | Scale factor and redshift |

Each output file, and the output directory of `hyowon_analyze`, is written
inside a private hidden directory next to its destination (`.hyowon-stage.*`,
mode `0700`), flushed to disk and then renamed to its final name, so it is never
visible half written. A run directory is always new, and every file in it is
written once, except `run_metadata.json`: its first version is written when the
initial state is ready, the final one when the run completes. `hyowon_make_ic
--overwrite` replaces an existing IC file once the new one is complete; an old
file at the `--evidence` path is removed just before and written anew
afterwards. A hidden directory left by a killed process can be deleted. Outputs
get the mode of any new file or directory under the process umask.

On filesystems without an atomic no-replace rename (NFS, Lustre), the final name
is first created empty, which fails if it exists, and the finished file or
directory is then renamed over it; one note says so. A process killed between
the two calls leaves an empty file or directory under the final name; remove it
before a rerun. The entry in the containing directory is flushed after the
rename; if that fails, the program stops with an error although the output is
already visible. A containing directory that the process may write to but not
read cannot be flushed, which is reported in one note.

The run directory is `output.root_directory/output.run_label`. The label is used
verbatim and must be a single directory name: no `/`, no control characters, not
`.` or `..`. An empty label selects an automatic name built from solver, box side
rounded to 1 Mpc/h, particles per dimension, mesh and, for generated ICs, the seed
(`_snapshot` for a snapshot IC). With `output.timestamped_run_directory = true` a
UTC timestamp comes first, and `_001`, `_002` and so on is added if the name is
taken. Otherwise an existing directory is refused. Paths are resolved as the
filesystem resolves them: `..` after a symbolic link names the parent of the link
target. A run directory holds:

| Path | Content |
|---|---|
| `snapshots/snapshot_<i>.hdf5` | One for each value of `output.snapshot_scale_factors`, numbered from 0, and one of the final state if the list does not end there. A resumed run writes only those after its checkpoint, with the same numbers |
| `checkpoints/restart_step_<n>/` | [Checkpoints](#restart) |
| `run_metadata.json`, `build_provenance.json` | Settings of the run and identity of the build |
| `diagnostics/initial_conditions.json` | Measurements of the initial conditions, if the run generated them |
| `diagnostics/runtime_diagnostics.json`, `diagnostics/layzer_irvine_timeline.json`, `diagnostics/memory_timeline.json` | With `diagnostics.write_diagnostics = true`: summary, energies and memory use |
| `diagnostics/execution_provenance.json` | Ranks, nodes, threads, CPUs and MPI library version of the run, as seen at start-up |

If a run stops before it writes any file, for example in restart verification or
IC reading, it removes its run directory, so the same `output.run_label` can be
used again. After a later error the directory stays, and the files in it are
complete. The last file of a run is the record of its execution,
`diagnostics/execution_provenance.json`. If only that cannot be written, the
program warns and succeeds.

A failed HDF5 call names the failing HDF5 function with the error number that
the driver reports (for example `errno=28, No space left on device`), or else
with HDF5's description. HDF5 itself refuses to open a file on an NFS mount
whose lock manager cannot be reached (`errno=37, No locks available` on Linux);
set `HDF5_USE_FILE_LOCKING=FALSE` there, and let no other program write to those
files. If, without FFTW-MPI, the force mesh cannot be allocated, the error gives
its size.

Under MPI the ranks agree at the end of each stage whether it succeeded. If it
did not, each failing rank stops with its own error message, and the other ranks
with that of the lowest failing rank and its number. A failing rank waits for the
others, which may still be computing. If they do not arrive within 60 seconds,
for example because they are in a collective call that needs the failing rank, it
prints the stage, its rank and the cause and ends the job. An error raised by MPI
itself ends the job at the failing call. When a job is ended this way, an empty
run directory can remain.

## Native artifacts and provenance

`config_file_sha256` identifies the exact TOML bytes. `effective_config_sha256`
includes the file digest and the accepted `--set` arguments. Each field is
prefixed with its decimal byte length and a colon. The fields are
`hyowon-effective-config-v1`, the lowercase hexadecimal file digest, then
triples of dotted key, schema type and original argument value sorted by key.
Reordering overrides leaves the hash unchanged; `0.7` and `7e-1` are different
spellings and change it.

Native snapshot particle datasets are stored contiguously, without chunking,
compression or external storage, and readers require that layout: they check it,
and that the file holds every byte of each dataset, before allocating particle
memory. A copy that a tool has chunked or compressed is therefore refused by the
simulator and the analyzer until it is rewritten with contiguous, unfiltered
datasets.

HDF5 objects are written without creation or modification times. Compare physical
fields by particle ID rather than expecting identical file bytes.

`--version` and the recorded build provenance give the Git commit, tree and state at
build time, which read `unbound` for a source archive, and `source_digest`, a
SHA-256 over the files below `app`, `include` and `src`. Only the digest tells
archives or local edits apart, and only by these files, not by the build files, the
compiler or its options.

### FFTW wisdom cache

Serial FFTW uses `FFTW_ESTIMATE` when `HYOWON_FFTW_WISDOM_DIRECTORY` is unset.
It selects plans without timing alternatives. Explicit wisdom uses
`FFTW_MEASURE`, allowing measured plans to be reused. Distributed FFTW-MPI
always uses `FFTW_ESTIMATE`. Plans can differ between builds, execution settings
and wisdom selections, and their results then differ at rounding level.

Set the variable for long runs on large meshes, where estimated plans can be
slower. On two Intel Macs, six steps with 128^3 particles on a 512^3 mesh took
12 and 17 seconds with estimated plans and 8.5 and 11 seconds with measured
ones. Measuring them added 36 seconds to the first run. With a 256^3 mesh the
difference was about 10 % there, but estimated plans made each step a third
longer on an eight-core AMD machine under Linux.

The variable must name an existing absolute directory (anything
else stops the run when it plans its first FFT), and runs that share that
directory reuse the same plans. A file is written once and never replaced; a run
that finds a file published by another run while it was planning discards its
own plans and plans again from that file. The file name holds the mesh size, the
thread count and a digest of the FFTW libraries and their planner configuration,
so programs with another FFTW or another thread count use their own files, and
the IC generator, simulator and analyzer can share a directory. A file that FFTW
does not accept, or that does not cover the transforms of the run, is an error:
remove it to plan again. Cache files of v0.1.x are not read.

For matched comparisons keep `plan_representation_sha256` and `wisdom_sha256`
from `fftw_planning_records` in the run metadata.
