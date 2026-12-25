# HYOWON architecture

This page describes how the programs are put together, for readers of the source.
The [user guide](user_guide.md) describes what they do and how to set them up.

## Programs and libraries

```mermaid
flowchart LR
    Run["hyowon"] --> Core["hyowon_core"]
    IC["hyowon_make_ic"] --> Core
    Analyze["hyowon_analyze"] --> Analysis["hyowon_analysis"]
    Analysis --> Core
    Analysis --> Boost["Boost headers"]
    Core --> Libraries["HDF5, FFTW, toml++; optional: OpenMP, MPI, FFTW-MPI"]
```

`hyowon` runs a simulation, `hyowon_make_ic` writes initial conditions and
`hyowon_analyze` measures snapshots. They link two static libraries, which
[project.cmake](../cmake/project.cmake) defines. Before the programs are built,
[capture_source_provenance.cmake](../cmake/capture_source_provenance.cmake)
writes the Git state and a digest of the program sources into a header;
`--version` prints them.

## Start of a run

```mermaid
flowchart TD
    Load["Read the configuration on every rank"] --> Agree["Compare program, configuration and step table between ranks"]
    Agree --> Directory["Create the run directory"]
    Directory --> Start{"Start from"}
    Start -->|"generated ICs, one rank"| Generate["LPT on the particle lattice"]
    Start -->|"native snapshot"| Read["Snapshot reader"]
    Start -->|"--restart"| Restart["Checkpoint reader"]
    Generate --> Domains["Domains and ghosts"]
    Read --> Domains
    Restart --> Domains
    Domains --> Solver["Force solver"]
    Solver --> Loop["KDK steps, snapshots, checkpoints"]
```

[hyowon.cpp](../app/hyowon.cpp) makes these comparisons before it creates
anything on disk; later it writes the metadata of the run.
[SimulationRunner](../src/runtime/simulation_runner.cpp) owns the particles, the
domains and the solver and writes the snapshots, checkpoints and diagnostics.
Initial conditions are generated serially, so a new run on several ranks starts
from a snapshot. A checkpoint continues a run; an ordinary snapshot starts a new
one. [hyowon_make_ic](../app/hyowon_make_ic.cpp) generates the same particles in
one process and writes them with an optional JSON record of the generation.

## Initial conditions and time integration

- [CosmologyModel](../src/cosmology/cosmology_model.cpp) gives the expansion and
  growth of a flat background of matter and Lambda, and
  [DriftKickIntegrator](../src/cosmology/drift_kick_factors.cpp) the drift and
  kick factors.
- [LinearPowerSpectrum](../src/ic/linear_power_spectrum.cpp) parses the table,
  [RandomField](../src/ic/random_field.cpp) draws the modes with a Philox
  generator, and only modes that the
  [particle lattice](../include/hyowon/ic/particle_lattice_bandlimit.hpp) can
  represent are kept. The [displacements](../src/ic/lpt_displacement.cpp) are
  1LPT or projected 2LPT.
- [ParticleStore](../include/hyowon/core/particle_store.hpp) holds the comoving
  positions, the momenta per unit mass `p = a v` with the peculiar velocity `v`,
  the IDs, accelerations when allocated, and masses when stored per particle
  (even if equal). Each stored component has its own array.
- [TimeStepper](../src/time/time_stepper.cpp) holds the boundaries of the steps,
  which include the snapshot epochs.
  [LeapfrogIntegrator](../src/time/leapfrog_integrator.cpp) advances all
  particles with the same kick-drift-kick steps.

## Gravity

```mermaid
flowchart TD
    Particles["Owned particles"] --> Domain["With MPI: migration and ghost exchange"]
    Domain --> Kind{"gravity.solver"}
    Kind -->|PM| PM["Mesh force: discrete Green function, centered gradient"]
    Kind -->|TreePM| Long["Mesh force: Gaussian filter, spectral gradient"]
    Long --> Tree["Octree: short-range forces of particles and nodes"]
    PM --> Force["Accelerations of the owned particles"]
    Tree --> Force
```

[PMSolver](../src/gravity/pm_solver.cpp) and the mesh part of
[TreePMSolver](../src/gravity/treepm_solver.cpp) share the CIC
[deposit](../src/mesh/mass_assignment.cpp), the FFTs and the interpolation to the
particles. Without FFTW-MPI every rank holds the whole mesh, and the densities of
the ranks are added. With FFTW-MPI,
[DistributedPMSolver](../src/gravity/distributed_pm_solver.cpp) holds one slab per
rank and exchanges the planes at its edges: of the density after the deposit, then
of the potential for PM or of the force for TreePM. Each rank deposits only the
particles that it [owns](../src/domain/domain_decomposition.cpp); its
[tree](../src/gravity/octree.cpp) also holds the
[ghosts](../src/domain/ghost_exchange.cpp): particles of other ranks that can lie
within the cutoff.

[Pair forces](../include/hyowon/gravity/binary64_short_force.hpp) are evaluated from
polynomial tables (the pair potentials in
[force_split.cpp](../src/gravity/force_split.cpp)).
[generate_short_force_tables.py](../tools/generate_short_force_tables.py) writes
the tables and
[verify_short_force_tables.py](../tools/verify_short_force_tables.py) checks
them; neither runs with a simulation. A tree node that is not opened acts as one
such pair and, by default, through its [second moment of
mass](../src/gravity/force_split_second_moment.cpp) as well.

## Outputs and diagnostics

- A snapshot is one HDF5 file, written by rank 0
  ([serial](../src/io/snapshot_io.cpp),
  [MPI](../src/io/parallel_snapshot_io.cpp)).
- A [checkpoint](../src/io/restart_checkpoint_io.cpp) is a directory with one file
  per rank and a manifest, which is written last.
- The [run metadata](../src/io/metadata.cpp) are written after the start and
  replaced at the end. The
  [execution record](../src/io/runtime_provenance.cpp) follows; if it cannot be
  written, the run only warns.
- With `diagnostics.write_diagnostics = true`,
  [ConservationChecks](../src/validation/conservation_checks.cpp) measures the
  energies at the start, after every `diagnostics.cadence_steps`-th step (default:
  every step) and after the last, and the residual of the Layzer-Irvine equation.
  For pure PM it also measures the work of the force. The measurements do not
  change the particles.

## Analysis

```mermaid
flowchart TD
    Check["Check all snapshots of the request"] --> Read["Read the particles"]
    Read --> Field["Power spectrum; optional: cross spectrum, T-web, bispectrum"]
    Field --> FoF["FoF groups"]
    FoF --> Peaks["Optional: density peaks with M200m, M200c, Mvir, spin, Vmax, shape"]
    FoF --> Groups["Optional: mass function, correlation, shapes of the groups"]
    FoF --> Link["Optional: links to the groups of an earlier snapshot"]
    Peaks --> Publish["Publish the output directory"]
    Groups --> Publish
    Link --> Publish
```

[nbody_analyze_pipeline.cpp](../app/nbody_analyze_pipeline.cpp) runs these stages.
`--skip-halos` ends the analysis after the field stage.
[hyowon_analyze.cpp](../app/hyowon_analyze.cpp) gives the output directory its
final name only after every stage has succeeded.

## Modules

Each module has its sources in `src/<module>` and its headers in
`include/hyowon/<module>`; `core` has only headers. `app/` holds the three
programs, the start of MPI and the stages of the analysis, `tests/` the optional
tests and `tools/` the scripts for the TreePM tables.

| Module | Responsibility |
|---|---|
| `analysis` | Field and halo estimators, analysis requests |
| `config` | TOML input, parameters and their checks |
| `core` | Particle arrays, scalar and vector types, large memory mappings |
| `cosmology` | Expansion, growth, drift and kick factors, units |
| `domain` | Slab ownership, migration, ghosts, unique particle IDs |
| `gravity` | PM and TreePM solvers, force split, octree |
| `halo` | FoF, neighbour search, deblending, spherical overdensity, pair links |
| `ic` | Power-spectrum table, random numbers and modes, LPT, snapshot input |
| `io` | Snapshots, checkpoints, metadata, publication of complete files |
| `math` | Exact and compensated sums, periodic distances, quadrature, splines |
| `mesh` | CIC, FFTs, Green function, mesh energies |
| `runtime` | Runner, MPI stages, threads, scratch storage |
| `time` | Step table, KDK integration |
| `validation` | Energy diagnostics and their records |
