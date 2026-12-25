# Changelog

## 0.2.1: Stability and numerical changes

The number 0.2.0 was skipped: its tag was set on the sources of 0.1.2 by mistake
and could not be moved. Anything downloaded as v0.2.0, also from Zenodo, is 0.1.2;
its `hyowon --version` starts with `HYOWON 0.1.2`. A build of the public branch
`latest` that reports 0.2.0 has the program sources and the `source_digest` of
0.2.1.

This release retains the flat matter plus Lambda background and the global
KDK integrator. Results can change even with the same seed and FFT plans.
For paired comparisons, preserve the IC file and compare particle data by ID.
Regenerate ICs separately if the growth-rate change is part of the comparison.

### New options and output fields

- `gravity.softening_kernel` chooses the TreePM softening: `"wendland_c2"`
  (recommended), `"cubic_spline"` or `"plummer"`, that of v0.1.2. TreePM requires
  the key. Snapshots record a compact kernel; older versions do not know the
  record and should not be used to interpret them. See [TreePM
  softening](docs/user_guide.md#treepm-softening).
- `gravity.tree_multipole` chooses the force of a tree node that is not opened:
  `"second_moment"` (default) or `"monopole"`, that of v0.1.2. TreePM snapshots
  record `second_moment`, which older versions ignore; no record means `monopole`. See
  [TreePM nodes](docs/user_guide.md#treepm-opening-angle-and-node-expansion).
- `gravity.allow_amplified_lattice_images = true` permits a pure-PM start that this
  release otherwise refuses (see Input validation). It changes no force, and the
  run metadata record it when it is `true`.
- `diagnostics.cadence_steps = n` measures the energies and the force balance only
  at the start, after every `n`-th step and after the last step (default 1: every
  step). See [Diagnostics](docs/user_guide.md#diagnostics).
- Pure-PM runs release their deposition storage and force grids (not FFTW-MPI
  slabs) before snapshots, and with `memory.low_memory_checkpoints = true` also
  before checkpoint-only writes.
- With diagnostics enabled, `TREEPM_RUNTIME_DIAGNOSTIC` includes
  `softening_kernel`, `tree_multipole`, `pm_seconds_max`,
  `tree_build_seconds_max` and `short_completion_seconds_max`. It no longer has
  `schema`, `measurement_only`, `source_particles_*` (owned plus ghost particles),
  hashes of the accelerations, sizes of types and work arrays, tree depths, and
  traversal counts other than `traversal_multipole_nodes_accepted` and
  `traversal_exact_pairs_evaluated`.
- `--version` and the recorded build provenance give `source_digest`, a SHA-256
  over the files below `app`, `include` and `src`. Unlike the Git fields, a
  build from the source archive has it too. `source_capture_phase` is gone.
- The run metadata and the evidence of `hyowon_make_ic` give `config_file_sha256`
  and `effective_config_sha256`; the latter includes the `--set` arguments.
- `hyowon_analyze` can [subtract the shot
  noise](docs/user_guide.md#analysis-semantics) from an interlaced power spectrum,
  which v0.1.2 refused. The bispectrum CSV marks the continuum Poisson approximation and
  residual shot aliases. Named SO tables report unresolved counts and the
  geometric membership convention. An explicit memory budget also covers the
  particle columns of each input snapshot.

### Memory and run time

- TreePM runs are much faster. 64³ particles in 64 Mpc/h on a 128³ mesh from
  z = 19 to 15 (`theta` = 0.5, `delta_ln_a` = 0.02, two threads per core) took 14
  instead of 232 seconds on a 12-core and 19 instead of 349 seconds on a 6-core
  Intel Mac, with either choice of `gravity.tree_multipole`. The factor depends on
  the run. Tree pair forces are evaluated in binary64 from polynomial tables of
  the Gaussian split (v0.1.2: `long double`) and change at the level of the
  rounding (see Verification). The cutoff is compared in binary64 as well. v0.1.2
  used exact integer arithmetic, so a pair whose separation equals `r_cut` to
  rounding can now fall on the other side. Centers of mass are still rounded only
  once.
- The peak memory of TreePM runs without diagnostics with 64³ particles on an
  Intel Mac fell by 39 % on a 128³ mesh (145 to 88 MiB) and by 26 % on a 384³ mesh
  (1819 to 1341 MiB); that of pure-PM runs fell by 2 to 30 %. Large grids and the
  arrays of the tree use their own memory mappings on Linux and macOS, so that
  releasing them returns the memory to the system.
- The energy diagnostics of TreePM take the long-range potential from the force
  solve instead of a second mesh workspace of about 16 bytes per cell.
  `layzer_irvine_timeline.json` therefore has no `reused_force_potential`, and the
  memory timeline no `before_self_kernel` and `after_self_kernel` samples.
- Snapshots are written in batches of at most 65536 particles, which is also the
  new default of `output.snapshot_batch_particles` (v0.1.2: 1048576). MPI runs
  read snapshot ICs in such batches as well (128³ particles on two ranks: 277 to
  124 MB on the reading rank), hold fewer buffers during the force calculation
  and no longer read each snapshot back to hash it.
- `hyowon_analyze` needs less working memory per particle for density-peak
  deblending (201 to 71 bytes), FoF groups (16 to 8) and pair links (43 to 18).
  With 32³ particles the T-web peak on a 192³ mesh fell from 535 to 400 MiB.
  Without a memory budget the search for spherical-overdensity radii uses all
  analysis threads (v0.1.2: one).

### Compatibility with v0.1.2

- To repeat or restart a TreePM run of v0.1.2, set `gravity.softening_kernel` to
  `"plummer"` and `gravity.tree_multipole` to `"monopole"`. Without the first key
  the configuration is refused. Without the second a restart is refused, and a
  new run uses the more accurate tree nodes.
- TreePM cuts short-range pairs at the configured `r_cut`. v0.1.2 rebuilt the
  radius as `(r_cut / r_s) * r_s`, which can be one ulp smaller.
- An MPI build without FFTW-MPI gives the ranks blocks of `ceil(M/R)` of the `M`
  mesh planes along x, as a build with FFTW-MPI does; v0.1.2 shared them evenly.
  For some rank counts `R` the last ranks now hold no particle and add no speed,
  for example one of 5 ranks with `M = 8`.
- A native snapshot whose particle datasets are not contiguous and fully stored,
  for example a copy that was chunked or compressed after HYOWON wrote it, is
  refused; v0.1.2 read such a copy. A small crafted file could otherwise make
  `hyowon_analyze` allocate memory for particles that the file does not hold.
  Rewrite such a copy with contiguous, unfiltered datasets.
- A native snapshot or checkpoint in which an integer attribute has another width
  than HYOWON writes is refused; v0.1.2 read it. h5py stores 64 bits when an
  attribute is set to a Python integer.
- `output.run_label` names the run directory verbatim, so one with a `/` is
  refused; v0.1.2 rewrote some characters. The automatic name of a run started
  from a snapshot IC ends in `_snapshot` instead of `_seed0`.
- Paths are resolved as the filesystem resolves them. For a symbolic link
  `link`, `hyowon_analyze --output-directory link/../out` now writes beside the
  link target (v0.1.2: beside the link), and a path through a missing directory
  (`out/missing/../analysis`) is refused.
- FFTW wisdom files have new names, and files of v0.1.x are not read. The first
  run with an old directory therefore plans again.
- Records of a run: `diagnostics/execution_provenance.json` gives the name and
  version of the MPI library in `mpi_library_version` (`null` without MPI). Its
  keys `observation_phase`, `topology_scope`, `processor_*` and
  `mpi_library_version_*`, except `mpi_library_version_uniform_across_ranks`, are
  gone, and so are `integrated_source_compensation`,
  `integrated_work_compensation` and `integrated_work_resolved` in
  `layzer_irvine_timeline.json`, whose `integrated_work` is now the compensated
  sum. The entries of `fftw_planning_records` keep only `backend`,
  `planner_flags` (now `FFTW_ESTIMATE` or `FFTW_MEASURE`), `grid_size`,
  `thread_count`, `mpi_rank_count`, `fftw_version`, `plan_representation_sha256`,
  `wisdom_path` and `wisdom_publication_outcome`, and gain
  `fftw_libraries_sha256`, `planner_configuration` and `wisdom_sha256`.
  `build_provenance.json` is written before the first step, so its presence does
  not show that a run finished.
- `runtime_diagnostics.json` holds the energy residual, the force balance and the
  largest drifts. Its `runtime_*` entries are now only in
  `execution_provenance.json` and `memory_timeline.json`, and its `growth_ode_*`
  entries are gone.
- Several JSON fields that always had the same value or repeated another one are
  gone: `measurement_only`, `verdict_semantics`, `scientific_accuracy_certificate`,
  `interpretation`, `semantics`, `source_capture_phase`, `build_provenance_scope`,
  `build_parallel_hdf5_enabled`, `restart_parent_identity_*`,
  `force_energy_gradient_identity`, `*residual_interpretation` and, in the evidence
  on initial conditions, `exact_fourier_estimator`, `exact_fourier_status`,
  `particle_spectral_estimator`, `spectral_support`, `shell_binning`, `available`
  and `forward_cell_edge_determinant_requested` and `_status`. That evidence gives
  `config_file_sha256`, the name in the run metadata, for `source_config_sha256`.
- Console: the lines `RUNTIME_MEMORY*`, `MEASURE`, `[pm]`, `[scratch]`,
  `[ic] lpt_work_scratch_mode` and `Memory-saving mode` are gone, and one `[fftw]`
  line per mesh replaces several. With `diagnostics.write_diagnostics = true`,
  `memory_timeline.json` has the extremes of the memory values over the ranks. The
  `RUNTIME_PHASE_TIMING` lines give the calls (`samples`) and seconds of each phase,
  with diagnostics too, but no longer thread and node numbers. Of the cell-edge
  determinants, the summary of generated initial conditions gives only the number
  that is not positive; the evidence file has the rest. The banner no longer gives
  the number of ranks, which the line `Starting KDK leapfrog loop` has. `Peak exact
  KDK drift` is now `Peak pre-wrap KDK drift`, and the largest Layzer–Irvine
  residual is given `over current execution segment` instead of `over run`.
- Analysis files: `shot_noise_reference_kind` in `analysis_pk.csv` reads
  `box_volume_times_sum_of_squared_masses_over_squared_total_mass`; the number is
  unchanged, but the old text named the wrong ratio. The shape tables have no
  `eigensystem_certificate` and `tensor_normalization` header lines but a new one,
  `minimum_reduced_c_over_a`; `projected_displacement_evaluation` there and
  `rms_accumulation` in `analysis_phase_space_cross.csv` name simpler methods (see
  Numerics and analysis), and `svd_termination` reads
  `strictly_decreasing_offdiagonal_gram_energy`. Gone are the header lines
  `range_interpretation`, `convergence_assessment`, `study_relationship_inferred`,
  `matching_workspace*`, `particle_grid_coordinate_match`,
  `correlation_validation_basis` and `membership_materialization`, three constant
  attributes at the root of `analysis_halo_membership_views.hdf5`, and what a file
  gave twice: `evaluated_k_max` and `p_delta_numeric_policy` in
  `analysis_field_cross.csv`, the lists of shell indices in
  `analysis_bispectrum.csv`, `used_point_count`, `configured_mesh`,
  `spectral_smoothing` and the columns `effective_k_neighbors`
  and `selected_for_named_so`. The shape status `periodic_cut_locus_ambiguous`
  and the spin status `ambiguous_periodic_cut_locus` are gone: on every axis the
  members of a group or aperture are less than half a box from its center.
  `analysis_fof_candidate_xi.csv` no longer has the `dr_*` and `rr_*` columns and
  the header lines about a random catalogue, which were always zero or `none`.
  The metadata in `analysis_fof_candidate_all.hdf5` hold what the analysis knows;
  the keys that always had the same value are gone.

### Input validation

v0.1.2 accepted the following inputs. They are now refused.

- TOML booleans for numeric keys, numbers for boolean keys (`seed = true` was
  read as seed 1) and a floating-point literal for an integer key
  (`lpt_order = 2.0`).
- `--set` twice for one key, with white space before a number
  (`--set "ic.seed= -18446744073709551615"` ran as seed 1) or with a hexadecimal
  floating-point number. The decimal point no longer depends on the locale.
- A configuration that is not a regular file, for example a pipe from a shell
  process substitution, and a power-spectrum table larger than 64 MiB.
- Values far outside any use: a box outside 1e-9 to 1e9 Mpc/h, `omega_m` below
  1e-9 or a start redshift above 1e9 (all three also in a snapshot), a velocity
  component above 1e100 km/s or a particle mass below 1e-90 Msun/h in a snapshot, a
  checkpoint or generated initial conditions, a sigma8 of the latter outside 1e-9 to
  1e9, for TreePM a softening length outside 1e-9 to 1 times the box or a split
  scale below 1e-9 of it, and for `hyowon_analyze` a mass function outside 1e-100 to
  1e100 Msun/h. Inside these limits no mass, force or energy can overflow, which
  v0.1.2 checked for in many places.
- `box.pm_mesh_per_dimension` below 3, which gave an identically zero PM force.
- `gravity.deconvolve_cic = true` for a pure-PM run that starts from generated
  initial conditions, or from a file of `hyowon_make_ic`, on a force mesh finer
  than the particle lattice, unless `gravity.allow_amplified_lattice_images` is
  `true`. The deconvolution amplifies the periodic images of the lattice: with
  32³ particles in 100 Mpc/h from z = 49 to 9, the growth of P(k) near half the
  particle Nyquist wavenumber was 11 times the linear one on a 64³ mesh, 1.1
  times without it.
- A start and final redshift with the same binary64 scale factor, which gave a
  run with zero steps, and a schedule of more than 10^7 steps.
- A PM mesh for which one FFTW-MPI message would hold more than 2147483647
  numbers, for example 2048³ cells on two ranks.
- A power-spectrum table whose header gives another background with `omega_k`,
  `w0` or `wa`, or text after their value, as in `# w0 = -1 (LCDM)`. v0.1.2
  ignored these lines: from a table for w0 = -0.9 at z = 49 it generated ICs with
  sigma8 = 0.824 instead of the declared 0.8.
- A row of a power-spectrum table that is not two decimal numbers between 1e-60 and
  1e60. v0.1.2 read `0.0011.5`, two columns without a space, as k = 0.0011 and
  P = 0.5.
- A power-spectrum table in which k increases between two rows by less than a
  relative 1.5e-8. Between such rows the rounding of P decides the slope of the
  interpolating spline. In tests with 10 rows per decade and 10 digits of P,
  tables that v0.1.2 accepted changed the mean power of a shell of modes by up to
  4 %.
- A native snapshot whose recorded `z_final` is negative or not below `z_start`,
  whose `Time` lies outside that range, whose uniform particle mass, or total
  mass, disagrees with its recorded `Omega_m`, box size and particle count, whose
  `SofteningComoving` disagrees with its `RunMetadataJson`, or whose recorded
  background is not flat matter plus Lambda.
- A checkpoint that holds a mass dataset although it declares a uniform mass.
- `--standard-so` with `--fof-min-particles` not above
  `--peak-density-k-neighbors`. v0.1.2 stopped at the first group that was too
  small, after reading the snapshot.
- `--shape-convergence-tolerance 0` when no shape product is requested, and an
  empty file name after `hyowon_make_ic --evidence`. v0.1.2 ignored both.

Five checks are wider than in v0.1.2:

- `output.run_label` accepts any single directory name without control
  characters.
- The total mass of a snapshot IC may differ by 320 binary64 epsilons (relative)
  from the value for the configured `Omega_m`, box size and particle count: 64, the
  difference allowed between recorded and configured values, for the mass, for
  `Omega_m` and for each factor of `L³`. The stored masses are evolved. v0.1.2
  required the identical binary64 number.
- A native snapshot may record an IC mesh that is not a multiple of the particle
  lattice. `ic.mesh_per_dimension` still has to be such a multiple, or 0 for the
  automatic choice.
- `--cross-mesh` may equal `--field-max-k-fraction-nyquist` times
  `--field-mesh`. In v0.1.2 rounding could refuse such a mesh.
- An MPI build without FFTW-MPI also starts with more ranks than the force mesh has
  planes. The ranks without a plane hold no particle.

The power-spectrum table is read once, together with the configuration.
Configuration errors, a table that cannot be read, a negative
`ic.power_spectrum_redshift` for IC generation and an impossible step table are
now reported before a run directory is created.

### Failures and outputs

- MPI: report the cause of a failure, for most errors also the rank, for example
  `Read checkpoint rank shard failed on rank 1: Restart state identity does not
  match decoded payload`, and end the job at a failing MPI call. When one rank fails
  while the others are inside a collective call that needs it, it prints the
  stage, its rank and the cause and ends the job after 60 seconds. v0.1.2 could
  hang.
- MPI: stop before a run directory is created if the ranks were built from
  different program sources or with different FFTW options, if they compute
  different time-step tables, which can happen on nodes with unlike math
  libraries, or if they use different numbers of threads with FFTW-MPI.
- Remove the empty run directory when a run is refused before writing any
  product, so the run label can be used again.
- A malformed configuration file could crash v0.1.2 or make it read nonsense; it
  is now refused with the file name, line and column.
- A run with a very long path or label, or with more than about 20000 snapshot
  targets, no longer stops at its first snapshot: the texts that a snapshot
  records may hold 64 MiB (v0.1.2: 1 MiB).
- Write the Layzer–Irvine timeline after the final snapshot: a diagnostics
  write failure no longer prevents the final snapshot.
- Console numbers of `hyowon` have 17 significant digits except in the progress
  lines. In v0.1.2 the number format of a progress line also applied to later lines.
- A log line on standard error is written at once. In an MPI run its pieces could
  mix with other output.
- `memory_timeline.json`: the samples of a force calculation carry the step and
  scale factor of the particle positions (v0.1.2: those before the drift).
- Report the failing HDF5 function and system error (for example `errno=28, No
  space left on device`) instead of HDF5's own error-stack dump, and, without
  FFTW-MPI, the size of a PM mesh that cannot be allocated.
- Restart: report a checkpoint directory without `checkpoint.meta` as not
  committed (an interrupted write), and compare each shard's particle count
  and state digest with the manifest before allocating particle storage.
- IC generation: for a mode at the last tabulated wavenumber, the evidence
  pass of v0.1.2 could stop with "query lies outside the tabulated support".
- `hyowon_analyze`: pair links no longer fail when a group of the earlier
  snapshot has no unique periodic centre. An error raised inside the parallel
  pair-count or deblending loops is reported instead of terminating the process.
  `analysis_pk.csv` is no longer refused because of rounding in the mean
  wavenumber of a shell.
- Where `long double` is binary64 (Apple silicon, for example), v0.1.2 could
  refuse the Layzer–Irvine timeline of a correct pure-PM run, and could stay for
  ever in a time step of a few binary64 spacings, which can remain before an
  output when `delta_ln_a` almost divides the interval.
- Write valid JSON when a path or label is not valid UTF-8: such bytes become
  U+FFFD. Create JSON files with mode `0666 & ~umask`, like the HDF5 outputs
  (v0.1.2: `0600`), and the `hyowon_analyze` output directory with the mode of
  any new directory (v0.1.2: `0700`).

### Numerics and analysis

- The step table no longer ends with a step of a few binary64 spacings, and one
  more force calculation, when `time.delta_ln_a` divides the interval. With z = 127
  to 0 and `delta_ln_a` = ln(128)/100 a run of v0.1.2 took 101 steps. A remainder
  below a millionth of a step now lengthens the last step before an output. Such
  runs lose that step and change in their last digits. A checkpoint that v0.1.2
  wrote just before such a step or later is refused; the earlier ones can be
  continued.
- The growth rates `f1` and `f2` are interpolated directly, with slopes from the
  growth equations. v0.1.2 differentiated the interpolant of the growth factor,
  which amplified rounding errors between adjacent nodes. This changes generated
  IC velocities and later trajectories.
- TreePM: a tree node that is not opened also exerts the force of its second
  moment of mass, which changes runs with `gravity.theta` above 0. For 96³
  particles at z = 0 and `theta` = 0.5 the force difference from `theta` = 0 fell
  from 0.39 to 0.05 % rms, for 4 to 6 % more CPU time in the tree walk and 24
  bytes per tree node.
- MPI TreePM: select ghost particles with a lower bound of the separation that
  the tree walk computes. In v0.1.2 the rounded distance to a slab face could
  exceed the cutoff although a particle of the other rank was just inside it,
  and that rank left the pair out of its force.
- A pure-PM run prints a note when its mesh and `gravity.deconvolve_cic` can give
  a wrong force while the particles are close to their lattice. See [force
  accuracy on a lattice
  start](docs/user_guide.md#force-accuracy-on-a-lattice-start).
- FFTW plans: without a wisdom directory, serial plans use `FFTW_ESTIMATE`
  instead of timing alternatives, which could choose other plans, and so other
  last digits, in each run. Estimated plans can be slower on large meshes: see
  [FFTW wisdom cache](docs/user_guide.md#fftw-wisdom-cache). A process that finds
  a wisdom file published by another one while it was planning now plans again
  from that file, so concurrent runs share their plans.
- Power spectrum, cross-correlation and bispectrum: modes with the same integer
  `|n|²` always fall into the same shell, whatever the box size. In v0.1.2
  rounding could drop part of a sphere at the upper limit or move one across a
  shell edge: with a 24³ mesh, one shell up to the Nyquist wavenumber and
  `L = 100` Mpc/h, 24 of 7149 modes were missing.
- IC evidence (`initial_conditions.json`): the generated modes are assigned to
  their shells in the same way. v0.1.2 could count a mode on a shell edge in the
  neighbouring shell: up to 4 % of the modes in shells 9 to 14 for 32³ particles
  in 64 Mpc/h. Only modes with `0 < |n| < N/2` are counted. The particles do not
  change.
- Density-peak deblending takes saddles from the densest down and compares each
  with the current peak densities of the two groups it joins. v0.1.2 compared
  every saddle with the peaks of the two initial basins, so a chain of small
  basins could merge two well separated halos. `--standard-so` products change
  where such chains merged: with 128³ particles in a 100 Mpc/h box at z = 0, 16
  neighbours and a merge ratio of 0.5, the number of `M200c` apertures with at
  least 100 particles rose from 328 to 504, and from 321 to 404 without those
  centred inside a more massive one. Headers record the rule as
  `saddle_merge_rule`.
- Density-peak deblending: where the distance to the `k`-th neighbour exceeds
  half the box, the density uses the volume of the periodic ball instead of
  4πr³/3.
- Named spherical-overdensity apertures with exactly one member have
  `spin_status=single_member_aperture` and `spin_computed=0`. v0.1.2 wrote
  `computed` and `1` with `bullock_lambda=0`, although a single particle has
  no angular momentum about its own position and velocity.
- FoF: the cells of the neighbour grid are wider than the linking length by a
  margin that covers rounding. v0.1.2 could miss a link across the periodic
  boundary.
- T-web: count the eigenvalues above the threshold from the signs of the shifted
  characteristic polynomial, with exact arithmetic where rounding could decide.
  Where `long double` is binary64, the iterative solver of v0.1.2 could fail to
  converge for particles on a cubic lattice, which stopped the analysis.
- IC generation: a matter power spectrum tabulated to k of about 4e6 h/Mpc or
  more is no longer refused by the sigma8 diagnostic, and one tabulated to 1e6 is
  read in 0.1 seconds instead of a minute or more.
- Pure-PM diagnostics: v0.1.2 reversed the sign of the self-energy derivative of a
  particle whose scaled coordinate rounds up to the mesh extent. Forces are not
  affected.
- These results can change in their last digits: forces on a mesh whose cell count
  per axis is not a power of two; energies, force balance and their integrals;
  P(k) interpolated from a table of two rows; where `long double` is binary64,
  P(k) from any table and the drift and kick factors;
  `represented_support_sigma8_z0` (in the leading digits for a table that holds
  only large k); and most numbers of `hyowon_analyze`. In tests on three snapshots
  at z = 1 these changed by a relative 6e-15 at most, the power of the difference of
  two fields by 2e-12 and `closed_triad_integer_residual`, itself a rounding error,
  by up to its size. Reduced-tensor shapes of halos that are almost exactly flat
  changed by up to 9e-10.
- Halo shapes: v0.1.2 gave the status `solver_indeterminate` to groups flatter
  than about 1e-8, such as three members about their center of mass, and to a
  few that are almost exactly spherical, and could spend more than a minute on
  another thin group. Their shapes are now computed, except with the reduced
  tensor below `c/a` = 1e-9, where the status is `rank_deficient_reduced_metric`.
- Halo bulk momenta, velocity dispersions, angular momenta, RMS and maximum radii
  and the named-aperture Bullock spin are computed from exact sums. Where large
  terms cancel, they can differ from v0.1.2 by more than the last digits.

### Files and platforms

- Fix intermittent failures on macOS when several MPI ranks read one
  checkpoint or snapshot. HDF5 was given a `/dev/fd` name, which processes
  share; files are now opened by their path.
- On macOS, limit the TCP fragments of Open MPI to 1 GiB. With its default, a
  message of 2 GiB or more to another computer could end the job with `readv
  failed: Invalid argument`; two ranks send such messages on a 1024³ mesh. A value
  in `OMPI_MCA_btl_tcp_rdma_pipeline_frag_size` or from `mpirun --mca` is kept.
- On macOS, the MPI ranks of a node divide its CPUs when `runtime.num_threads` is
  0, as on Linux. In v0.1.2 every rank started one thread for each CPU.
- Stage each output inside a new private (`0700`) directory next to its
  destination. v0.1.2 staged it under a sibling name chosen by an existence
  check, so in a directory writable by others a planted symbolic link or a
  name collision could make a writer overwrite, or its cleanup delete, a file
  it had not created.
- NFS and Lustre: where the atomic no-replace rename is unsupported, publish
  files and the `hyowon_analyze` output directory by creating the final name
  empty and renaming over it. v0.1.2 stopped at the first output there.
- Read a snapshot on an NFS mount whose lock manager cannot be reached
  (`ENOLCK`) when `HDF5_USE_FILE_LOCKING=FALSE` turns off HDF5's own file lock.
- `hyowon_analyze` accepts an output directory whose parent is writable by group
  or others, `hyowon_make_ic` one that is a symbolic link, and `hyowon --restart`
  a checkpoint behind a symbolic link. `HYOWON_FFTW_WISDOM_DIRECTORY` and the
  scratch directory may be symbolic links, the latter may end in a slash.
- Sync newly created run, checkpoint and IC output directories, and their
  entries in the parent directory, to disk. On macOS, files and directories are
  flushed with `F_FULLFSYNC`.
- Write no creation and modification times on HDF5 objects, and label text
  attributes of checkpoints and halo catalogs as UTF-8, like those of snapshots.
- Disable HDF5's exit-time cleanup. With HDF5 1.10.10, a run that had already
  reported a failed write could then crash with SIGSEGV during exit.
- Stop at the start if arithmetic on any OpenMP thread does not round to nearest
  at full precision or flushes subnormal numbers to zero. A library loaded by the
  process can change this state.
- MPI builds on Linux: link and run a small probe against the selected HDF5 and
  shared FFTW-MPI libraries at configure time, so libraries that cannot be
  loaded together are refused there instead of at start-up.
- Link static FFTW-MPI, FFTW and MPI libraries in the order of their use, and
  find the thread functions inside a static `libfftw3`.
- Installed programs keep the directories of the HDF5 and FFTW libraries they
  were linked with (`CMAKE_INSTALL_RPATH_USE_LINK_PATH`, now `ON` by default).
- With Apple Clang, `HYOWON_OPENMP_ROOT` is the only directory searched for
  `libomp` when it is set, and every configure tests that a program compiles
  and links with what it finds there. v0.1.2 preferred Homebrew's.
- Build with Apple Clang 14 (macOS 12 SDK), and in checkout paths containing
  `[`, `]`, `?` or `*`.
- toml++ 3.5 or a later 3.x is needed. An installed one is used; otherwise the
  pinned commit is fetched, unless `-DHYOWON_FETCH_TOMLPLUSPLUS=OFF` forbids it.
  An installed 3.4 is not used. HDF5 has to be 1.10 or newer.

### Source tree

- The C++ namespace and include prefix are now `hyowon`, and preprocessor names
  start with `HYOWON_`. The names of the programs are unchanged.
- `-DHYOWON_BUILD_TESTING=ON` builds the new tests.
- `LICENSE` holds the verbatim GPL-3.0 text.
- The notes `examples/common_ic_support.md` and
  `examples/quickstart_camb/README.md` are now part of the user guide.
- Removed: the CPack source-package configuration (use the GitHub release
  archives), the duplicate `minimal_generate.toml` example (start from
  `quickstart_generate.toml`), and the Windows code paths, which were never
  documented or tested.

### Verification

Built and run on x86-64 Linux (GCC 15) and on two Intel Macs (macOS 12.7.6,
Apple Clang 14). From one v0.1.2 IC file with 32³ particles, a pure-PM run to
redshift 0 on a 64³ mesh gave the same particle data in both releases when their
FFT plans were the same. With other plans they differed by at most 2.2e-13 Mpc/h
and 4.9e-11 km/s, and so did two runs of v0.1.2, which chose its plans by timing
(2.2e-13 Mpc/h and 3.1e-11 km/s). On a 48³ mesh the releases differed by at most
5.7e-14 Mpc/h and 1.3e-11 km/s. With ICs generated by each release from one seed,
128³ particles on a 256³ mesh differed at redshift 0 by at most 2.4e-10 Mpc/h
and 2.0e-7 km/s. The new release continued v0.1.2 checkpoints of PM runs and,
with `gravity.tree_multipole = "monopole"`, of TreePM runs. The compact kernels
agree with the double-precision formulas of
[SWIFT v2026.04](https://github.com/SWIFTSIM/SWIFT/blob/v2026.04/src/kernel_gravity.h).
PM and TreePM runs on 16 ranks of the two Macs together gave the same particle
data as 16 ranks on one of them. Not tested: NFS and Lustre mounts, Apple
silicon, restarts across nodes, and more than two nodes.

`tools/verify_short_force_tables.py` checks the error bounds of all 192 intervals
of the TreePM force tables with Arb; an independent calculation in integer interval
arithmetic confirmed them. In a sample of pair forces the difference from a
`long double` calculation was at most 12 u (u = 2^-53) times the sum of the
softened and long-range forces. The pair force is their difference; where they
nearly cancel, it can have the wrong sign.

With 32³ particles in 64 Mpc/h on a 64³ mesh from z = 9, a Plummer TreePM run
(softening 0.05 Mpc/h, `theta` = 0.5, `monopole` as in all runs of this paragraph)
differed from v0.1.2 by at most 1.4e-14 Mpc/h and 2.9e-11 km/s at z = 4. Collapsed
regions amplify rounding differences: at z = 0 the change to binary64 pair forces
alone had moved the particles by 1.7e-3 Mpc/h rms and by up to 0.22 Mpc/h, 11 % of
the mean spacing. Changing the last bit of every initial coordinate does as much,
1.2e-3 to 3.5e-3 Mpc/h rms and up to 0.30 Mpc/h between seven runs of this
release. With Wendland C2 softening the rms values were 1.2e-6 Mpc/h for the
change and 8e-5 to 4.5e-4 Mpc/h for the last bit. In all these comparisons the
power spectrum at z = 0 differed by less than 3e-4 up to twice the particle Nyquist
wavenumber.

## 0.1.2: Maintenance release

Improved MPI failure handling, input admission, FFTW wisdom caching and JSON
output robustness. Preserved the pure-PM numerical scheme and native artifact
schemas.

[Release notes](https://github.com/youngjinphys/HYOWON/releases/tag/v0.1.2)

## 0.1.1: Maintenance release

Improved CIC geometry reuse, exact reductions, SHA-256 processing, checkpoint
publication and MPI failure handling. Preserved the v0.1.0 scientific model and
native artifact schemas.

[Release notes](https://github.com/youngjinphys/HYOWON/releases/tag/v0.1.1)

## 0.1.0: Paper 0 research release

First numbered public research source for Paper 0. The software version identifies
an implementation; it does not constitute a universal precision-cosmology claim.

[Release notes](https://github.com/youngjinphys/HYOWON/releases/tag/v0.1.0)
