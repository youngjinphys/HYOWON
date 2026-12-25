"""Restarts from step 3 and from the last step, the configuration and restart
identities, IC evidence, planning records, refusals and notes, and the PM and TreePM
results of v0.1.2 for the quickstart."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import h5py
import numpy as np

runner, generator, *launch = sys.argv[1:]
analyzer = Path(runner).with_name('hyowon_analyze')
src = Path(__file__).resolve().parents[1]
cfg = src / 'examples/quickstart_generate.toml'

def invoke(args, error=None):
    p = subprocess.run(args, cwd=src, text=True, capture_output=True, timeout=35)
    if (p.returncode != 0 if error is None else p.returncode <= 0 or error not in p.stderr):
        raise RuntimeError(p.stdout[-300:] + p.stderr[-1000:])
    return p.stdout

def frame(text):
    data = text.encode()
    return str(len(data)).encode() + b':' + data

with tempfile.TemporaryDirectory() as name:
    root = Path(name)
    os.environ['HYOWON_FFTW_WISDOM_DIRECTORY'] = str(root)
    invoke([generator, cfg, '--output', root/'ic.hdf5'])
    # The configured box may differ from that of the IC by rounding. The snapshots
    # of such a run record the configured box with the masses of the IC, whether
    # one for all particles or one for each. The analyzer has to read them, and
    # another run to start from them.
    explicit = shutil.copy(root/'ic.hdf5', root/'explicit.hdf5')
    with h5py.File(explicit, 'r+') as f:
        mass = f['Header'].attrs['MassTable'][1]
        masses = np.full(64, mass)
        masses[:2], masses[2] = mass/2, 2*mass
        f['Header'].attrs.modify('MassTable', np.zeros(6))
        f['PartType1'].create_dataset('Masses', data=masses).attrs['Unit'] = np.bytes_('1e10_Msun_per_h')
    box = 8.00000000000008
    minimal = src/'examples/minimal_snapshot.toml'
    later = root/'later.toml'
    later.write_text(minimal.read_text().replace('start_redshift = 9.0', f'start_redshift = {1/0.105 - 1}')
                     .replace('[0.105, ', '['))
    def start(label, ic, *more, config=minimal, error=None):
        invoke([*launch, runner, config,
                *(word for item in (f'ic.snapshot_file={ic}', f'box.comoving_size_Mpc_h={box}',
                                    f'output.root_directory={root}', f'output.run_label={label}',
                                    f'runtime.mpi_enabled={"true" if launch else "false"}')
                  for word in ('--set', item)), *more], error)
        return root/label
    for kind, ic in (('uniform', root/'ic.hdf5'), ('explicit', explicit)):
        run = start(kind, ic)
        ends = [run, start(kind + '_resumed', ic, '--restart', run/'checkpoints/restart_step_3')]
        start(kind + '_next', run/'snapshots/snapshot_0.hdf5', config=later)
        if analyzer.exists():
            invoke([analyzer, run/'snapshots/snapshot_1.hdf5', '--output-directory', root/(kind + '_analysis'),
                    *('--analysis-threads 1 --skip-halos --field-mesh 8 --bins 2 --field-interlacing single-grid '
                      '--field-shot-noise raw --field-max-k-fraction-nyquist 1').split()])
        particles = []
        for end in ends:
            with h5py.File(end/'snapshots/snapshot_1.hdf5') as f:
                rows = f['PartType1']
                order = np.argsort(rows['ParticleIDs'][:])
                kept = rows['Masses'][:][order] if 'Masses' in rows else np.full(64, f['Header'].attrs['MassTable'][1])
                if (f['Header'].attrs['BoxSize'] != box or ('Masses' in rows) != (kind == 'explicit')
                        or not np.array_equal(kept, masses if kind == 'explicit' else np.full(64, mass))):
                    raise RuntimeError('A snapshot does not hold the configured box with the masses of the IC')
                particles.append(np.column_stack([rows[key][:][order] for key in ('Coordinates', 'Velocities')]))
        if not np.array_equal(*particles):
            raise RuntimeError('A run and its restart differ')
    # The total mass may differ by 320 epsilons. The box takes 135 of them.
    for off, error in ((180, None), (190, 'The total particle mass does not match Omega_m and the box volume')):
        with h5py.File(explicit, 'r+') as f:
            f['PartType1/Masses'][:] = masses*(1 - off*np.finfo(float).eps)
        start(f'mass_{off}', explicit, error=error)

    invoke([generator, cfg, '--output', root/'none.hdf5', '--evidence', ''], '--evidence requires a file path')
    if not launch:
        # Same input and environment, with no explicit wisdom. The planner
        # must use estimate mode and repeat the stored serial plan identities.
        saved_wisdom = os.environ.pop('HYOWON_FFTW_WISDOM_DIRECTORY')
        try:
            for label in ('estimate_a', 'estimate_b'):
                invoke([runner, src/'examples/minimal_snapshot.toml',
                        '--set', f'ic.snapshot_file={root/"ic.hdf5"}',
                        '--set', f'output.root_directory={root}',
                        '--set', f'output.run_label={label}'])
            def estimated_plans(label):
                meta = json.loads((root/label/'run_metadata.json').read_text())
                records = meta['fftw_planning_records']
                if (not records or not meta['fftw_planning_records_complete']
                    or any(r['backend'] != 'serial_fftw' or r['planner_flags'] != 'FFTW_ESTIMATE'
                           or r['wisdom_publication_outcome'] != 'not_requested'
                           or r['wisdom_path'] or r['wisdom_sha256']
                           or not r['plan_representation_sha256'] for r in records)):
                    raise RuntimeError('Unexpected default FFTW planning record')
                return [(r['grid_size'], r['thread_count'], r['plan_representation_sha256'])
                        for r in records]
            if estimated_plans('estimate_a') != estimated_plans('estimate_b'):
                raise RuntimeError('Default FFTW plan changed between matched runs')
            with h5py.File(root/'estimate_a/snapshots/snapshot_1.hdf5') as a, h5py.File(root/'estimate_b/snapshots/snapshot_1.hdf5') as b:
                left, right = a['PartType1'], b['PartType1']
                for key in ('ParticleIDs', 'Coordinates', 'Velocities'):
                    if not (np.all(np.isfinite(left[key][:])) and np.all(np.isfinite(right[key][:]))
                            and np.array_equal(left[key][:], right[key][:])):
                        raise RuntimeError('Matched estimate runs changed particle data')
        finally:
            os.environ['HYOWON_FFTW_WISDOM_DIRECTORY'] = saved_wisdom

        # The normalization comparison is diagnostic only: it does not alter the ICs.
        template = (src/'examples/quickstart_camb/linear_cb_z0.dat').read_text()
        data = []
        for line in template.splitlines():
            if line.startswith('#'):
                data.append(line)
            else:
                k, power = line.split()
                data.append(f'{k} {100*float(power):.17e}')
        scaled_table = '\n'.join(data) + '\n'
        def normalization_case(label, declared, spectrum=scaled_table, config_source=None):
            table = root/f'{label}.dat'
            table.write_text(spectrum.replace(
                '# normalization_value=0.8', f'# normalization_value={declared}'))
            conf = root/f'{label}.toml'
            if config_source is None:
                config_source = cfg.read_text()
            conf.write_text(config_source.replace(
                'sigma8 = 0.8', f'sigma8 = {declared}').replace(
                'seed = 1', 'seed = 3').replace(
                'pm_mesh_per_dimension = 8', 'pm_mesh_per_dimension = 16').replace(
                'examples/quickstart_camb/linear_cb_z0.dat', str(table)))
            evidence = root/f'{label}.json'
            invoke([generator, conf, '--output', root/f'{label}.hdf5',
                    '--evidence', evidence])
            def reject_literal(value):
                raise ValueError(f'Non-JSON numeric literal: {value}')
            record = json.loads(evidence.read_text(), parse_constant=reject_literal)
            realised = record['realised_initial_conditions']
            for digest, path in ((record['native_snapshot_object_sha256'], root/f'{label}.hdf5'),
                                 (realised['power_spectrum_sha256'], table)):
                if digest != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise RuntimeError(f'IC evidence with a wrong digest of {path.name}')
            return realised['power_normalization']

        valid = normalization_case('norm_finite', '1e-9')
        realised = json.loads((root/'norm_finite.json').read_text())['realised_initial_conditions']
        for key, value in {
                'seed': 3, 'particles_per_dimension': 4, 'ic_mesh_per_dimension': 8,
                'ic_max_mode_per_axis': None, 'ic_effective_max_mode_per_axis': 1,
                'evolution_mesh_per_dimension': 16, 'lpt_order': 2, 'box_size_Mpc_h': 8,
                'start_redshift': 9, 'amplitude_mode': 'gaussian',
                'phase_pairing': 'independent'}.items():
            if realised[key] != value:
                raise RuntimeError(f'IC evidence with a wrong {key}')
        support = valid['represented_support_sigma8_z0']
        declared = valid['declared_sigma8_z0']
        if not np.isfinite(support) or not (7.99 < support < 8.01):
            raise RuntimeError('Unexpected normalization estimate')
        if (declared != 1e-9
            or valid['represented_support_relative_difference'] != abs(support-declared)/declared):
            raise RuntimeError('Incorrect finite normalization difference')
        above = normalization_case('norm_above', repr(2*support))
        if (above['declared_sigma8_z0'] != 2*support
            or above['represented_support_sigma8_z0'] != support
            or above['represented_support_relative_difference'] != 0.5):
            raise RuntimeError('Incorrect normalization difference for larger declaration')
        equal = normalization_case('norm_equal', repr(support))
        if equal['represented_support_relative_difference'] != 0:
            raise RuntimeError('IC normalization comparison semantics changed')
        with h5py.File(root/'norm_finite.hdf5') as a, h5py.File(root/'norm_equal.hdf5') as b:
            for key in ('ParticleIDs','Coordinates','Velocities'):
                if not np.array_equal(a['PartType1'][key][:], b['PartType1'][key][:]):
                    raise RuntimeError('Normalization diagnostic changed generated particles')
        # Synthetic inverse-square spectra: the broad integral has an
        # independent uniform-sphere analytic reference. The tiny high-k
        # support checks the local absolute stopping policy, not high relative
        # accuracy of its reported amplitude.
        semantic_header = '\n'.join(template.splitlines()[:15]) + '\n'
        def inverse_square_table(k_values, amplitude):
            return semantic_header + ''.join(
                f'{k:.17e} {amplitude/(k*k):.17e}\n' for k in k_values)

        radius = 8.0
        amplitude = 0.64 * (10*np.pi*radius/3)
        k_min, k_max = 1.e-4, 8.e6
        k_values = np.geomspace(k_min, k_max, 96)
        k_values[0], k_values[-1] = k_min, k_max
        broad = normalization_case('norm_highk_broad', '0.8',
                                   inverse_square_table(k_values, amplitude))
        # Integral of W^2 on [0,infinity) in x=kR is 3*pi/5.
        # The low-k correction uses W^2=1-x^2/5+O(x^4);
        # the omitted high-k variance is < 8e-26 * amplitude.
        full_variance = 3*amplitude/(10*np.pi*radius)
        low_variance = amplitude/(2*np.pi**2)*(k_min-radius**2*k_min**3/15)
        broad_ref = np.sqrt(full_variance-low_variance)
        if not (abs(broad['represented_support_sigma8_z0']/broad_ref-1)<1.e-7):
            raise RuntimeError('High-k extension changed broad normalization estimate')

        small_amplitude = 1.e-24
        tiny = normalization_case('norm_highk_only', '0.8',
            inverse_square_table([4.e6,8.e6], small_amplitude),
            cfg.read_text().replace('comoving_size_Mpc_h = 8.0',
                f'comoving_size_Mpc_h = {2*np.pi/4.5e6:.17e}'))
        # For the high-k-only spectrum the leading oscillatory average gives
        # the reference variance, with relative analytic remainder < 2e-7.
        a, b = 4.e6*radius, 8.e6*radius
        tiny_ref = np.sqrt(small_amplitude/(2*np.pi**2*radius)
                           * 1.5*(a**-3-b**-3))
        tiny_support = tiny['represented_support_sigma8_z0']
        if (not (0.5<tiny_support/tiny_ref<1.5)
            or tiny['represented_support_relative_difference'] != abs(tiny_support-0.8)/0.8):
            raise RuntimeError('High-k-only normalization diagnostic is inconsistent')

        # P(k) = 1 at the start epoch. With fixed amplitudes every retained mode
        # must be drawn with power one. Two rows may be as close in k as a relative
        # step of 2^-26; for the next smaller step the message names the row.
        def flat_table(step):
            return (semantic_header.replace('# redshift=0\n', '# redshift=9\n')
                    + f'0.01 1\n0.5 1\n2 1\n{2*(1+step)!r} 1\n3 1\n')
        normalization_case('norm_flat', '0.8', flat_table(2.0**-26), cfg.read_text()
            .replace('comoving_size_Mpc_h = 8.0', 'comoving_size_Mpc_h = 64.0')
            .replace('power_spectrum_redshift = 0.0', 'power_spectrum_redshift = 9.0')
            .replace('amplitude_mode = "gaussian"', 'amplitude_mode = "fixed"'))
        flat = json.loads((root/'norm_flat.json').read_text())['realised_initial_conditions']['shells']
        if (len(flat) != 1 or flat[0]['mode_count'] != 26
            or any(abs(flat[0][key]-1) > 8*np.finfo(float).eps for key in ('target_power', 'realised_power'))):
            raise RuntimeError('A flat spectrum of power one was drawn with another power')
        (root/'norm_flat.dat').write_text(flat_table(2.0**-26 - 2.0**-52))
        invoke([generator, root/'norm_flat.toml', '--output', root/'close.hdf5'], f'{root/"norm_flat.dat"}:19')
        # Columns that run into each other are not two numbers.
        for row in ('0.011.5', '0.01', '0.01 1 2', '0.01 1e61', '0.01 -1', '0.01 0x1p0', '0.01 nan'):
            (root/'norm_flat.dat').write_text(flat_table(2.0**-26).replace('\n0.01 1\n', f'\n{row}\n'))
            invoke([generator, root/'norm_flat.toml', '--output', root/'row.hdf5'], 'must hold k and P(k)')
        # A table can say that it is for flat matter plus Lambda, but not that
        # it is for another background.
        for header, expected in (('# omega_k=0.01\n', "'omega_k'"), ('# w0=-0.9\n', "'w0'"),
                                 ('# wa=0.1\n', "'wa'"),
                                 ('# omega_k=0\n# w0=-1\n# wa=0\n', None)):
            (root/'norm_flat.dat').write_text(header + flat_table(2.0**-26))
            invoke([generator, root/'norm_flat.toml', '--output', root/'background.hdf5'], expected)
    if launch:
        cfg = src / 'examples/minimal_snapshot.toml'
    source = hashlib.sha256(cfg.read_bytes()).hexdigest()
    for label in ('full', 'part', 'sparse', 'sparse_part', 'end', 'quiet'):
        entries = [('output.run_label', 'string', label), ('output.root_directory', 'string', name),
                   ('memory.low_memory_checkpoints', 'boolean', 'true')]
        if launch:
            entries.extend([('runtime.mpi_enabled','boolean','true'),
                            ('ic.snapshot_file','string',str(root/'ic.hdf5'))])
        cadence = 4 if label.startswith('sparse') else 1
        if cadence != 1:
            entries.append(('diagnostics.cadence_steps', 'unsigned_integer', '4'))
        if label == 'quiet':
            entries.append(('diagnostics.write_diagnostics', 'boolean', 'false'))
            # All threads must end at the same particles as the one of the parent run.
            entries.append(('runtime.num_threads', 'unsigned_integer', '0'))
        resumed = label in ('part', 'sparse_part', 'end', 'quiet')
        args = [*launch, runner, cfg]
        for key, kind, val in entries:
            args.extend(['--set', f'{key}={val}'])
        parent_digest = None
        if resumed:
            parent = root/f'full/checkpoints/restart_step_{6 if label == "end" else 3}'
            parent_digest = hashlib.sha256((parent/'checkpoint.meta').read_bytes()).hexdigest()
            args.extend(['--restart', parent])
        invoke(args)
        meta = json.loads((root/label/'run_metadata.json').read_text())
        if (meta['resumed_from_restart'] is not resumed
            or meta['admitted_parent_restart_sha256'] != parent_digest):
            raise RuntimeError('Restart parent manifest identity mismatch')
        if meta['diagnostics_cadence_steps'] != cadence:
            raise RuntimeError('Unexpected diagnostics cadence record')
        if not launch:
            records = meta['fftw_planning_records']
            if (not records or not meta['fftw_planning_records_complete']
                or any(r['backend'] != 'serial_fftw' or r['planner_flags'] != 'FFTW_MEASURE'
                       or r['wisdom_publication_outcome'] not in
                           ('created', 'imported_existing', 'existing_won_race_replanned_from_winner')
                       or not r['wisdom_path'] or not r['wisdom_sha256']
                       or hashlib.sha256(Path(r['wisdom_path']).read_bytes()).hexdigest() != r['wisdom_sha256']
                       for r in records)):
                raise RuntimeError('Explicit FFTW wisdom planning identity mismatch')
        data = frame('hyowon-effective-config-v1') + frame(source)
        data += b''.join(frame(v) for e in sorted(entries) for v in e)
        if meta['config_file_sha256'] != source or meta['effective_config_sha256'] != hashlib.sha256(data).hexdigest():
            raise RuntimeError('configuration identity mismatch')
    # A force after the drift belongs to the end of its step, as the checkpoint
    # that is written there.
    clock = [(0, 0.1)]
    for step in range(1, 7):
        manifest = (root/f'full/checkpoints/restart_step_{step}/checkpoint.meta').read_text()
        clock.append((step, float(re.search(r'(?m)^current_a (\S+)$', manifest)[1])))
    for label, first in (('full', 0), ('part', 3), ('end', 6)):
        samples = json.loads((root/label/'diagnostics/memory_timeline.json').read_text())['samples']
        forces = [(s['step'], s['scale_factor']) for s in samples if s['phase'] == 'post_force']
        stages = ['force_entry', *(('post_partition', 'post_ghost_exchange') if launch else ()), 'post_force']
        if forces != clock[first:] or [s['phase'] for s in samples if s['phase'] in stages] != stages*len(forces):
            raise RuntimeError(f'Unexpected epochs or order of the force samples: {label} {samples}')
    # A cadence of 4 measures steps 4 and 6 (the last) of the same run. Its
    # trapezoid starts at the first state, also after a restart at step 3.
    def timeline(label):
        record = json.loads((root/label/'diagnostics/layzer_irvine_timeline.json').read_text())
        return record['sample_cadence_steps'], {s['step']: s for s in record['samples']}
    _, every = timeline('full')
    for label, first in (('sparse', 1), ('sparse_part', 4)):
        cadence, samples = timeline(label)
        if cadence != 4 or list(every) != [1, 2, 3, 4, 5, 6] or list(samples) != [4, 6]:
            raise RuntimeError(f'Unexpected energy samples: {label} {cadence} {list(samples)}')
        a, source = (every[first][key] for key in ('scale_factor_start', 'source_start'))
        integral = 0.0
        for step, sample in samples.items():
            for key in ('kinetic_energy', 'potential_energy_pair', 'source', 'scale_factor_end'):
                if sample[key] != every[step][key]:
                    raise RuntimeError(f'The cadence changed a measured energy: {label} {step} {key}')
            integral += 0.5*np.log(sample['scale_factor_end']/a)*(source + sample['source'])
            energy = sample['kinetic_energy'] + sample['potential_energy_pair']
            residual = energy - sample['initial_energy'] + integral
            if (sample['scale_factor_start'] != a or sample['source_start'] != source
                    or not abs(sample['residual'] - residual) <= 1e-12*abs(energy)):
                raise RuntimeError(f'Unexpected trapezoid between samples: {label} {step}')
            a, source = sample['scale_factor_end'], sample['source']
    if not launch:
        pipe = root/'not_a_file.toml'
        os.mkfifo(pipe)
        invoke([runner,pipe], 'regular file')
        malformed = root/'malformed.toml'
        malformed.write_text('[cosmology]\nσ8 = 0.8\n')
        invoke([runner, malformed], f'Failed to parse config file: {malformed}: ')
        invoke([runner, malformed], ' at line 2, column 1')
        invoke([runner, cfg, '--set', 'diagnostics.cadence_steps=0'], 'cadence_steps must be >= 1')
        invoke([runner, cfg, '--set', 'ic.seed=1', '--set', 'ic.seed=2'], 'Duplicate override')
        for cadence in (0, 4):
            said = invoke([runner, cfg, '--set', f'output.restart_cadence_steps={cadence}',
                           '--set', 'memory.low_memory_checkpoints=true',
                           '--set', f'output.root_directory={name}',
                           '--set', f'output.run_label=checkpoints_{cadence}'])
            if ('low_memory_checkpoints = true has no effect' in said) != (cadence == 0):
                raise RuntimeError('Unexpected note on low_memory_checkpoints')
    permission = 'gravity.allow_amplified_lattice_images'
    continued = [('full', label) for label in ('part', 'sparse', 'sparse_part', 'end', 'quiet')]
    # Deconvolution on a mesh finer than the lattice needs a permission for a
    # start next to the lattice: generated, or from a file of hyowon_make_ic. A
    # restart does not, and only the metadata of a permitted run record one.
    snapshot_start = src/'examples/minimal_snapshot.toml'
    def lattice(config, label, *settings, deconvolve='true'):
        settings = [f'gravity.deconvolve_cic={deconvolve}', f'output.root_directory={name}',
                    f'output.run_label={label}', *settings]
        if launch:
            settings.append('runtime.mpi_enabled=true')
        return [*launch, runner, config, *(word for s in settings for word in ('--set', s))]
    starts = {'exported': (snapshot_start, f'ic.snapshot_file={root/"ic.hdf5"}')}
    if not launch:
        starts['generated'] = (cfg,)
    for start, (config, *file) in starts.items():
        refused, permitted, resumed = (f'{start}_{case}' for case in ('refused', 'permitted', 'resumed'))
        invoke(lattice(config, refused, *file, f'{permission}=false'), f'set {permission} = true')
        said = invoke(lattice(config, permitted, *file, f'{permission}=true'))
        invoke([*lattice(config, resumed, *file), '--restart',
                root/permitted/'checkpoints/restart_step_3'])
        continued.append((permitted, resumed))
        recorded = [json.loads((root/label/'run_metadata.json').read_text()).get(
                        'allow_amplified_lattice_images')
                    for label in ('full', permitted, resumed)]
        if ((root/refused).exists() or recorded != [None, True, None]
                or f'{permission} = true permits a start' not in said):
            raise RuntimeError(f'Unexpected lattice-image permission records: {start} {recorded}')
    # The mesh of the run decides, not the finer one that the file records.
    config, file = starts['exported']
    note = 'large force errors on this mesh with gravity.deconvolve_cic = '
    if not launch:
        said = invoke(lattice(config, 'equal_mesh', file, 'box.pm_mesh_per_dimension=4', f'{permission}=true'))
        if f'{permission} = true has no effect' not in said or note + 'true' not in said:
            raise RuntimeError('No note on a permission without effect or on the lattice images')
        # Without deconvolution, meshes between 1 and 1.75 times the lattice get a note.
        for mesh in (4, 5, 7):
            said = invoke(lattice(config, f'mesh_{mesh}', file, f'box.pm_mesh_per_dimension={mesh}',
                                  deconvolve='false'))
            if (note + 'false' in said) != (mesh == 5):
                raise RuntimeError(f'Wrong note on the lattice images on mesh {mesh}')
    # Evolved particles start with a note.
    evolved = root/'evolved.toml'
    evolved.write_text(snapshot_start.read_text().replace(
        'start_redshift = 9.0', f'start_redshift = {1/0.105 - 1!r}').replace('[0.105, ', '['))
    if note + 'true' not in invoke(lattice(
            evolved, 'evolved', f'ic.snapshot_file={root/"full/snapshots/snapshot_0.hdf5"}')):
        raise RuntimeError('No note on the lattice images of an evolved start')
    def same_end(whole, resumed):
        with h5py.File(root/whole/'snapshots/snapshot_1.hdf5') as a, h5py.File(root/resumed/'snapshots/snapshot_1.hdf5') as b:
            for key in ('ParticleIDs', 'Coordinates', 'Velocities'):
                left, right = (f['PartType1'][key][:] for f in (a,b))
                if not np.isfinite(left).all() or not np.array_equal(left, right):
                    raise RuntimeError(f'restart mismatch: {resumed} {key}')
            if len({f['Config'].attrs['PhysicsFingerprint'] for f in (a,b)}) != 1:
                raise RuntimeError(f'restart changed the physics identity: {resumed}')
    for whole, resumed in continued:
        same_end(whole, resumed)
    tree = {'output.run_label': 'tree', 'output.root_directory': name, 'gravity.solver': 'TreePM',
            'gravity.deconvolve_cic': 'true', 'gravity.softening_kernel': 'plummer',
            'gravity.softening_comoving_Mpc_h': 0.8, 'gravity.theta': 0,
            'gravity.split_scale_cells': 0.75, 'gravity.cutoff_multiplier': 4.5,
            'diagnostics.cadence_steps': 4}
    if launch:
        tree |= {'runtime.mpi_enabled': 'true', 'ic.snapshot_file': root/'ic.hdf5'}
    def treepm(label, *settings, restart=None):
        items = {**tree, 'output.run_label': label, **dict(settings)}.items()
        return [*launch, runner, cfg, *(word for item in items for word in ('--set', '%s=%s' % item)),
                *(('--restart', root/restart/'checkpoints/restart_step_3') if restart else ())]
    measured = [json.loads(line.split(' ', 1)[1])['force_refresh_index']
                for line in invoke(treepm('tree')).splitlines() if line.startswith('TREEPM_RUNTIME_DIAGNOSTIC')]
    if measured != [0, 4, 6] or list(timeline('tree')[1]) != [4, 6]:
        raise RuntimeError(f'Unexpected sampled TreePM force refreshes: {measured}')
    multipole, wide = 'gravity.tree_multipole', ('gravity.theta', 2)
    if not launch:
        invoke(treepm('refused', (permission, 'true')), f"'{permission}' is valid only for PM")
        invoke(treepm('refused', (multipole, 'octupole')), 'must be one of: monopole, second_moment')
        invoke([runner, cfg, '--set', f'{multipole}=monopole'], f"'{multipole}' is valid only for TreePM")
        kernel = tree.pop('gravity.softening_kernel')
        invoke(treepm('refused'), 'solver = "TreePM" requires gravity.softening_kernel: "wendland_c2"')
        tree['gravity.softening_kernel'] = kernel
    # An absent key means second_moment, an absent record monopole, so that a
    # checkpoint from before the key continues only with the key set. At this
    # opening angle even these 64 particles act through nodes.
    monopole = (multipole, 'monopole')
    invoke(treepm('nodes', wide))
    invoke(treepm('nodes_resumed', wide, ('runtime.num_threads', 0), restart='nodes'))
    invoke(treepm('monopole', wide, monopole))
    advice = 'gravity.softening_kernel = "plummer" and gravity.tree_multipole = "monopole"'
    invoke(treepm('refused', wide, restart='monopole'), advice)
    invoke(treepm('refused', wide, monopole, ('gravity.softening_kernel', 'wendland_c2'), restart='monopole'), advice)
    invoke(treepm('refused', wide, monopole, restart='nodes'), 'dynamics identity mismatch')
    invoke(treepm('monopole_resumed', wide, monopole, restart='monopole'))
    for whole in ('nodes', 'monopole'):
        same_end(whole, whole + '_resumed')
    ends = set()
    for label in ('tree', 'nodes', 'monopole'):
        with h5py.File(root/label/'snapshots/snapshot_1.hdf5') as f:
            ends.add(f['PartType1/Velocities'][:].tobytes())
    if len(ends) != 3:
        raise RuntimeError('No tree node acted as a whole, or its second moment did not')
    for label, record in (('nodes', 'second_moment'), ('nodes_resumed', 'second_moment'),
                          ('monopole', None), ('monopole_resumed', None)):
        with h5py.File(root/label/'snapshots/snapshot_1.hdf5') as f:
            fingerprint, metadata = (f['Config'].attrs[key].decode()
                                     for key in ('PhysicsFingerprint', 'RunMetadataJson'))
        if (json.loads(metadata).get('tree_multipole') != record
                or fingerprint.count('gravity_tree_multipole=') != (record is not None)
                or (record and 'gravity_tree_multipole=13:second_moment\n' not in fingerprint)):
            raise RuntimeError('Unexpected tree multipole records: ' + label)
    if not launch:
        # Both records must name the same known choice of a TreePM run.
        def refuse_records(label, attribute, old, new):
            edited = shutil.copy(root/'nodes/snapshots/snapshot_1.hdf5', root/f'{label}.hdf5')
            with h5py.File(edited, 'r+') as f:
                text = f['Config'].attrs[attribute].decode()
                if text.count(old) != 1:
                    raise RuntimeError(f'{attribute} does not hold {old!r} once')
                f['Config'].attrs[attribute] = np.bytes_(text.replace(old, new))
            invoke([runner, src/'examples/minimal_snapshot.toml', '--set', f'ic.snapshot_file={edited}',
                    '--set', f'output.root_directory={name}'], 'tree_multipole records are unsupported or disagree')
        line, item = 'gravity_tree_multipole=13:second_moment\n', '"tree_multipole":"second_moment",'
        refuse_records('no_fingerprint', 'PhysicsFingerprint', line, '')
        refuse_records('no_metadata', 'RunMetadataJson', item, '')
        refuse_records('unknown_value', 'RunMetadataJson', item, '"tree_multipole":"octupole",')
        refuse_records('pm_producer', 'RunMetadataJson', '"solver":"TreePM"', '"solver":"PM"')
    # Results of v0.1.2 for the quickstart: the sum over the particles of the
    # offset from the nearest lattice point (spacing 2) times the velocity.
    for label, reference in (('full', 1152.649263), ('tree', 1100.37014971)):
        with h5py.File(root/label/'snapshots/snapshot_1.hdf5') as f:
            x, v = (f['PartType1'][key][:] for key in ('Coordinates', 'Velocities'))
        observed = (((x + 1) % 2 - 1) * v).sum()
        if x.shape != (64, 3) or not abs(observed / reference - 1) <= 1e-9:
            raise RuntimeError(f'{label}: {observed} instead of {reference}')
    # The digest covers every bit of the state, a uniform mass excludes a mass
    # dataset, and a FIFO is refused instead of waiting for a writer.
    if not launch:
        def one_ulp(shard):
            with h5py.File(shard, 'r+') as f:
                x = f['Particles/pos_x']
                x[0] = np.nextafter(x[0], 4)
        def two_masses(shard):
            with h5py.File(shard, 'r+') as f:
                f['Particles/masses'] = np.ones(64)
        def fifo(shard):
            shard.unlink()
            os.mkfifo(shard)
        for change, message in ((one_ulp, 'does not match decoded payload'),
                                (two_masses, 'masses dataset'), (fifo, 'must be a regular file')):
            copy = shutil.copytree(root/'full/checkpoints/restart_step_3', root/change.__name__)
            change(next(copy.glob('*.hdf5')))
            invoke([runner, cfg, '--set', f'output.root_directory={name}', '--restart', copy], message)
