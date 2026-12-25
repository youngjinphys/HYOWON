"""Restart with every configuration key changed in turn: the restart identity must
refuse a key that changes the dynamics and accept one that does not. It accepts
runtime.num_threads, which can change results in the last bits. A key of
config_keys.def that is not listed here fails the test. Where the change needs
others (`along`), the test shows only that they change the identity together. The
identity also holds labels of the input that move no particle, such as sigma8."""
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

runner, generator = sys.argv[1:]
src = Path(__file__).resolve().parents[1]
generate, snapshot = 'examples/quickstart_generate.toml', 'examples/minimal_snapshot.toml'
treepm = {'gravity.solver': 'TreePM', 'gravity.deconvolve_cic': 'true',
          'gravity.softening_kernel': 'plummer',
          'gravity.softening_comoving_Mpc_h': '0.8', 'gravity.theta': '0.5',
          'gravity.split_scale_cells': '0.75', 'gravity.cutoff_multiplier': '4.5'}
runs = {'pm': (generate, {'ic.mesh_per_dimension': '12'}), 'treepm': (generate, treepm),
        'snapshot': (snapshot, {'ic.snapshot_file': 'ic.hdf5'})}

# The new value of each key, by the run that is resumed.
recorded = {
    'pm': {
        'cosmology.h': '0.71', 'cosmology.omega_m': '0.31', 'cosmology.omega_lambda': '0.69',
        'cosmology.omega_b': '0.049', 'cosmology.sigma8': '0.81', 'cosmology.n_s': '0.99',
        'box.comoving_size_Mpc_h': '9', 'box.particles_per_dimension': '3',
        'box.pm_mesh_per_dimension': '16', 'gravity.solver': 'TreePM',
        'gravity.deconvolve_cic': 'true', 'ic.mode': 'snapshot', 'ic.lpt_order': '1',
        'ic.seed': '2', 'ic.mesh_per_dimension': '16', 'ic.max_mode_per_axis': '1',
        'ic.power_spectrum_redshift': '1', 'ic.amplitude_mode': 'fixed',
        'ic.phase_pairing': 'pair_a', 'time.start_redshift': '9.5',
        'time.final_redshift': '7.5', 'time.delta_ln_a': '0.01',
        'output.snapshot_scale_factors': '[0.107, 0.1111111111111111]'},
    'treepm': {
        'gravity.softening_comoving_Mpc_h': '0.7', 'gravity.softening_kernel': 'wendland_c2',
        'gravity.theta': '0.4', 'gravity.tree_multipole': 'monopole',
        'gravity.split_scale_cells': '0.7',
        'gravity.cutoff_multiplier': '4'}}
free = {
    'pm': {
        'gravity.allow_amplified_lattice_images': 'true', 'ic.power_spectrum_file': 'copy.dat',
        'output.restart_cadence_steps': '2', 'output.root_directory': 'elsewhere',
        'output.run_label': 'other', 'output.timestamped_run_directory': 'true',
        'output.snapshot_batch_particles': '32', 'diagnostics.write_diagnostics': 'false',
        'diagnostics.cadence_steps': '2', 'runtime.num_threads': '0',
        'memory.ic_scratch_mode': 'disk', 'memory.evolution_scratch_mode': 'disk',
        'memory.scratch_directory': 'scratch', 'memory.low_memory_checkpoints': 'true'},
    'snapshot': {'ic.snapshot_file': 'copy.hdf5', 'ic.expected_snapshot_sha256': None}}
# These changes cannot go without others.
along = {'cosmology.omega_m': {'cosmology.omega_lambda': '0.69'},
         'cosmology.omega_lambda': {'cosmology.omega_m': '0.31'}, 'gravity.solver': treepm}
# One accepted value or, for mpi_enabled, one that needs running ranks.
not_examined = ['ic.power_spectrum_fidelity', 'output.format', 'runtime.mpi_enabled', 'time.step_policy']

keys = ['.'.join(key) for key in re.findall(
    r'^HYOWON_CONFIG_KEY\("(.+?)", "(.+?)"', (src/'include/hyowon/config/config_keys.def').read_text(), re.M)]
listed = [key for table in (recorded, free) for changes in table.values() for key in changes] + not_examined
if sorted(listed) != sorted(keys):
    raise RuntimeError(f'Keys not listed exactly once: {sorted(set(listed) ^ set(keys))}')

with tempfile.TemporaryDirectory() as name:
    root = Path(name)
    (root/'examples').symlink_to(src/'examples')
    shutil.copy(src/'examples/quickstart_camb/linear_cb_z0.dat', root/'copy.dat')
    def invoke(*args):
        return subprocess.run(args, cwd=root, text=True, capture_output=True, timeout=30)
    def run(config, settings, *restart):
        words = [word for item in settings.items() for word in ('--set', '%s=%s' % item)]
        return invoke(runner, config, *words, *restart)
    if invoke(generator, generate, '--output', 'ic.hdf5').returncode != 0:
        raise RuntimeError('No initial conditions')
    shutil.copy(root/'ic.hdf5', root/'copy.hdf5')
    free['snapshot']['ic.expected_snapshot_sha256'] = hashlib.sha256((root/'ic.hdf5').read_bytes()).hexdigest()
    for base, (config, settings) in runs.items():
        done = run(config, {**settings, 'output.run_label': base})
        if done.returncode != 0:
            raise RuntimeError(f'{base}: {done.stderr}')
    for refused, table in ((True, recorded), (False, free)):
        for base, changes in table.items():
            for key, value in changes.items():
                config, settings = runs['snapshot' if key == 'ic.mode' else base]
                settings = {**settings, 'output.run_label': key, **along.get(key, {})}
                if value.startswith('['):  # --set takes no array
                    line = rf'(?m)^{key.split(".")[1]} = .*$'
                    (root/'array.toml').write_text(
                        re.sub(line, f'{key.split(".")[1]} = {value}', (root/config).read_text()))
                    config = 'array.toml'
                elif key != 'ic.mode':
                    settings[key] = value
                done = run(config, settings, '--restart', f'runs/{base}/checkpoints/restart_step_5')
                # The manifest gives the particle count, which is compared first.
                reason = {'box.particles_per_dimension': 'configured N^3',
                          'ic.mode': 'not made from the initial conditions of this configuration'
                          }.get(key, 'dynamics identity mismatch')
                if refused and (done.returncode == 0 or reason not in done.stderr):
                    raise RuntimeError(f'A restart did not refuse {key} = {value}: {done.stderr}')
                if not refused and done.returncode != 0:
                    raise RuntimeError(f'A restart refused {key} = {value}: {done.stderr}')
    # A restart accepts a moved file, as above, but not another content.
    table = (root/'copy.dat').read_text().splitlines()
    k, power = table[-1].split()
    table[-1] = f'{k} {1.001*float(power)!r}'
    (root/'other.dat').write_text('\n'.join(table) + '\n')
    (root/'other.toml').write_text(re.sub(r'(?m)^seed = .*$', 'seed = 2', (root/generate).read_text()))
    if invoke(generator, 'other.toml', '--output', 'other.hdf5').returncode != 0:
        raise RuntimeError('No second initial conditions')
    for base, key, value, reason in (
            ('pm', 'ic.power_spectrum_file', 'other.dat', 'dynamics identity mismatch'),
            ('snapshot', 'ic.snapshot_file', 'other.hdf5', 'not made from the initial conditions of this configuration')):
        config, settings = runs[base]
        done = run(config, {**settings, 'output.run_label': 'content', key: value},
                   '--restart', f'runs/{base}/checkpoints/restart_step_5')
        if done.returncode == 0 or reason not in done.stderr:
            raise RuntimeError(f'A restart did not refuse another {key}: {done.stderr}')
