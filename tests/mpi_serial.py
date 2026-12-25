"""Compare a PM and a TreePM run on several ranks with a serial run.

With two ranks the left and the right neighbour are the same rank, so only three
or more show whether a mesh plane, a ghost or a migrating particle goes to the
correct side. With theta = 2 even 64 particles act through tree nodes. The runs go
on to z = 0, so that particles move to other ranks and across the faces of the
box."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np

runner, generator, *launch = sys.argv[1:]
alone = [*launch[:2], '1', *launch[3:]]  # some MPI programs hang without mpiexec
src = Path(__file__).resolve().parents[1]
tree = ('gravity.solver=TreePM', 'gravity.deconvolve_cic=true', 'gravity.softening_kernel=plummer',
        'gravity.softening_comoving_Mpc_h=0.8', 'gravity.theta=2', 'gravity.cutoff_multiplier=4.5')

with tempfile.TemporaryDirectory() as name:
    root = Path(name)
    def invoke(*args):
        p = subprocess.run(args, cwd=src, text=True, capture_output=True, timeout=30)
        if p.returncode != 0:
            raise RuntimeError(p.stdout[-300:] + p.stderr[-1000:])
    def run(label, prefix, *settings):
        settings += (f'ic.snapshot_file={root/"ic.hdf5"}', f'output.root_directory={root}',
                     f'output.run_label={label}', 'output.restart_cadence_steps=0',
                     'time.final_redshift=0', 'time.delta_ln_a=0.1')
        invoke(*prefix, runner, root/'run.toml',
               *(word for s in settings for word in ('--set', s)))
        with h5py.File(root/label/'snapshots/snapshot_1.hdf5') as f:
            p = f['PartType1']
            order = np.argsort(p['ParticleIDs'][:])
            result = {key: p[key][:][order] for key in ('ParticleIDs', 'Coordinates', 'Velocities')}
        samples = json.loads((root/label/'diagnostics/layzer_irvine_timeline.json').read_text())['samples']
        for key in ('kinetic_energy', 'potential_energy_raw', 'cic_self_energy'):
            result[key] = np.array([s[key] for s in samples])
        if samples[0]['force_energy_work']:
            result['work'] = np.array([s['force_energy_work']['end'][key] for s in samples for key in (
                'momentum_force_contraction', 'directional_potential_energy_comoving')])
        return result
    invoke(generator, 'examples/quickstart_generate.toml', '--output', root/'ic.hdf5')
    example = (src/'examples/minimal_snapshot.toml').read_text()
    (root/'run.toml').write_text(example.replace('[0.105, 0.1111111111111111]', '[0.5, 1.0]'))
    def compare(label, *settings):
        serial = run(label, alone, *settings)
        ranks = run(label + '_ranks', launch, 'runtime.mpi_enabled=true', *settings)
        for key, reference in serial.items():
            error = np.abs(ranks[key] - reference).max() / np.abs(reference).max()
            print(label, key, f'{error:.1e}')
            if not error <= 1e-12:
                raise RuntimeError(f'{label} on several ranks differs from the serial run: {key} {error:.1e}')
    compare('pm')
    compare('pm_one_plane', 'box.pm_mesh_per_dimension=5')  # on the last of three ranks
    compare('treepm', *tree, 'gravity.split_scale_cells=0.75')
    if not json.loads((root/'pm/run_metadata.json').read_text())['build_fftw_mpi_enabled']:
        # The last of three ranks has no plane, and so no particle.
        compare('treepm_idle_rank', *tree, 'gravity.split_scale_cells=0.4', 'box.pm_mesh_per_dimension=4')
