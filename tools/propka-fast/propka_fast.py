"""Experimental single-process CLI adapter for PROPKA commit 8098bd9b."""
from array import array
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys

import propka
from propka import (calculations, conformation_container as conf, determinants,
                    energy, run, version)

COMMIT = '8098bd9b762b474c916a54c5c41cc2525524be31'
CORE = '22119b1611d86459b6fbfd677edb3c322124bd9974d91aaf7a75ff8c7386514c'


def check_core():
    directory = Path(propka.__file__).parent
    h = sha256()
    for module in (energy, version, propka.group, conf, determinants,
                   propka.vector_algebra, calculations):
        h.update((directory / (module.__name__.split('.')[-1]+'.py')).read_bytes().rstrip())
    if h.hexdigest() != CORE:
        raise RuntimeError(f'Unsupported PROPKA core. Install {COMMIT} or use python -m propka.')


def load_kernels():
    dll = ct.CDLL(str(Path(__file__).with_name('geometry.so').resolve()))
    size, real = ct.c_size_t, ct.c_double
    xyz, indices = ct.POINTER(real), ct.POINTER(size)
    dll.measure.argtypes = [xyz, size, xyz, real, real, real, xyz]
    dll.screen.argtypes = [xyz, indices, size, xyz, size, real, real, indices]
    dll.measure.restype = dll.screen.restype = size
    return dll


def doubles(values):
    return (ct.c_double * len(values)).from_buffer(values)


class Volume:
    """One immutable snapshot per conformation, discarded on the next one."""

    def __init__(self, dll):
        self.dll = dll
        self.current = None

    def residue(self, atom):
        key = atom.chain_id, atom.res_num, atom.icode or ' '
        return self.ids.setdefault(key, len(self.ids))

    def prepare(self, params, container):
        self.ids = {}
        rows = array('d')
        volumes = params.VanDerWaalsVolume
        for atom in container.get_non_hydrogen_atoms():
            side_c = atom.element == 'C' and atom.name not in ('CA', 'C')
            volume = volumes['C4'] if side_c else volumes.get(atom.element, 1.0)
            rows.extend((atom.x, atom.y, atom.z, self.residue(atom), volume))
        self.atoms = doubles(rows)
        self.current = container

    def __call__(self, params, group):
        container = group.atom.conformation_container
        if container is not self.current:
            self.prepare(params, container)
        query = (ct.c_double * 4)(group.x, group.y, group.z, self.residue(group.atom))
        volume = ct.c_double()
        count = self.dll.measure(self.atoms, len(self.atoms)//5, query,
                                 params.desolv_cutoff_squared, params.buried_cutoff_squared,
                                 energy.MIN_DISTANCE_4TH, ct.byref(volume))
        group.num_volume = count
        group.buried = energy.calculate_weight(params, count)
        scale = energy.calculate_scale_factor(params, group.buried)
        adjusted = max(0., volume.value - params.desolvationAllowance)
        group.energy_volume = group.charge * params.desolvationPrefactor * adjusted * scale


def pack(groups, site):
    offsets = [0]
    xyz = array('d')
    for group in groups:
        for atom in group.get_interaction_atoms(site):
            xyz.extend((atom.x, atom.y, atom.z))
        offsets.append(len(xyz)//3)
    return doubles(xyz), (ct.c_size_t * len(offsets))(*offsets)


def backbone(dll, sites, groups, model):
    if type(model) is not version.VersionA:
        return determinants.set_backbone_determinants(sites, groups, model)
    p = model.parameters
    tables = p.backbone_CO_hydrogen_bond, p.backbone_NH_hydrogen_bond
    limit = max((row[2] for table in tables for row in table.values()), default=0.)
    packed = {}
    chosen = (ct.c_size_t * len(groups))()
    for site in sites:
        atoms = site.interaction_atoms_for_acids
        if not atoms:
            continue
        base = site.residue_type in p.base_list
        if base not in packed:
            packed[base] = pack(groups, site)
        q = array('d')
        for atom in atoms:
            q.extend((atom.x, atom.y, atom.z))
        n = dll.screen(*packed[base], len(groups), doubles(q), len(atoms),
                       limit, calculations.MAX_DISTANCE, chosen)
        # Upstream still computes every minimum, angle, parameter and determinant
        # of every surviving group in the original order, including ties.
        determinants.set_backbone_determinants([site], [groups[i] for i in chosen[:n]], model)


@contextmanager
def accelerated(dll):
    """CLI only. The two module bindings are process-global while active."""
    prior = version.radial_volume_desolvation, conf.set_backbone_determinants
    try:
        version.radial_volume_desolvation = Volume(dll)
        conf.set_backbone_determinants = lambda *a: backbone(dll, *a)
        yield
    finally:
        version.radial_volume_desolvation, conf.set_backbone_determinants = prior


def main():
    check_core()
    options = propka.lib.loadOptions(sys.argv[1:])
    if any(Path(f).suffix.lower() != '.pdb' for f in options.filenames):
        raise SystemExit('PDB only. Use python -m propka for other input formats.')
    with accelerated(load_kernels()):
        run.main()


if __name__ == '__main__':
    main()
