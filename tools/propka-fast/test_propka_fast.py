"""Small deterministic tests. See benchmark.py for PDB replay."""
import ctypes as ct
import math
from types import SimpleNamespace as Record
import unittest

import propka_fast as fast
from propka import vector_algebra as va


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fast.check_core()
        cls.dll = fast.load_kernels()

    def test_roundoff(self):
        v = va.Vector(1, 1, 1)
        self.assertEqual(va.angle(v, v), 0.)
        self.assertEqual(va.angle(v, -v), math.pi)
        self.assertTrue(math.isnan(va.angle(v, va.Vector(math.nan, 0, 0))))
        with self.assertRaises(ZeroDivisionError):
            va.angle(v, va.Vector())

    def test_restoration_after_error(self):
        before = fast.version.radial_volume_desolvation, fast.conf.set_backbone_determinants
        with self.assertRaisesRegex(ValueError, 'abort'):
            with fast.accelerated(self.dll):
                raise ValueError('abort')
        self.assertEqual(before, (fast.version.radial_volume_desolvation,
                                  fast.conf.set_backbone_determinants))

    def test_residue_identity_and_cutoffs(self):
        def atom(x, chain='A', num=1, code=' ', element='C', name='CA'):
            return Record(x=x, y=0., z=0., chain_id=chain, res_num=num,
                          icode=code, element=element, name=name)

        params = Record(VanDerWaalsVolume={'C': 2., 'C4': 1.5},
                        desolv_cutoff_squared=16., buried_cutoff_squared=25.,
                        Nmin=0, Nmax=8, desolvationSurfaceScalingFactor=.25,
                        desolvationAllowance=.001, desolvationPrefactor=3.)
        atoms = [atom(0, code=''), atom(1, code='B'), atom(2, chain='B', name='CB'),
                 atom(3, num=2, element='Zn'), atom(4, num=2), atom(5, num=2)]
        model = fast.Volume(self.dll)
        for subset in (atoms, [], list(reversed(atoms))):
            container = Record(get_non_hydrogen_atoms=lambda: subset)
            center = atom(0.)
            center.conformation_container = container
            ref, opt = [Record(atom=center, charge=-1., x=0., y=0., z=0.) for _ in range(2)]
            fast.energy.radial_volume_desolvation(params, ref)
            model(params, opt)
            self.assertEqual(ref.num_volume, 4 if subset else 0)
            self.assertEqual(vars(opt), vars(ref))

    def test_backbone_order_and_sentinel(self):
        # Empty group, later atom in range, exact cutoff, outside, sentinel.
        xyz = (ct.c_double * 15)(9,0,0, 1,0,0, 4,0,0, 4.001,0,0, 1000,0,0)
        offsets = (ct.c_size_t * 6)(0,0,2,3,4,5)
        query = (ct.c_double * 3)(0,0,0)
        chosen = (ct.c_size_t * 5)()
        n = self.dll.screen(xyz, offsets, 5, query, 1, 4., 1e6, chosen)
        self.assertEqual(chosen[:n], [1,2,4])


if __name__ == '__main__':
    unittest.main()
