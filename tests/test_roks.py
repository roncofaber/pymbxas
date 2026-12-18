import ase.build
import numpy as np
import pytest
from ase import units
from scipy.linalg import expm

from pymbxas.build.input_pyscf import make_pyscf_calculator
from pymbxas.build.structure import ase_to_mole
from pymbxas.calculators.pyscf import PySCFMBXAS
from pymbxas.calculators.roks import ROKSSolver, rotation_pairs
from pymbxas.config import (
    CalculationConfig, ExcitationConfig, LoggingConfig, RuntimeConfig,
)


def test_roks_gradient_matches_finite_differences():
    mol = ase_to_mole(ase.build.molecule("H2O"), charge=0, spin=0,
                      basis="6-31g", verbose=0, print_output=False)
    calc = make_pyscf_calculator(mol, xc="lda", calc_type="UKS")
    calc.kernel()
    coeff = calc.mo_coeff[1]
    docc, core, excited = np.arange(1, 5), 0, 5
    solver = ROKSSolver(calc, docc, core, excited, channel=1)
    pairs = rotation_pairs(coeff.shape[1], docc, core, excited)
    rng = np.random.default_rng(0)
    kappa = np.zeros((coeff.shape[1],) * 2)
    kappa[pairs[:, 0], pairs[:, 1]] = 0.02 * rng.normal(size=len(pairs))
    coeff = coeff @ expm(kappa - kappa.T)
    grad = solver.evaluate(coeff)[1]
    for p, q in [(core, excited), (core, 7), (2, excited), (excited, 8)]:
        step = np.zeros_like(kappa)
        step[p, q], step[q, p] = 1e-4, -1e-4
        plus = solver.evaluate(coeff @ expm(step))[0]
        minus = solver.evaluate(coeff @ expm(-step))[0]
        assert np.isclose(grad[p, q], (plus - minus) / 2e-4, atol=1e-7)


def test_roks_xch_is_spin_pure_and_keeps_the_core_hole(tmp_path):
    obj = PySCFMBXAS(ase.build.molecule("H2O"), checkpoint=None,
                     calculation=CalculationConfig(xc="lda", basis="def2-svpd"))
    obj.run("O", excitation=ExcitationConfig(xch_method="roks"),
            runtime=RuntimeConfig(work_directory=tmp_path),
            logging=LoggingConfig(pymbxas_verbosity=1, pyscf_verbosity=0,
                                  pyscf_console=False))
    exc = obj.excitations[0]
    mixed, triplet = exc.data["xch"], exc.data["xch_triplet"]
    roks_first = exc.mbxas["energies"].min() * units.Ha
    uks = PySCFMBXAS(ase.build.molecule("H2O"), checkpoint=None,
                     calculation=CalculationConfig(xc="lda", basis="def2-svpd"))
    uks.run("O", runtime=RuntimeConfig(work_directory=tmp_path),
            logging=LoggingConfig(pymbxas_verbosity=1, pyscf_verbosity=0,
                                  pyscf_console=False))
    uks_first = uks.excitations[0].mbxas["energies"].min() * units.Ha
    assert -0.4 < roks_first - uks_first < 0
    assert np.allclose(mixed.mo_coeff[0], mixed.mo_coeff[1])
    assert np.allclose(mixed.mo_coeff, triplet.mo_coeff)
    assert 0 < float(mixed.e_tot) - float(triplet.e_tot) < 0.01
    weights = exc.mbxas["xch_orbital_weights"]
    assert np.isclose(weights.sum(), 1.0)
    assert weights.max() > 0.9


def test_xch_window_keeps_the_lowest_state(tmp_path):
    energies = {}
    for window in (0.0, 5.0):
        obj = PySCFMBXAS(ase.build.molecule("H2O"), checkpoint=None,
                         calculation=CalculationConfig(xc="lda",
                                                       basis="def2-svpd"))
        obj.run("O", excitation=ExcitationConfig(xch_window=window),
                runtime=RuntimeConfig(work_directory=tmp_path),
                logging=LoggingConfig(pymbxas_verbosity=1, pyscf_verbosity=0,
                                      pyscf_console=False))
        energies[window] = float(obj.excitations[0].data["xch"].e_tot)
    assert energies[5.0] <= energies[0.0] + 1e-6


@pytest.mark.parametrize("options", [
    dict(xch_window=1.0), dict(xch_reference="density"),
    dict(delta_scf_states=2), dict(spin_purification=False)])
def test_roks_rejects_unsupported_options(options):
    with pytest.raises(ValueError):
        ExcitationConfig(xch_method="roks", **options)


def test_xch_window_rejects_delta_scf_states():
    with pytest.raises(ValueError):
        ExcitationConfig(xch_window=1.0, delta_scf_states=2)
