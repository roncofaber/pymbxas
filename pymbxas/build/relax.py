"""Ground-state geometry relaxation through PySCF."""

import importlib.util

from pymbxas.build.input_pyscf import make_pyscf_calculator
from pymbxas.build.structure import ase_to_mole
from pymbxas.config import (
    CalculationConfig, RuntimeConfig, SCFConfig, snapshot_config,
)


def relax(structure, *, calculation=None, scf=None, runtime=None,
          max_steps=100):
    """Return a copy of an ASE structure relaxed in the ground state.

    The functional, basis and integral settings come from calculation, so the
    geometry matches the ground state of a later PySCFMBXAS run. The
    optimization uses pyscf.geomopt, which needs geomeTRIC or PyBerny, and
    raises if it does not converge within max_steps.
    """
    calculation = snapshot_config(calculation, CalculationConfig, "calculation")
    scf = snapshot_config(scf, SCFConfig, "scf")
    runtime = snapshot_config(runtime, RuntimeConfig, "runtime")
    if calculation.pbc:
        raise NotImplementedError("relax supports molecules only")
    if not any(importlib.util.find_spec(name) for name in ("geometric", "berny")):
        raise ImportError(
            "relax needs geomeTRIC or PyBerny for pyscf.geomopt: "
            "pip install geometric")
    from pyscf.geomopt import optimize

    mol = ase_to_mole(structure, calculation.charge, calculation.spin,
                      basis=calculation.basis, verbose=0, print_output=False,
                      is_gpu=runtime.is_gpu)
    calc = make_pyscf_calculator(
        mol, calculation.xc, calc_type=calculation.method,
        solvent=calculation.solvent, density_fit=calculation.density_fit,
        x2c=calculation.x2c, is_gpu=runtime.is_gpu,
        max_cycle=scf.max_cycles, conv_tol=scf.convergence_tolerance,
        grid_level=scf.grid_level)
    relaxed = optimize(calc, maxsteps=max_steps)

    result = structure.copy()
    result.positions = relaxed.atom_coords(unit="Angstrom")
    return result
