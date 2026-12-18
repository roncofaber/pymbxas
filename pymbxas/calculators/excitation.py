#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 29 13:17:41 2024

@author: roncoroni
"""

import time
import copy
import os

# self module utilities
from pymbxas.io.data import pyscf_data
from pymbxas.io import h5
from pymbxas.config import (
    CalculationConfig, CheckpointConfig, ExcitationConfig, LoggingConfig,
    RuntimeConfig, SCFConfig, snapshot_config,
)
from pymbxas.io.config import (
    format_log_fields, log_scf_completion, with_log_context,
)
from pymbxas.build.structure import ase_to_mole
from pymbxas.build.input_pyscf import make_pyscf_calculator
from pymbxas.utils.orbitals import core_orbital_index
from pymbxas.mbxas.mbxas import (
    core_hole_index, occ_unocc_indices, run_MBXAS_pyscf)

# pyscf stuff
from pymbxas.calculators.maxvol import apply_occupation_method
from pymbxas.calculators.scf import run_constrained_scf
from pymbxas.calculators.roks import ROKSSolver
import numpy as np
from ase import units
from pyscf.scf import uhf

#%%

CORE_HOLE_OVERLAP_TOL = 0.8
XCH_ORBITAL_OVERLAP_TOL = 0.8
FCH_SUBSPACE_SINGULAR_TOL = 0.8
FCH_SPIN_CONTAMINATION_TOL = 0.1
DEGENERATE_ORBITAL_TOL = 1e-4
DELTA_SCF_MIN_INTENSITY = 0.005


def _as_numpy(array):
    """Return a NumPy view of a NumPy/CuPy orbital array."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


def _occupation_counts(mo_occ):
    return tuple(int(np.count_nonzero(_as_numpy(channel) == 1))
                 for channel in mo_occ)


def _fch_state_diagnostics(calculator, reference_coeff, target_occ, overlap):
    """Measure spin purity and connection to the target occupied subspace."""
    coefficients = _as_numpy(calculator.mo_coeff)
    occupations = _as_numpy(calculator.mo_occ)
    references = _as_numpy(reference_coeff)
    targets = _as_numpy(target_occ)
    occupied = tuple(
        coefficients[spin][:, occupations[spin] > 0.5]
        for spin in range(2))
    target = tuple(
        references[spin][:, targets[spin] > 0.5]
        for spin in range(2))

    spin_square, multiplicity = uhf.spin_square(occupied, overlap)
    intended_spin = abs(float(calculator.mol.spin)) / 2.0
    ideal_spin_square = intended_spin * (intended_spin + 1.0)

    singular_values = []
    for spin in range(2):
        matrix = target[spin].conj().T @ overlap @ occupied[spin]
        singular_values.append(np.linalg.svd(matrix, compute_uv=False))
    singular_values = np.concatenate(singular_values)
    clipped = np.clip(singular_values, np.finfo(float).tiny, None)
    return {
        "spin_square": float(spin_square),
        "multiplicity": float(multiplicity),
        "ideal_spin_square": ideal_spin_square,
        "spin_contamination": float(spin_square - ideal_spin_square),
        "occupied_determinant": float(np.exp(np.log(clipped).sum())),
        "minimum_singular_value": float(singular_values.min()),
    }


def _fch_core_hole_index(data, gs_data, channel, gs_core_idx, overlap):
    mb_overlap = (
        _as_numpy(data.mo_coeff[channel]).T
        @ overlap
        @ _as_numpy(gs_data.mo_coeff[channel]))
    return core_hole_index(
        mb_overlap, _as_numpy(data.mo_occ[channel]), gs_core_idx)


def _xch_target_index(data, core_hole_idx, channel):
    """Choose the lowest-energy ordinary FCH virtual for the XCH electron."""
    occupation = _as_numpy(data.mo_occ[channel])
    virtual = np.flatnonzero(occupation == 0)
    virtual = virtual[virtual != int(core_hole_idx)]
    if virtual.size == 0:
        raise RuntimeError("Cannot build XCH state: no virtual orbital remains after the core hole")
    energies = _as_numpy(data.mo_energy[channel])
    return int(virtual[np.argmin(energies[virtual])])


def _excited_orbital_weights(fch_data, xch_data, channel, core_hole_idx,
                            overlap):
    """Composition of the XCH excited electron in FCH orbitals.

    The excited orbital is the direction of the XCH occupied space (excited
    channel) with the largest projection on the FCH virtuals other than the
    core hole. Returns its weight on every FCH MO (zero for the others).
    """
    occupation = _as_numpy(fch_data.mo_occ[channel])
    virtual = np.array([i for i in np.flatnonzero(occupation == 0)
                        if i != core_hole_idx])
    xch_coeff = _as_numpy(xch_data.mo_coeff[channel])[
        :, _as_numpy(xch_data.mo_occ[channel]) == 1]
    projection = (_as_numpy(fch_data.mo_coeff[channel])[:, virtual].T
                  @ overlap @ xch_coeff)
    weights = np.zeros(occupation.size)
    weights[virtual] = np.linalg.svd(projection, full_matrices=False)[0][:, 0]**2
    return weights


def _triplet_partner(data, channel, targets):
    """Return the other-channel FCH virtual that best spans the targets."""
    other = 1 - channel
    S = data.mol.intor("int1e_ovlp")
    occupation = _as_numpy(data.mo_occ[other])
    virtual = np.flatnonzero(occupation == 0)
    overlap = (_as_numpy(data.mo_coeff[other])[:, virtual].T @ S
               @ _as_numpy(data.mo_coeff[channel])[:, targets])
    weight = np.sum(overlap**2, axis=1)
    best = int(np.argmax(weight))
    if weight[best] < XCH_ORBITAL_OVERLAP_TOL**2:
        raise RuntimeError(
            "no triplet partner orbital (best weight {:.3f})".format(weight[best]))
    return int(virtual[best])


# FCH and XCH energies are reproducible only to about 1e-5 Ha for meta-GGAs on
# linear molecules, so the 1e-9 Ha ground-state default can stall DIIS.
CONSTRAINED_CONVERGENCE_TOLERANCE = 1e-7


def _constrained_tolerance(scf_config):
    if scf_config.convergence_tolerance is None:
        return CONSTRAINED_CONVERGENCE_TOLERANCE
    return scf_config.convergence_tolerance


def _validate_electron_counts(label, calculator):
    actual = _occupation_counts(calculator.mo_occ)
    expected = tuple(int(value) for value in calculator.mol.nelec)
    if actual != expected:
        raise RuntimeError(
            f"{label} occupation has electron counts {actual}, but the "
            f"PySCF molecule requires {expected}")
    
class Excitation(object):
    
    def __init__(self, structure, gs_data, ato_idx, config,
                 fch_scf, xch_scf):
        """Describe one excitation without executing electronic structure."""
        if not isinstance(config, ExcitationConfig):
            raise TypeError("config must be an ExcitationConfig")
        
        # set up excitation info
        self.ato_idx = ato_idx
        self.symbol  = structure.get_chemical_symbols()[ato_idx]
        self.config = snapshot_config(config, ExcitationConfig, "excitation")
        self.fch_scf = snapshot_config(fch_scf, SCFConfig, "fch_scf")
        self.xch_scf = snapshot_config(xch_scf, SCFConfig, "xch_scf")
        self.channel = config.channel_index
        
        # store output
        self.output = {}
        self.data   = {}
        
        try:
            self.orb_idx = core_orbital_index(
                gs_data.mol, gs_data.mo_coeff[self.channel],
                gs_data.mo_occ[self.channel], ato_idx)
        except ValueError as error:
            raise ValueError(
                f"Excitation of {self.symbol} atom #{self.ato_idx}: {error}") from error
        
    def run(self, structure, gs_data, calculation, runtime, logging_config,
            checkpoint, df_obj, logger):
        """Execute FCH, optional XCH, and MBXAS for this request."""
        if not isinstance(calculation, CalculationConfig):
            raise TypeError("calculation must be a CalculationConfig")
        if not isinstance(runtime, RuntimeConfig):
            raise TypeError("runtime must be a RuntimeConfig")
        if not isinstance(logging_config, LoggingConfig):
            raise TypeError("logging_config must be a LoggingConfig")
        if checkpoint is not None and not isinstance(
                checkpoint, CheckpointConfig):
            raise TypeError("checkpoint must be a CheckpointConfig or None")
        if self.data:
            raise RuntimeError("Excitation has already been run")
        import pymbxas
        import pyscf
        self.provenance = {
            "device": runtime.device.value,
            "pymbxas_version": pymbxas.__version__,
            "pyscf_version": pyscf.__version__,
        }
        if runtime.is_gpu:
            gs_data = gs_data.to_gpu()
        self._excite(
            structure, gs_data, calculation, df_obj, logger, runtime,
            logging_config, checkpoint)
        return self

    @classmethod
    def from_h5(cls, path, key):
        exc = cls.__new__(cls)

        with h5.open_plain(path) as f:
            group = f[key]
            exc.ato_idx = int(group.attrs["ato_idx"])
            exc.symbol  = h5.read_attr_str(group, "symbol")
            exc.channel = int(group.attrs["channel"])
            exc.orb_idx = int(group.attrs["orb_idx"])
            exc.config = ExcitationConfig.from_dict(
                h5.read_json(group, "config")).snapshot()
            exc.fch_scf = SCFConfig.from_dict(
                h5.read_json(group, "fch_scf_config")).snapshot()
            exc.xch_scf = SCFConfig.from_dict(
                h5.read_json(group, "xch_scf_config")).snapshot()
            exc.provenance = h5.read_json(group, "provenance")

            names      = [name for name in ("fch", "xch", "xch_triplet")
                          if name in group]
            exc.output = {name: h5.read_text(group[name], "output") for name in names}
            exc.mbxas  = {name: group["mbxas"][name][()] for name in group["mbxas"]}

        exc.data = {name: h5.read_snapshot(path, "{}/{}".format(key, name), lazy=True)
                    for name in names}

        return exc

    # use it to run excitation of the selected atom
    def _excite(self, structure, gs_data, calculation, df_obj, logger, runtime,
                logging_config, checkpoint):
        logger.info("")
        site_logger = with_log_context(
            logger, site=f"{self.symbol}:{self.ato_idx}")
        site_logger.info("Excitation")
        
        purify = self.config.spin_purification
        if purify is None:
            purify = self.config.xch and calculation.spin == 0
        elif purify and calculation.spin != 0:
            raise ValueError(
                "spin_purification requires a closed-shell ground state (spin=0)")

        # run FCH
        self._run_fch(
            structure, gs_data, calculation, df_obj,
            with_log_context(site_logger, stage="FCH"), runtime,
            logging_config, checkpoint)

        # run XCH if enabled
        if self.config.xch:
            xch_logger = with_log_context(site_logger, stage="XCH")
            if self.config.xch_method == "roks":
                if calculation.spin != 0:
                    raise ValueError(
                        "xch_method='roks' requires a closed-shell ground "
                        "state (spin=0)")
                if calculation.solvent:
                    raise ValueError(
                        "xch_method='roks' does not support a solvent model")
                self._run_roks(structure, gs_data, calculation, df_obj,
                               with_log_context(site_logger, stage="ROKS"),
                               runtime)
            elif self.config.xch_window:
                self._run_xch_lowest(
                    structure, gs_data, calculation, df_obj, xch_logger,
                    runtime, logging_config, checkpoint)
            else:
                self._run_xch(
                    structure, gs_data, calculation, df_obj, xch_logger,
                    runtime, logging_config, checkpoint)
            if purify and self.config.xch_method != "roks":
                partner = {}
                if self.config.xch_window:
                    fch = self.data["fch"].to_cpu()
                    partner = dict(
                        target_idx=_triplet_partner(
                            fch, self.channel, [self._xch_start]),
                        targets=sorted({_triplet_partner(fch, self.channel, [t])
                                        for t in self._xch_targets}))
                self._run_xch(
                    structure, gs_data, calculation, df_obj,
                    with_log_context(site_logger, stage="XCH triplet"),
                    runtime, logging_config, checkpoint, triplet=True,
                    **partner)
        else:
            with_log_context(site_logger, stage="XCH").info(
                "Alignment skipped; returned energies are raw FCH eigenvalues")

        # run MBXAS
        self._run_mbxas(
            gs_data, with_log_context(site_logger, stage="MBXAS"))

        if self.config.delta_scf_states:
            self._run_delta_scf(
                structure, gs_data, calculation, df_obj,
                with_log_context(site_logger, stage="dSCF"), runtime,
                logging_config, checkpoint, purify)
        
        site_logger.info("Excitation succeeded")
        return
    
    # run the FCH calculation
    def _run_fch(self, structure, gs_data, calculation, df_obj, logger,
                 runtime, logging_config, checkpoint):
        
        start_time = time.time()
        
        # retrieve parameters
        pbc       = calculation.pbc
        charge    = calculation.charge + 1
        spin      = calculation.spin + self.channel*2 - 1
        basis     = calculation.basis
        xc        = calculation.xc
        solvent   = calculation.solvent
        calc_type = calculation.method
        scf_config = self.fch_scf
        occupation_method = self.config.occupation.value
        maxvol_warmup_calls = self.config.mom_warmup_calls
        logger.info("Starting calculation\n%s", format_log_fields({
            "occupation method": occupation_method,
            "MOM warm-up calls": (
                maxvol_warmup_calls if occupation_method == "mixed" else None),
        }))

        # Read MO coefficients and occupation number from GS
        scf_guess  = copy.deepcopy(gs_data.mo_coeff)
        occupation = copy.deepcopy(gs_data.mo_occ)

        # Assign initial occupation pattern --> kick orbital N
        occupation[self.channel][self.orb_idx] = 0
        
        # A beta hole leaves a net alpha moment on the atom and vice versa.
        # PySCF rejects a nonzero total moment when spin is 0, which happens
        # for an alpha hole in a doublet.
        magmom = len(structure)*[0]
        if spin != 0:
            magmom[self.ato_idx] = 2*self.channel - 1

        # change charge
        fch_mol = ase_to_mole(structure, charge=charge, spin=spin, basis=basis,
                              pbc=pbc, verbose=logging_config.pyscf_verbosity,
                              print_output=logging_config.pyscf_console,
                              log_file=logging_config.pyscf_logfile,
                              magmom=magmom, is_gpu=runtime.is_gpu, append=True,
                              log_context={
                                  "site": f"{self.symbol}:{self.ato_idx}",
                                  "stage": "FCH",
                                  "channel": ("alpha", "beta")[self.channel],
                                  "calculator": calc_type.upper(),
                                  "xc": (("LDA" if xc is None else xc)
                                         if "KS" in calc_type.upper() else None),
                                  "occupation": occupation_method,
                                  "mom_warmup_calls": (
                                      maxvol_warmup_calls
                                      if occupation_method == "mixed" else None),
                              })

        # Defnine new SCF calculator
        fch_calc = make_pyscf_calculator(fch_mol, xc=xc, calc_type=calc_type,
                                         pbc=pbc, solvent=solvent,
                                         dens_fit=df_obj,
                                         density_fit=calculation.density_fit,
                                         x2c=calculation.x2c,
                                         calc_name=os.path.join(
                                             runtime.work_directory,
                                             f"{self.symbol}_{self.ato_idx}_fch"),
                                         save=(checkpoint is not None and
                                               checkpoint.pyscf_chkfiles),
                                         is_gpu=runtime.is_gpu,
                                         max_cycle=scf_config.max_cycles,
                                         conv_tol=_constrained_tolerance(scf_config),
                                         grid_level=scf_config.grid_level)

        # Construct new density matrix with new occupation pattern
        dm_u = fch_calc.make_rdm1(scf_guess, occupation)

        # Apply the requested reversible occupation constraint.
        fch_calc = apply_occupation_method(
            fch_calc, scf_guess, occupation, occupation_method,
            maxvol_warmup_calls=maxvol_warmup_calls)
        logger.debug("Attached %s occupation controller", occupation_method)

        try:
            # Start new SCF with new density matrix
            fch_calc = run_constrained_scf(
                fch_calc, dm_u, logger,
                max_cycle=scf_config.max_cycles,
                diis_cycles=scf_config.diis_cycles,
                damping=scf_config.damping,
                second_order=scf_config.second_order,
                level_shift=scf_config.level_shift)
            if not fch_calc.converged:
                raise RuntimeError("FCH SCF did not converge for {} atom #{}".format(
                    self.symbol, self.ato_idx))

            _validate_electron_counts("FCH", fch_calc)

            # Check that the constrained core hole survived the SCF.
            # Select it by overlap, not by its position among occupation zeros.
            fch_overlap = (
                _as_numpy(fch_calc.mo_coeff[self.channel]).T
                @ fch_mol.intor("int1e_ovlp")
                @ _as_numpy(gs_data.mo_coeff[self.channel]))
            hole_idx = core_hole_index(
                fch_overlap, _as_numpy(fch_calc.mo_occ[self.channel]),
                self.orb_idx)
            c_hole = fch_calc.mo_coeff[self.channel][:, hole_idx]
            S = fch_mol.intor("int1e_ovlp")
            gs_coeff = gs_data.mo_coeff[self.channel][:, self.orb_idx]
            c_hole = _as_numpy(c_hole)
            gs_coeff = _as_numpy(gs_coeff)
            overlap = abs(c_hole @ S @ gs_coeff)
            logger.debug("Core hole overlap for {} atom #{}: {:.5f}".format(
                self.symbol, self.ato_idx, overlap))
            if overlap < CORE_HOLE_OVERLAP_TOL:
                raise RuntimeError("Core hole collapsed to ground state for {} atom #{} (overlap {:.5f} < {})".format(
                    self.symbol, self.ato_idx, overlap, CORE_HOLE_OVERLAP_TOL))
            state_diagnostics = _fch_state_diagnostics(
                fch_calc, scf_guess, occupation, S)
            if (state_diagnostics["spin_contamination"]
                    > FCH_SPIN_CONTAMINATION_TOL):
                logger.warning(
                    "FCH spin contamination exceeds tolerance\n%s",
                    format_log_fields({
                        "<S^2>": f"{state_diagnostics['spin_square']:.6f}",
                        "ideal <S^2>": (
                            f"{state_diagnostics['ideal_spin_square']:.6f}"),
                        "excess": (
                            f"{state_diagnostics['spin_contamination']:.6f}"),
                        "tolerance": FCH_SPIN_CONTAMINATION_TOL,
                    }))
            if (state_diagnostics["minimum_singular_value"]
                    < FCH_SUBSPACE_SINGULAR_TOL):
                logger.warning(
                    "FCH occupied subspace drift exceeds tolerance\n%s",
                    format_log_fields({
                        "minimum singular value": (
                            f"{state_diagnostics['minimum_singular_value']:.6f}"),
                        "tolerance": FCH_SUBSPACE_SINGULAR_TOL,
                        "occupied determinant": (
                            f"{state_diagnostics['occupied_determinant']:.6f}"),
                    }))
        finally:
            # store input/output
            self.output["fch"] = fch_calc.stdout.log.getvalue()
            self.data["fch"]   = pyscf_data(fch_calc)

            # close logfile of mol if exists
            fch_mol.stdout.close()
            
        log_scf_completion(
            logger, fch_calc, time.time() - start_time,
            occupation_method=occupation_method,
            core_hole_mo=hole_idx,
            core_hole_overlap=f"{overlap:.5f}",
            spin_square=f"{state_diagnostics['spin_square']:.6f}",
            ideal_spin_square=f"{state_diagnostics['ideal_spin_square']:.6f}",
            spin_contamination=(
                f"{state_diagnostics['spin_contamination']:.6f}"),
            occupied_determinant=(
                f"{state_diagnostics['occupied_determinant']:.6f}"),
            minimum_occupied_singular_value=(
                f"{state_diagnostics['minimum_singular_value']:.6f}"))
        return

    # run the XCH calculation
    def _run_xch(self, structure, gs_data, calculation, df_obj, logger,
                 runtime, logging_config, checkpoint, triplet=False,
                 target_idx=None, label=None, record=True, targets=None):
        """Run the XCH state, or with triplet=True its M_S = +-1 partner.

        The triplet keeps the FCH core hole and adds the electron to the
        lowest empty orbital of the other spin channel. target_idx places the
        electron in another FCH orbital; record=False keeps the result out
        of self.data. The excited electron must stay within the span of the
        FCH orbitals ``targets`` (default: the target alone). Returns the
        total energy.
        """
        
        start_time = time.time()
        
        # retrieve parameters
        pbc       = calculation.pbc
        charge    = calculation.charge
        spin      = calculation.spin
        basis     = calculation.basis
        xc        = calculation.xc
        solvent   = calculation.solvent
        calc_type = calculation.method
        scf_config = self.xch_scf
        stage = "xch_triplet" if triplet else "xch"
        if label is None:
            label = "XCH triplet" if triplet else "XCH"
        else:
            stage = label.lower().replace(" ", "_")
        electron_channel = 1 - self.channel if triplet else self.channel
        if triplet:
            spin += 4 * self.channel - 2
        occupation_method = self.config.occupation.value
        maxvol_warmup_calls = self.config.mom_warmup_calls
        logger.info("Starting calculation\n%s", format_log_fields({
            "occupation method": occupation_method,
            "MOM warm-up calls": (
                maxvol_warmup_calls if occupation_method == "mixed" else None),
        }))
        
        if runtime.is_gpu:
            data = self.data["fch"].to_gpu()
        else:
            data = self.data["fch"]

        scf_guess  = copy.deepcopy(data.mo_coeff)
        occupation = copy.deepcopy(data.mo_occ)

        # Add the excited electron to the lowest-energy ordinary FCH virtual.
        # The MO whose numerical index equals the GS electron count may
        # already be occupied in a non-Aufbau MOM solution.
        S = data.mol.intor("int1e_ovlp")
        S_np = _as_numpy(S)
        hole_idx = _fch_core_hole_index(
            data, gs_data, self.channel, self.orb_idx, S)
        if target_idx is None:
            target_idx = _xch_target_index(
                data, -1 if triplet else hole_idx, electron_channel)
        reference = _as_numpy(data.mo_coeff[electron_channel])[
            :, list(targets) if targets is not None else [target_idx]]
        if _as_numpy(occupation[electron_channel])[target_idx] != 0:
            raise RuntimeError(
                f"Selected XCH target orbital {target_idx} is already occupied")
        occupation[electron_channel][target_idx] = 1

        intended_counts = list(_occupation_counts(occupation))
        expected_counts = list(data.nelec)
        expected_counts[electron_channel] += 1
        if intended_counts != expected_counts:
            raise RuntimeError(
                f"XCH target has electron counts {tuple(intended_counts)}, "
                f"expected {tuple(expected_counts)}")
        logger.debug(
            "XCH target for %s atom #%s: FCH core hole MO %d, excited MO %d",
            self.symbol, self.ato_idx, hole_idx, target_idx)

        # make XCH molecule
        xch_mol = ase_to_mole(structure, charge=charge, spin=spin, basis=basis,
                              pbc=pbc, verbose=logging_config.pyscf_verbosity,
                              print_output=logging_config.pyscf_console,
                              log_file=logging_config.pyscf_logfile,
                              is_gpu=runtime.is_gpu, append=True,
                              log_context={
                                  "site": f"{self.symbol}:{self.ato_idx}",
                                  "stage": label,
                                  "channel": ("alpha", "beta")[self.channel],
                                  "calculator": calc_type.upper(),
                                  "xc": (("LDA" if xc is None else xc)
                                         if "KS" in calc_type.upper() else None),
                                  "occupation": occupation_method,
                                  "mom_warmup_calls": (
                                      maxvol_warmup_calls
                                      if occupation_method == "mixed" else None),
                              })

        # define new SCF calculator
        xch_calc = make_pyscf_calculator(xch_mol, xc=xc, calc_type=calc_type,
                                         pbc=pbc, solvent=solvent,
                                         dens_fit=df_obj,
                                         density_fit=calculation.density_fit,
                                         x2c=calculation.x2c,
                                         calc_name=os.path.join(
                                             runtime.work_directory,
                                             f"{self.symbol}_{self.ato_idx}_{stage}"),
                                         save=(record and checkpoint is not None
                                               and checkpoint.pyscf_chkfiles),
                                         is_gpu=runtime.is_gpu,
                                         max_cycle=scf_config.max_cycles,
                                         conv_tol=_constrained_tolerance(scf_config),
                                         grid_level=scf_config.grid_level)

        # Construct new density matrix with new occupation pattern
        dm_u = xch_calc.make_rdm1(scf_guess, occupation)

        # Apply the same occupation constraint used for FCH.
        xch_calc = apply_occupation_method(
            xch_calc, scf_guess, occupation, occupation_method,
            maxvol_warmup_calls=maxvol_warmup_calls)
        logger.debug("Attached %s occupation controller", occupation_method)

        try:
            # Start new SCF with new density matrix
            xch_calc = run_constrained_scf(
                xch_calc, dm_u, logger,
                max_cycle=scf_config.max_cycles,
                diis_cycles=scf_config.diis_cycles,
                damping=scf_config.damping,
                second_order=scf_config.second_order,
                level_shift=scf_config.level_shift)
            if not xch_calc.converged:
                raise RuntimeError("{} SCF did not converge for {} atom #{}".format(
                    label, self.symbol, self.ato_idx))
            _validate_electron_counts(label, xch_calc)

            xch_coeff = _as_numpy(xch_calc.mo_coeff[self.channel])
            xch_occ = _as_numpy(xch_calc.mo_occ[self.channel])
            fch_coeff = _as_numpy(data.mo_coeff[self.channel])
            xch_overlap = xch_coeff.T @ S @ fch_coeff

            unoccupied = np.flatnonzero(xch_occ == 0)
            core_overlaps = np.abs(xch_overlap[unoccupied, hole_idx])
            core_overlap = float(core_overlaps.max()) if core_overlaps.size else 0.0
            if core_overlap < CORE_HOLE_OVERLAP_TOL:
                raise RuntimeError(
                    "{} core hole collapsed for {} atom #{} "
                    "(overlap {:.5f} < {})".format(
                        label, self.symbol, self.ato_idx, core_overlap,
                        CORE_HOLE_OVERLAP_TOL))

            electron_occ = _as_numpy(xch_calc.mo_occ[electron_channel])
            electron_coeff = _as_numpy(xch_calc.mo_coeff[electron_channel])
            occupied = np.flatnonzero(electron_occ == 1)
            target_weights = np.sum(
                (electron_coeff[:, occupied].T @ S_np @ reference)**2, axis=1)
            target_overlap = (float(np.sqrt(target_weights.max()))
                              if target_weights.size else 0.0)
            if target_overlap < XCH_ORBITAL_OVERLAP_TOL:
                raise RuntimeError(
                    "{} excited electron collapsed for {} atom #{} "
                    "(target MO {} overlap {:.5f} < {})".format(
                        label, self.symbol, self.ato_idx, target_idx, target_overlap,
                        XCH_ORBITAL_OVERLAP_TOL))
            logger.debug(
                "XCH validation for %s atom #%s: core-hole overlap %.5f, "
                "excited-orbital overlap %.5f",
                self.symbol, self.ato_idx, core_overlap, target_overlap)
        finally:
            if record:
                self.output[stage] = xch_calc.stdout.log.getvalue()
                self.data[stage]   = pyscf_data(xch_calc)

            # close logfile of mol if exists
            xch_mol.stdout.close()

        log_scf_completion(
            logger, xch_calc, time.time() - start_time,
            occupation_method=occupation_method,
            core_hole_overlap=f"{core_overlap:.5f}",
            spectator_mo=target_idx,
            spectator_overlap=f"{target_overlap:.5f}")
        
        return float(xch_calc.e_tot)
    
    def _run_roks(self, structure, gs_data, calculation, df_obj, logger,
                  runtime):
        """Spin-pure XCH energy from restricted open-shell Kohn-Sham.

        Starts from the FCH orbitals of the core-hole channel with the
        electron in the lowest FCH virtual and minimizes the singlet energy,
        so the excited orbital relaxes into the lowest state it reaches.
        Only loss of the core hole is rejected. Stores the mixed and triplet
        determinants as "xch" and "xch_triplet", so that
        2 E(xch) - E(xch_triplet) is the ROKS energy.
        """
        start_time = time.time()
        fch = self.data["fch"].to_cpu()
        ch = self.channel
        S = _as_numpy(fch.mol.intor("int1e_ovlp"))
        hole = _fch_core_hole_index(fch, gs_data.to_cpu(), ch, self.orb_idx, S)
        coeff = np.array(_as_numpy(fch.mo_coeff[ch]), dtype=float)
        docc = np.flatnonzero(_as_numpy(fch.mo_occ[ch]) == 1)
        target = _xch_target_index(fch, hole, ch)

        def molecule(spin):
            return ase_to_mole(structure, charge=calculation.charge, spin=spin,
                               basis=calculation.basis, pbc=calculation.pbc,
                               verbose=0, print_output=False,
                               is_gpu=runtime.is_gpu)

        calc = make_pyscf_calculator(molecule(calculation.spin),
                                     xc=calculation.xc,
                                     calc_type=calculation.method,
                                     pbc=calculation.pbc,
                                     solvent=calculation.solvent,
                                     dens_fit=df_obj,
                                     density_fit=calculation.density_fit,
                                     x2c=calculation.x2c, is_gpu=runtime.is_gpu,
                                     grid_level=self.xch_scf.grid_level)
        solver = ROKSSolver(calc, docc, hole, target, ch)
        solver.run(coeff, max_iter=self.xch_scf.max_cycles)
        if not solver.converged:
            raise RuntimeError(
                "ROKS did not converge in {} iterations for {} atom #{}".format(
                    solver.iterations, self.symbol, self.ato_idx))
        core = float(abs(solver.coeff[:, hole] @ S @ coeff[:, hole]))
        if core < CORE_HOLE_OVERLAP_TOL:
            raise RuntimeError(
                "ROKS core hole collapsed for {} atom #{} "
                "(overlap {:.5f} < {})".format(
                    self.symbol, self.ato_idx, core, CORE_HOLE_OVERLAP_TOL))
        spins = (calculation.spin, calculation.spin + 4 * ch - 2)
        for name, spin, (energy, fock), state in zip(
                ("xch", "xch_triplet"), spins, solver.parts, solver.states):
            mo_energy = np.stack([np.diag(solver.coeff.T @ fock[s] @ solver.coeff)
                                  for s in (0, 1)])
            self.data[name] = pyscf_data.from_arrays(
                mol=molecule(spin), e_tot=energy,
                nelec=tuple(int(n) for n in state.sum(axis=1)),
                mo_coeff=np.stack([solver.coeff, solver.coeff]),
                mo_occ=state, mo_energy=mo_energy)
            self.output[name] = ""
        logger.info("ROKS converged\n%s", format_log_fields({
            "iterations": solver.iterations,
            "E(ROKS)": f"{solver.energy:.8f} Ha",
            "core-hole overlap": f"{core:.5f}",
            "frozen core rotations (max gradient, est. error)": (
                f"{solver.frozen_gradient:.1e} Ha, "
                f"{solver.frozen_error * units.Ha * 1e3:.3f} meV"),
            "time": f"{time.time() - start_time:.1f} s",
        }))
        return solver.energy

    def _run_xch_lowest(self, structure, gs_data, calculation, df_obj, logger,
                        runtime, logging_config, checkpoint):
        """Run XCH from every FCH virtual within xch_window (eV) of the lowest
        and keep the lowest converged state as the XCH.

        Each run may mix the candidate orbitals; it must keep the core hole
        and its excited electron within their span.
        """
        fch = self.data["fch"].to_cpu()
        S = _as_numpy(fch.mol.intor("int1e_ovlp"))
        hole = _fch_core_hole_index(fch, gs_data.to_cpu(), self.channel,
                                    self.orb_idx, S)
        occ = _as_numpy(fch.mo_occ[self.channel])
        eps = _as_numpy(fch.mo_energy[self.channel])
        virtual = np.flatnonzero(occ == 0)
        virtual = virtual[virtual != hole]
        virtual = virtual[np.argsort(eps[virtual])]
        window = self.config.xch_window / units.Ha
        candidates = [int(v) for v in virtual
                      if eps[v] - eps[virtual[0]] <= window + 1e-12]
        self._xch_targets = candidates
        results = {}
        for target in candidates:
            try:
                results[target] = self._run_xch(
                    structure, gs_data, calculation, df_obj,
                    with_log_context(logger, stage=f"XCH from MO {target}"),
                    runtime, logging_config, checkpoint, target_idx=target,
                    targets=candidates, label=f"XCH from MO {target}")
            except RuntimeError as error:
                logger.warning("XCH from MO %d failed: %s", target, error)
        if not results:
            raise RuntimeError("XCH failed from every candidate orbital for "
                               "{} atom #{}".format(self.symbol, self.ato_idx))
        best = min(results, key=results.get)
        self._xch_start = best
        for target in candidates:
            stage = f"xch_from_mo_{target}"
            if target == best:
                self.data["xch"] = self.data.pop(stage)
                self.output["xch"] = self.output.pop(stage)
            else:
                self.data.pop(stage, None)
                self.output.pop(stage, None)
        logger.info("Lowest XCH state\n%s", format_log_fields({
            "candidate MOs": candidates,
            "started from MO": best,
            "energies (eV, relative)": [
                round((results[t] - results[best]) * units.Ha, 4)
                for t in candidates if t in results],
        }))
        return results[best]

    # run MBXAS from a set of pySCF calculations
    def _run_mbxas(self, gs_data, logger):

        start_time = time.time()
        logger.info("Starting calculation")

        xch_data = self.data["xch"].to_cpu() if "xch" in self.data else None
        xch_energy = None
        if "xch_triplet" in self.data:
            mixed = float(self.data["xch"].e_tot)
            triplet = float(self.data["xch_triplet"].e_tot)
            xch_energy = 2 * mixed - triplet
            logger.info("Spin purification\n%s", format_log_fields({
                "E(XCH)": f"{mixed:.8f} Ha",
                "E(XCH triplet)": f"{triplet:.8f} Ha",
                "E(XCH purified)": f"{xch_energy:.8f} Ha",
                "shift": f"{(mixed - triplet) * units.Ha:+.3f} eV",
            }))
        energies, absorption, mb_ovlp, dip_KS, b_ovlp = run_MBXAS_pyscf(
            gs_data.mol, gs_data.to_cpu(), self.data["fch"].to_cpu(),
            self.orb_idx, channel=self.channel, xch_calc=xch_data,
            xch_reference=self.config.xch_reference.value,
            xch_energy=xch_energy)

        self.mbxas = {
            "energies"   : energies,
            "absorption" : absorption,
            "mb_overlap" : mb_ovlp,
            "dipole_KS"  : dip_KS,
            "basis_ovlp" : b_ovlp
            }
        if xch_data is not None:
            fch = self.data["fch"].to_cpu()
            S = _as_numpy(fch.mol.intor("int1e_ovlp"))
            hole = _fch_core_hole_index(
                fch, gs_data.to_cpu(), self.channel, self.orb_idx, S)
            weights = _excited_orbital_weights(fch, xch_data, self.channel,
                                               hole, S)
            self.mbxas["xch_orbital_weights"] = weights
            leading = np.argsort(weights)[::-1][:2]
            logger.info("XCH excited orbital: %s", ", ".join(
                f"{weights[i]:.0%} FCH MO {i}" for i in leading))

        logger.info("Finished in %.1f s", time.time() - start_time)
        return

    def _run_delta_scf(self, structure, gs_data, calculation, df_obj, logger,
                       runtime, logging_config, checkpoint, purify):
        """Replace the energies of bright bound final states by Delta-SCF.

        Each selected state is an XCH calculation with the electron in that
        FCH orbital (spin-purified like the main XCH). Its energy relative to
        the main XCH moves the stick; the first transition and the alignment
        reference are unchanged. A failed state keeps its orbital energy.
        """
        start_time = time.time()
        logger.warning(
            "delta_scf_states is experimental: corrected states and the rest "
            "of the spectrum lie on different energy scales, and satellites "
            "keep the uncorrected energies")
        fch = self.data["fch"].to_cpu()
        gs = gs_data.to_cpu()
        ch = self.channel
        energies = np.array(self.mbxas["energies"], dtype=float)
        absorption = np.asarray(self.mbxas["absorption"])
        hole = core_hole_index(
            self.mbxas["mb_overlap"][ch], fch.mo_occ[ch], self.orb_idx)
        _, _, virtual = occ_unocc_indices(
            gs.mo_occ[ch], fch.mo_occ[ch], self.orb_idx, core_hole_idx=hole)
        eps = np.asarray(fch.mo_energy[ch])[virtual]
        intensity = energies * np.mean(absorption**2, axis=0)
        first = int(np.flatnonzero(
            virtual == _xch_target_index(fch, hole, ch))[0])

        order = np.argsort(eps)
        groups = []
        for j in order:
            if groups and eps[j] - eps[groups[-1][-1]] < DEGENERATE_ORBITAL_TOL:
                groups[-1].append(j)
            else:
                groups.append([j])
        bright = DELTA_SCF_MIN_INTENSITY * intensity.max()
        selected = [
            group for group in groups
            if first not in group and eps[group[0]] < 0
            and intensity[group].sum() >= bright
        ][:self.config.delta_scf_states]

        def state_energy(group, label):
            mixed = self._run_xch(
                structure, gs_data, calculation, df_obj, logger, runtime,
                logging_config, checkpoint, target_idx=int(virtual[group[0]]),
                label=label, record=False)
            if not purify:
                return mixed
            partner = _triplet_partner(fch, ch, virtual[group])
            triplet = self._run_xch(
                structure, gs_data, calculation, df_obj, logger, runtime,
                logging_config, checkpoint, triplet=True,
                target_idx=partner, label=label + " triplet", record=False)
            return 2 * mixed - triplet

        reference = float(self.data["xch"].e_tot)
        if purify:
            reference = 2 * reference - float(self.data["xch_triplet"].e_tot)
        ceiling = energies[first] + float(fch.e_tot) - reference

        status = np.zeros(len(energies), dtype=np.int8)
        status[[j for group in groups if first in group for j in group]] = 1
        corrected = energies.copy()
        for group in selected:
            target = group[0]
            label = f"dSCF MO {int(virtual[target])}"
            try:
                value = energies[first] + state_energy(group, label) - reference
                if not energies[first] <= value <= ceiling:
                    raise RuntimeError(
                        "energy {:.2f} eV outside the bound range "
                        "[{:.2f}, {:.2f}] eV".format(
                            value * units.Ha, energies[first] * units.Ha,
                            ceiling * units.Ha))
            except (RuntimeError, ValueError) as error:
                status[group] = -1
                logger.warning("%s failed, orbital energy kept: %s", label, error)
                continue
            corrected[group] = value
            status[group] = 1
            logger.info("%s: %+.3f eV -> %+.3f eV above the first peak",
                        label, (energies[target] - energies[first]) * units.Ha,
                        (value - energies[first]) * units.Ha)

        self.mbxas["energies_rigid"] = energies
        self.mbxas["energies"] = corrected
        self.mbxas["delta_scf_status"] = status
        failed = int(np.sum([status[g[0]] == -1 for g in selected]))
        summary = format_log_fields({
            "states": len(selected),
            "corrected": len(selected) - failed,
            "failed": failed,
        })
        if failed:
            logger.warning("Finished in %.1f s with failures\n%s",
                           time.time() - start_time, summary)
        else:
            logger.info("Finished in %.1f s\n%s",
                        time.time() - start_time, summary)
        return
