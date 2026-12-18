"""SCF execution helpers for constrained core-excited calculations."""

from dataclasses import dataclass

from pymbxas.io.config import format_log_fields


@dataclass(frozen=True)
class SCFAttempt:
    """One stage in an adaptive constrained-SCF calculation."""

    solver: str
    cycles: int
    converged: bool
    best_gradient: float


class _BestOrbitalState:
    """Retain the lowest-gradient orbitals without moving GPU arrays to CPU."""

    def __init__(self, previous_callback=None):
        self.previous_callback = previous_callback
        self.gradient = float("inf")
        self.mo_coeff = None
        self.mo_occ = None
        self.macro_cycles = 0

    def __call__(self, envs):
        gradient = envs.get("norm_gorb")
        mo_coeff = envs.get("mo_coeff")
        mo_occ = envs.get("mo_occ")
        if gradient is not None and mo_coeff is not None and mo_occ is not None:
            value = float(gradient.item() if hasattr(gradient, "item") else gradient)
            if value < self.gradient:
                self.gradient = value
                self.mo_coeff = mo_coeff.copy()
                self.mo_occ = mo_occ.copy()
        if "imacro" in envs:
            self.macro_cycles = max(
                self.macro_cycles, int(envs["imacro"]) + 1)
        if callable(self.previous_callback):
            self.previous_callback(envs)

    def density(self, calculator):
        if self.mo_coeff is None:
            return calculator.make_rdm1()
        return calculator.make_rdm1(self.mo_coeff, self.mo_occ)


def normalize_scf_recovery_settings(diis_cycles=50, damping=0.2,
                                    second_order=False):
    """Validate and normalize the public adaptive-SCF controls."""
    if isinstance(diis_cycles, bool) or not isinstance(diis_cycles, int):
        raise ValueError("scf_diis_cycles must be an integer")
    if diis_cycles < 1:
        raise ValueError("scf_diis_cycles must be positive")
    if isinstance(damping, bool) or not isinstance(damping, (int, float)):
        raise ValueError("scf_damping must be a non-negative number")
    if damping < 0:
        raise ValueError("scf_damping must be a non-negative number")
    if not isinstance(second_order, bool):
        raise ValueError("scf_second_order must be a boolean")
    return {
        "scf_diis_cycles": int(diis_cycles),
        "scf_damping": float(damping),
        "scf_second_order": second_order,
    }


def _record_attempt(calculator, solver, tracker, cycles=None):
    return SCFAttempt(
        solver=solver,
        cycles=(int(getattr(calculator, "cycles", 0))
                if cycles is None else int(cycles)),
        converged=bool(calculator.converged),
        best_gradient=tracker.gradient,
    )


def _log_retry(log, attempt, next_solver, **settings):
    details = {
        "solver": attempt.solver,
        "cycles": attempt.cycles,
        "best orbital gradient": f"{attempt.best_gradient:.3g}",
        "next solver": next_solver,
    }
    details.update(settings)
    log.warning("SCF stage did not converge\n%s", format_log_fields(details))


def _log_exhausted(log, attempt):
    log.warning(
        "Constrained SCF recovery exhausted\n%s",
        format_log_fields({
            "solver": attempt.solver,
            "cycles": attempt.cycles,
            "best orbital gradient": f"{attempt.best_gradient:.3g}",
            "second-order SCF": "disabled to preserve state tracking",
        }))


def run_constrained_scf(calculator, dm0, log, *, max_cycle, diis_cycles=50,
                        damping=0.2, second_order=False, level_shift=0.0):
    """Run constrained SCF with DIIS, then damped DIIS, then optionally a
    level-shifted DIIS and SOSCF.

    All stages retain the occupation pattern installed on ``calculator``.
    Failed stages restart from the lowest-gradient orbitals observed so far.
    ``max_cycle`` bounds the total number of iterations over all stages.
    """
    max_cycle = int(max_cycle)
    diis_cycles = int(diis_cycles)
    if max_cycle < 1 or diis_cycles < 1:
        raise ValueError("SCF cycle budgets must be positive")
    if damping < 0:
        raise ValueError("SCF damping must be non-negative")
    if not isinstance(second_order, bool):
        raise ValueError("second_order must be a boolean")

    tracker = _BestOrbitalState(getattr(calculator, "callback", None))
    calculator.callback = tracker
    attempts = []
    used_cycles = 0

    def finish(result):
        result._pymbxas_scf_attempts = tuple(attempts)
        return result

    # Stage 1: ordinary DIIS.
    calculator.max_cycle = min(diis_cycles, max_cycle)
    calculator.kernel(dm0=dm0)
    attempt = _record_attempt(calculator, "DIIS", tracker)
    attempts.append(attempt)
    used_cycles += attempt.cycles
    if calculator.converged or used_cycles >= max_cycle:
        return finish(calculator)

    # Stage 2: restart from the best orbitals with a fresh DIIS history and
    # damping. A level shift is not used: it slows the final convergence.
    remaining = max_cycle - used_cycles
    damped_cycles = (min(diis_cycles, remaining)
                     if second_order or level_shift else remaining)
    if damped_cycles:
        _log_retry(log, attempt, "damped DIIS", damping=damping)
        calculator.damp = float(damping)
        calculator.diis_start_cycle = max(3, int(calculator.diis_start_cycle))
        calculator.max_cycle = damped_cycles
        calculator.kernel(dm0=tracker.density(calculator))
        attempt = _record_attempt(calculator, "damped DIIS", tracker)
        attempts.append(attempt)
        used_cycles += attempt.cycles
        if calculator.converged or used_cycles >= max_cycle:
            if not calculator.converged:
                _log_exhausted(log, attempt)
            return finish(calculator)

    # Stage 3: shift the empty orbitals of the constrained occupation up, which
    # damps flips between nearly degenerate orbitals (STEP, Carter-Fenk and
    # Herbert, JCTC 16, 5067 (2020)). The shift does not move the solution.
    if level_shift:
        remaining = max_cycle - used_cycles
        shifted_cycles = min(diis_cycles, remaining) if second_order else remaining
        _log_retry(log, attempt, "level-shifted DIIS", level_shift=level_shift)
        calculator.level_shift = float(level_shift)
        calculator.max_cycle = shifted_cycles
        calculator.kernel(dm0=tracker.density(calculator))
        attempt = _record_attempt(calculator, "level-shifted DIIS", tracker)
        attempts.append(attempt)
        used_cycles += attempt.cycles
        calculator.level_shift = 0.0
        if calculator.converged or used_cycles >= max_cycle:
            if not calculator.converged:
                _log_exhausted(log, attempt)
            return finish(calculator)

    # Stage 4: second-order orbital optimization is effective near a DIIS
    # plateau, but its continuous orbital rotations do not reapply MOM/maxvol.
    # It is therefore an explicit diagnostic opt-in for constrained states.
    if not second_order:
        _log_exhausted(log, attempt)
        return finish(calculator)

    _log_retry(log, attempt, "second-order SCF")
    newton = calculator.newton()
    newton.callback = tracker
    newton.max_cycle = max_cycle - used_cycles
    tracker.macro_cycles = 0
    newton.kernel(mo_coeff=tracker.mo_coeff, mo_occ=tracker.mo_occ)
    attempts.append(_record_attempt(
        newton, "second-order SCF", tracker, cycles=tracker.macro_cycles))
    return finish(newton)


__all__ = [
    "SCFAttempt", "normalize_scf_recovery_settings", "run_constrained_scf",
]
