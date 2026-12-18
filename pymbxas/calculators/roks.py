"""Restricted open-shell Kohn-Sham (ROKS) energy of a core-excited singlet.

The singlet energy is E_S = 2 E[M] - E[T], with the mixed (M) and triplet (T)
determinants built from one set of spin-restricted orbitals: doubly occupied
orbitals D, the singly occupied core orbital c and excited orbital a
(Kowalczyk et al., J. Chem. Phys. 138, 164101 (2013)). E_S is minimized over
orbital rotations with the core-doubly-occupied rotations frozen, which keeps
the core hole from filling.
"""

import numpy as np
from scipy.linalg import expm

WEIGHTS = (2.0, -1.0)


def occupations(nmo, docc, core, excited, channel):
    """Occupations (2, nmo) of the mixed and triplet determinants.

    The mixed determinant holds the excited electron in ``channel`` and the
    core electron in the other channel; the triplet holds both there.
    """
    other = 1 - channel
    mixed = np.zeros((2, nmo))
    triplet = np.zeros((2, nmo))
    mixed[:, docc] = triplet[:, docc] = 1.0
    mixed[channel, excited] = 1.0
    mixed[other, core] = 1.0
    triplet[other, [core, excited]] = 1.0
    return mixed, triplet


def rotation_pairs(nmo, docc, core, excited):
    """Non-redundant rotations (p, q), p < q in block order, without c-D."""
    docc = set(int(i) for i in docc)
    occupied = sorted(docc) + [core, excited]
    pairs = []
    for i, p in enumerate(occupied):
        for q in list(occupied[i + 1:]) + [r for r in range(nmo)
                                           if r not in docc
                                           and r not in (core, excited)]:
            if p in docc and q in docc:
                continue
            if {p, q} & {core} and {p, q} & docc:
                continue
            pairs.append((p, q))
    return np.array(pairs, dtype=int)


class ROKSSolver:
    """Minimize the ROKS singlet energy for a UKS calculator's functional."""

    def __init__(self, calc, docc, core, excited, channel):
        self.calc = calc
        self.docc = np.asarray(docc, dtype=int)
        self.core = int(core)
        self.excited = int(excited)
        self.channel = int(channel)
        self.is_gpu = type(calc).__module__.startswith("gpu4pyscf")
        self.h1e = calc.get_hcore()
        self.nfev = 0

    def _to_device(self, array):
        if self.is_gpu:
            import cupy
            return cupy.asarray(array)
        return array

    @staticmethod
    def _to_host(array):
        return array.get() if hasattr(array, "get") else np.asarray(array)

    def determinant(self, coeff, occ):
        """Energy and spin Fock matrices (host arrays) of one determinant."""
        dm = self._to_device(np.stack([
            (coeff[:, occ[s] > 0] @ coeff[:, occ[s] > 0].T) for s in (0, 1)]))
        veff = self.calc.get_veff(self.calc.mol, dm)
        energy = float(self.calc.energy_tot(dm, self.h1e, veff))
        return energy, self._to_host(self.h1e + veff)

    def evaluate(self, coeff):
        """ROKS energy, its MO-basis gradient matrix and both determinants."""
        self.nfev += 1
        nmo = coeff.shape[1]
        states = occupations(nmo, self.docc, self.core, self.excited,
                             self.channel)
        total, grad = 0.0, np.zeros((nmo, nmo))
        parts = []
        for weight, occ in zip(WEIGHTS, states):
            energy, fock = self.determinant(coeff, occ)
            parts.append((energy, fock))
            total += weight * energy
            for s in (0, 1):
                f_mo = coeff.T @ fock[s] @ coeff
                grad += weight * 2.0 * f_mo * (occ[s][None, :] - occ[s][:, None])
        return total, grad, parts, states

    def preconditioner(self, coeff, parts, states, pairs):
        """Diagonal orbital Hessian from the spin orbital energies of both
        determinants. For the core-excited pair the two spin channels nearly
        cancel, which a spin-averaged estimate misses by orders of magnitude.
        """
        p, q = pairs[:, 0], pairs[:, 1]
        hdiag = np.zeros(len(pairs))
        for weight, (_, fock), occ in zip(WEIGHTS, parts, states):
            for s in (0, 1):
                eps = np.einsum("ip,ij,jp->p", coeff, fock[s], coeff)
                hdiag += weight * 2.0 * (occ[s][p] - occ[s][q]) * (eps[q] - eps[p])
        return np.maximum(np.abs(hdiag), 0.1)

    def run(self, coeff, gtol=1e-5, max_iter=200, max_step=0.2, memory=10,
            log=None):
        """Optimize from restricted orbitals ``coeff`` (host array) until the
        gradient norm is below ``gtol``."""
        coeff = np.array(coeff, dtype=float, copy=True)
        nmo = coeff.shape[1]
        pairs = rotation_pairs(nmo, self.docc, self.core, self.excited)
        energy, grad_mat, parts, states = self.evaluate(coeff)
        g = grad_mat[pairs[:, 0], pairs[:, 1]]
        hdiag = self.preconditioner(coeff, parts, states, pairs)
        history = []
        self.converged = False
        for it in range(max_iter):
            gnorm = float(np.linalg.norm(g))
            if log is not None:
                log(f"ROKS iter {it:3d}  E = {energy:.10f}  |g| = {gnorm:.2e}")
            if gnorm < gtol:
                self.converged = True
                break
            q = g.copy()
            alphas = []
            for s, y, rho in reversed(history):
                a = rho * (s @ q)
                alphas.append(a)
                q -= a * y
            r = q / hdiag
            for (s, y, rho), a in zip(history, reversed(alphas)):
                b = rho * (y @ r)
                r += (a - b) * s
            step = -r
            if step @ g >= 0:
                step = -g / hdiag
                history.clear()
            scale = min(1.0, max_step / max(np.max(np.abs(step)), 1e-16))
            step *= scale
            for _ in range(8):
                kappa = np.zeros((nmo, nmo))
                kappa[pairs[:, 0], pairs[:, 1]] = step
                kappa -= kappa.T
                trial = coeff @ expm(kappa)
                e_new, gm_new, p_new, _ = self.evaluate(trial)
                if e_new <= energy + 1e-4 * (step @ g):
                    break
                step *= 0.5
                history.clear()
            else:
                break
            g_new = gm_new[pairs[:, 0], pairs[:, 1]]
            y = g_new - g
            if step @ y > 1e-12:
                history.append((step, y, 1.0 / (step @ y)))
                history = history[-memory:]
            coeff, energy, grad_mat, parts, g = trial, e_new, gm_new, p_new, g_new
        self.coeff, self.energy, self.parts, self.states = (
            coeff, energy, parts, states)
        frozen = np.array([(min(p, self.core), max(p, self.core))
                           for p in self.docc])
        g_frozen = grad_mat[frozen[:, 0], frozen[:, 1]]
        eps = np.diag(coeff.T @ (0.5 * (parts[0][1][0] + parts[0][1][1])) @ coeff)
        h_frozen = 4.0 * np.abs(eps[frozen[:, 1]] - eps[frozen[:, 0]])
        self.frozen_gradient = float(np.max(np.abs(g_frozen)))
        self.frozen_error = float(np.sum(g_frozen**2 / (2.0 * h_frozen)))
        self.iterations = it
        return energy
