# Many-body terms: shake-up, spectator and shake-down

The main spectrum in [method.md](method.md) contains one excitation per stick: the core electron goes into an empty orbital $f$. Because the final-state orbitals are relaxed, the ground state also overlaps with final determinants in which valence electrons have been promoted as well. These configurations carry the satellite intensity (shake-up), and their weight is taken from the main line. PyMBXAS evaluates them with the explicit determinant expansion of the MBXAS approach [1-3], in both spin channels, and organizes the result by the number of extra electron-hole pairs.

## Orders

Write $ij$ for a final state with $i$ extra valence pairs in the excited spin channel and $j$ in the other (spectator) channel. Terms are grouped by total order $i+j$:

| `f_order` | Adds | Terms |
|---|---|---|
| 1 | f1 | $10$: the main transitions, with the spectator channel unexcited |
| 2 | f2 | $20 + 11$ |
| 3 | f3 | $30 + 21 + 12$ |

`get_mbxas_spectra(f_order=n)` returns the cumulative spectrum through order $n$. `get_mbxas_decomposition` returns each order separately as well. Orders above 3 are supported but enumerated exhaustively, so they are practical only for small molecules.

## Excited channel

With $A$, $K$ and the f1 amplitude $M_f$ (which already contains $\det A$) from [method.md](method.md#transition-amplitude), one extra pair promotes an electron from occupied FCH orbital $v$ to empty orbital $c$ while the core electron goes to $f$. Its amplitude and energy are

$$M_{fcv} = M_f K_{cv} - M_c K_{fv}, \qquad E_{fcv} = E_f + \varepsilon_c - \varepsilon_v .$$

Each configuration is counted once, with $c < f$. In general, a configuration with $k$ extra pairs (holes $v_1 \ldots v_k$, empty orbitals $c_1 \ldots c_k$ and $f$) has the amplitude obtained by Laplace expansion: each one-body amplitude $M$ over the $k+1$ empty orbitals is multiplied by the complementary $k \times k$ minor of $K$ with its alternating sign. This is a determinant of a $(k+1) \times (k+1)$ matrix whose first column holds the one-body amplitudes, and it reproduces the explicit MB2 and MB3 expressions of [1-3].

## Spectator channel

The spectator channel has no core hole, so it does not absorb. Its electrons still relax, and the photon can leave them in an excited configuration. For a spectator configuration that replaces occupied orbitals $V$ with empty orbitals $C$ (both of size $j$), the probability and energy cost are

$$W_{CV} = |\det A_\text{s}|^2 \, |\det K_\text{s}[C, V]|^2, \qquad \Delta E_{CV} = \sum_{c \in C} \varepsilon_c - \sum_{v \in V} \varepsilon_v ,$$

with $A_\text{s}$ and $K_\text{s} = A'_\text{s} A_\text{s}^{-1}$ built as in the excited channel but without removing a core orbital. Order zero is the unexcited spectator, $W = |\det A_\text{s}|^2$ with $\Delta E = 0$.

## Combining the two channels

A complete final state pairs an excited-channel stick (energy $E$, amplitude $M$) with a spectator configuration. Its stick has

$$E_\text{final} = E + \Delta E_{CV}, \qquad I = E_\text{final} \cdot \tfrac{1}{3} \sum_x |M_x|^2 \cdot W_{CV},$$

where the photon-energy factor uses the complete final energy, so position and weight of the stick stay consistent. All sticks are broadened once with the requested `sigma`. No order is rescaled or normalized: the determinant factors already set the intensity balance between the main line and its satellites.

## Shake-up and shake-down

A promotion with $\varepsilon_c < \varepsilon_v$ lowers the energy: relaxation around the core hole can push an FCH virtual below an occupied orbital. A configuration is labeled **shake-down** when any of its promotions, in either channel, has negative energy, and **shake-up** otherwise. Both kinds are part of the physical spectrum. The decomposition reports them separately for each order above f1; f1 itself has no shake-down part.

## Selecting configurations

The number of configurations grows rapidly with order and basis size, so f2 and f3 are evaluated with the adaptive searches of the plane-wave implementation [3]. The searches decide only which configurations to evaluate. Each retained configuration gets its exact amplitude or weight.

1. **Energy window.** A pair $(c, v)$ is considered only if $\varepsilon_c - \varepsilon_v$ does not exceed the width of the requested energy range plus $6\sigma$. A final stick is kept only if its energy lies within the requested range extended by $6\sigma$ on each side. The final orbital $f$ is not restricted by the pair window.
2. **Ranking.** Pairs are ranked by $|\det A \, K_{cv}|^2$.
3. **Decreasing threshold.** The search admits pairs (f2) or products of two pairs (f3 and spectator doubles) above a threshold, then lowers the threshold. f2 and f3 start at $0.07$ and spectator doubles at $0.7 \cdot$`tol`; each step multiplies the threshold by $0.7$. Once the retained configurations exceed a buffer size (104,857 for f2 and f3, 1,048,576 for spectator doubles), the reduction slows as the count grows.
4. **Convergence.** For the accumulated weight $s_k$ after step $k$, the search stops when $|\Delta s| <$ `tol`, $|\Delta^2 s| < 0.5\,$`tol` and $\Delta^2 s \cdot \Delta^3 s <$ `tol`$^2$, where $\Delta$ are backward differences. It also stops when every energy-allowed pair has been used, and after 200 steps with a warning.

Spectator singles use every energy-allowed pair. If a search would retain more than `max_configurations` sticks (two million by default), it raises an error instead of returning a truncated spectrum.

## Captured overlap

How much of the available overlap the included orders capture can be computed without enumerating configurations. Stacking all considered FCH orbitals of one channel against its GS occupied space as $B = \begin{pmatrix} A \\ A' \end{pmatrix}$, the Cauchy-Binet formula gives the total weight of all determinants that can be built from them:

$$P_\text{available} = \det\left(B^\dagger B\right).$$

The decomposition's `overlap` entry compares the summed weights of the retained configurations, grouped by total order and multiplied across the two channels, with the product of both channels' $P_\text{available}$. A ratio near one means the truncation in order and the screening have captured nearly all of the overlap. It is a convergence check on the expansion, not a sum rule for absorption intensity, and spectra must not be rescaled by it.

## Limitations

- The expansion is truncated at the requested order.
- Satellites can only reach the empty orbitals of the Gaussian basis; their positions inherit the FCH orbital-energy error.
- The screening thresholds follow the plane-wave implementation and have not been tuned separately for Gaussian bases. Check convergence with `tol` and the captured overlap.
- Shake-up support is experimental.

## References

1. Y. Liang et al., Phys. Rev. Lett. **118**, 096402 (2017). https://doi.org/10.1103/PhysRevLett.118.096402
2. Y. Liang, D. Prendergast, Phys. Rev. B **97**, 205127 (2018). https://doi.org/10.1103/PhysRevB.97.205127
3. Y. Liang, D. Prendergast, Phys. Rev. B **100**, 075121 (2019). https://doi.org/10.1103/PhysRevB.100.075121
