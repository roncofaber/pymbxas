---
name: run-checks
description: Use before committing, when asked whether something passes, or to test GPU behavior - the PyMBXAS pytest suite and what each test file guards.
---

# Run the checks

Report only checks you ran, with their output.

```bash
conda run -n pymbxas pytest tests/ -q
conda run -n pymbxas pytest tests/test_shakeup.py -q   # one file while working
```

The suite takes under a minute. GitHub Actions runs it on pushes to `main` and `dev` with Python 3.11.

| File | Guards |
|---|---|
| `test_h2o_kedge.py` | One full H2O oxygen K-edge (LDA/def2-SVPD): convergence, core-hole retention, alignment, origin independence, spectrum assembly. Keep it one calculation; put new algebra checks elsewhere |
| `test_shakeup.py` | Determinant expansions, checked exhaustively on small synthetic cases |
| `test_qe_order_parity.py` | Every order-resolved term against an independent literal implementation of the `mbxas-qe` formulas. Extend it when order assembly or determinant algebra changes |
| `test_h5_io.py` | HDF5 save/load fidelity |

The suite uses the CPU path. To test GPU behavior, run on a host with a CUDA device and `gpu4pyscf`; importing `gpu4pyscf` does not prove a device is available.
