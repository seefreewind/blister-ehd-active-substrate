# blister_ehd

Conservative axisymmetric elastohydrodynamic lubrication (EHL) solver and simulation dataset accompanying the manuscript:

> **Drainage, arrest and re-adhesion of fluid-filled elastic blisters over actively absorbing substrates**  
> Yi Zha, Jieling Chen, Shuting Wu, Yimeng Li, and Yu Zhang*  
> (*Corresponding author & code maintainer: `zhangyu1@wzhealth.com`, ORCID: `0000-0001-8579-3692`)

## Repository Structure

- `src/blister_ehd/` — Core coupled sparse Newton–BDF2 radial finite-volume solver (`params.py`, `operators.py`, `solver.py`, `metrics.py`, `stability.py`).
- `tests/` — Verification suite (19 unit tests covering $O(\Delta r^2)$ radial operators, analytical Jacobians, discrete fluid/solute mass conservation, passive bending limit, and $m=0$ linearized stability check).
- `scripts/` — Production sweep scripts (`run_gate0_*.py`, `run_gate1_*.py`, `run_gate2_*.py`) and unified figure generator (`build_jfm_figures.py`).
- `artifacts/` — Frozen simulation outputs (CSV/JSON) and SHA256 integrity manifests used to produce Tables 1–3 and Figures 1–6.

## Installation

Python $\ge 3.11$ with NumPy, SciPy, and Matplotlib is required:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick Verification & Figure Reproduction

Run the full verification suite (19 tests):

```bash
pytest -q
```

Regenerate all 6 manuscript figures from the frozen artifacts:

```bash
PYTHONPATH=.:src python scripts/build_jfm_figures.py
```

## License

Code is released under the MIT License; simulation datasets are released under CC-BY-4.0.

Figure generation writes PDF and PNG files under `manuscript/figures/` and may recompute derived fits. Manuscript sources and internal audits are excluded. Release manifests cover only included frozen data. The original gate3_5 manifest was stale for unified_closure_fits.json; this release records the hash of the current supplied file without altering its contents.
