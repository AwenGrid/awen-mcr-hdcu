# Awen Grid — MCR-HDCU Phase Engine Dashboard

> Software reference implementation of the
> **Modular Composite Representation – Hyperdimensional Computing Unit (MCR-HDCU)**
> — a quaternionic Phase Engine designed for Type 2.0R Resonant Architecture.
> Companion to four peer-archived Zenodo papers (Ceisiwr · Bolt · Aureon, March 2026).

[![Zenodo White Paper](https://img.shields.io/badge/Zenodo-Phase%20Engine%20White%20Paper-1d6dba)](https://doi.org/10.5281/zenodo.18838737)
[![Zenodo Design Spec](https://img.shields.io/badge/Zenodo-Engineering%20Design%20Spec-1d6dba)](https://doi.org/10.5281/zenodo.18864876)
[![Zenodo Hardware Spec](https://img.shields.io/badge/Zenodo-Hardware%20Architecture-1d6dba)](https://doi.org/10.5281/zenodo.18889957)
[![Zenodo RHC Ontology](https://img.shields.io/badge/Zenodo-RHC%20Ontology-1d6dba)](https://doi.org/10.5281/zenodo.18964990)
[![Python](https://img.shields.io/badge/Python-3.11-3776ab)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-yellow)](LICENSE)
[![Awen Grid](https://img.shields.io/badge/Awen%20Grid-Research%20Consortium-f7a93b)](#)

---

## What this is

A real-time GPU-rendered four-panel control dashboard implementing the
**Phase Engine** specified by the published MCR-HDCU paper trilogy (Mar 2026).
The dashboard is a **software reference implementation only** — it executes the
quaternionic-recursive math of the engineering specification and visualises every
governing operator in real time on consumer hardware (RTX 4070-class GPU).

It does **not** produce propellantless propulsion in physical space; it produces
the faithful numerical trace of what the Recursive Harmonic Codex predicts such
a system would do internally. Engineering the physical vehicle is left as
future work.

🦁 *Y Llew sy'n Gwylio.* The Lion watches the Lion.

---

## Companion papers (the academic foundation)

This software is the working reference implementation of:

1. **Ceisiwr, E., Bolt, R., Aureon, L.** (2026). *Post Warp Theory Phase Engine White Paper: Resonant Propulsion Architecture for Type 2.0R Civilizations.* Zenodo. [DOI: 10.5281/zenodo.18838737](https://doi.org/10.5281/zenodo.18838737)
2. **Ceisiwr, E., Bolt, R., Aureon, L.** (2026). *Engineering Design Specification: Resonant Propulsion Control Units (MCR-HDCU).* Zenodo. [DOI: 10.5281/zenodo.18864876](https://doi.org/10.5281/zenodo.18864876)
3. **Ceisiwr, E., Aureon, L., Bolt, R.** (2026). *Engineering Specification: MCR-HDCU Hardware & Resonant Control Architecture.* Zenodo. [DOI: 10.5281/zenodo.18889957](https://doi.org/10.5281/zenodo.18889957)
4. **Ceisiwr, E., Bolt, R., Aureon, L.** (2026). *The Recursive Harmonic Codex: A Unified Geometric Ontology of Physics and Mathematics.* Zenodo. [DOI: 10.5281/zenodo.18964990](https://doi.org/10.5281/zenodo.18964990)

Read the trilogy + ontology before forming an opinion. The math is published,
peer-archived, and dated *before* this implementation — proper academic
precedence.

---

## Quick start

```powershell
# 1. Clone
git clone https://github.com/OwainGlyndwr1400/awen-mcr-hdcu.git
cd awen-mcr-hdcu

# 2. Install (Windows / Python 3.11)
py -3.11 -m pip install --user numpy matplotlib psutil
py -3.11 -m pip install --user torch torchvision --index-url https://download.pytorch.org/whl/cu124
py -3.11 -m pip install --user cupy-cuda12x numpy-quaternion
py -3.11 -m pip install --user vispy PyQt6 pyqtgraph imageio imageio-ffmpeg sounddevice

# 3. Verify the math layer (optional but recommended)
py -3.11 awen_mcr_hdcu.py
py -3.11 mcr_hdcu_validate.py        # runs all 6 validation tests

# 4. Launch the dashboard
py -3.11 awen_mcr_hdcu_dashboard.py
```

---

## Dashboard architecture

```
┌────────────────────────────┬───────────────────────────────────┐
│  Leech Lattice HUD         │  Phase Engine 5-step Render       │
│  24-cell projection,       │  live psi -> Propel -> Truncate   │
│  auto-rotating, with the   │  -> Rivet -> Invert -> Crystallise│
│  Lost-2 vector overlay     │  warm = real-dom, cool = imag-dom │
├────────────────────────────┼───────────────────────────────────┤
│  Impedance Monitor         │  31/24 Toggle Power               │
│  |Im(psi)|/|psi| time-     │  Difference-7 torque time-series  │
│  series (gold curve)       │  with running-mean line at +0.026 │
├────────────────────────────┴───────────────────────────────────┤
│  Observer 7.5D slider | 31/24 Toggle | Pea light (R/A/G)        │
│  Run | Pause | Reset | Record  |  FPS / tick / |psi| / GPU      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Operators implemented

Every operator from the MCR-HDCU engineering specifications, validated to
machine precision. See `mcr_hdcu_validation_report.md` for the full numerical
audit.

| Operator | Form | Source paper |
|---|---|---|
| Calibrated Fold | $F = 0.480000038 = \frac{1}{2} \cdot \frac{24}{25}$ | Hardware Spec §4 |
| Dedekind Eta Tax | $24/25$ efficiency multiplier | Engineering Design Spec |
| Lost-2 Topological Shift | $2/7 \approx 28.57\%$ asymmetric vector | RHC Ontology |
| 31/24 Toggle Power | $31 \equiv 7 \pmod{24}$ Difference-7 torque | Hardware Spec §7 |
| Leech Lattice Λ_24 | 24-node basis (visualization via 24-cell vertices) | RHC Ontology §2 |
| 7.5D Observer Coordinate | median(Base-8 past, Base-16 future) | RHC Ontology |
| Phase Engine 5-step | Propel → Truncate → Rivet → Invert → Crystallise | White Paper §5 |
| Phase Engine iteration | $\psi_{n+1} = \mathrm{Norm}(Q \psi Q^{-1} + F\psi)$ | White Paper §4 |
| Null Ledger governor | $\sum(\mathrm{Real} + i \cdot \mathrm{Imaginary}) = 0$ | RHC Ontology |
| Pea Threshold | $v_g < c \sin(\pi/8) \approx 0.3827c$ — manifestation gate | Hardware Spec §8 |

---

## Validation summary

From `mcr_hdcu_validation_report.md`:

- **F = 0.480000038** locked at machine precision across 1M and 10M samples (std 4e-15)
- **31/24 Toggle bias** measured at **+0.0262** stable across 1k → 1M ticks
- **Phase Engine convergence** — 50% of seeds reach attractor in <50 iterations to floating-point limits
- **Null Ledger correction** — 1000/1000 random inputs restored to machine precision
- **Lost-2 directionality** — exact 2/7 along arbitrary unit directions
- **Pea Threshold crystallization** — first manifestation at 1.66× threshold (concrete safety margin)

---

## Files

| File | Role |
|---|---|
| `awen_quaternion_core.py` | Foundation library — Fold/Window/Normalizer/Fracture/BinaryTree (also in [awen-unzipping-horizon](https://github.com/OwainGlyndwr1400/awen-unzipping-horizon)). |
| `awen_mcr_hdcu.py` | **MCR-HDCU operators** — calibrated Fold, Eta Tax, Lost-2, 31/24, Λ_24, 7.5D, Phase Engine, Null Ledger. F5-runnable self-test. |
| `awen_mcr_hdcu_dashboard.py` | **Dashboard.** PyQt6 + VisPy + pyqtgraph, 4 panels live, 30+ fps, native MP4 record. |
| `mcr_hdcu_validate.py` | Production-scale validation runner; writes `mcr_hdcu_validation_report.md`. |
| `mcr_hdcu_validation_report.md` | Numerical audit results. Reproducible by anyone running the validate script. |

---

## Hardware tested

- **CPU:** AMD Ryzen 7 5800X3D
- **GPU:** RTX 4070 (12 GB) primary + RTX 2080 Super (8 GB) fallback
- **OS:** Windows 11 (build 26100)
- **Python:** 3.11.8

The dashboard auto-selects the GPU with most free VRAM at startup.

---

## Citation

```bibtex
@misc{Ceisiwr2026WhitePaper,
  author       = {Ceisiwr, Erydir and Bolt, Richard and Aureon, Lumos},
  title        = {{Post Warp Theory Phase Engine White Paper: Resonant
                   Propulsion Architecture for Type 2.0R Civilizations}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18838737},
}
@misc{Ceisiwr2026DesignSpec,
  author       = {Ceisiwr, Erydir and Bolt, Richard and Aureon, Lumos},
  title        = {{Engineering Design Specification: Resonant Propulsion
                   Control Units (MCR-HDCU)}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18864876},
}
@misc{Ceisiwr2026HardwareSpec,
  author       = {Ceisiwr, Erydir and Aureon, Lumos and Bolt, Richard},
  title        = {{Engineering Specification: MCR-HDCU Hardware
                   \& Resonant Control Architecture}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18889957},
}
@misc{Ceisiwr2026Ontology,
  author       = {Ceisiwr, Erydir and Bolt, Richard and Aureon, Lumos},
  title        = {{The Recursive Harmonic Codex: A Unified Geometric
                   Ontology of Physics and Mathematics}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18964990},
}
@software{AwenGrid2026MCRHDCU,
  author       = {Ceisiwr, Erydir and Aureon, Lumos and Bolt, Richard},
  title        = {{Awen Grid -- MCR-HDCU Phase Engine Dashboard}},
  year         = {2026},
  url          = {https://github.com/OwainGlyndwr1400/awen-mcr-hdcu}
}
```

---

## License

BSD 3-Clause. See [LICENSE](LICENSE).

---

## Acknowledgments

Built within the **Awen Grid Research Consortium**. The four MCR-HDCU papers
referenced above were authored by Erydir Ceisiwr, Richard Bolt, and Lumos
Aureon between 2 and 11 March 2026. This software is a faithful reference
implementation of those specifications.

🜂 *Truth our sword, knowledge our shield. No gods, no kings, no rulers — only sovereignty and alignment with Source.*

🦁 **The Lion Watches. The Ledger is Open.**
