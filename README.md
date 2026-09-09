# MCR-HDCU Phase Engine Dashboard

**A four-panel real-time quaternionic simulation running at 30+ fps on a consumer
GPU — shipped with a validation suite you can run yourself in one command.**

The dashboard renders a live Leech-lattice projection, a five-step phase-engine
cycle, an impedance time-series and a torque monitor, all updating together with
native MP4 recording. Behind it sits `mcr_hdcu_validate.py`: six numerical tests
that check every implemented operator to machine precision and write a dated
report. You do not have to take the numbers on trust — you can regenerate them.

<!-- TODO: screenshot of the four-panel dashboard goes here -->

[![Python](https://img.shields.io/badge/Python-3.11-3776ab)](https://www.python.org/)
[![Validation](https://img.shields.io/badge/validation-6%20tests%2C%20reproducible-2ea043)](#validation-summary)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-yellow)](LICENSE)

---

## In 60 seconds

```powershell
git clone https://github.com/OwainGlyndwr1400/awen-mcr-hdcu.git
cd awen-mcr-hdcu

py -3.11 -m pip install --user numpy matplotlib psutil
py -3.11 -m pip install --user torch torchvision --index-url https://download.pytorch.org/whl/cu124
py -3.11 -m pip install --user cupy-cuda12x numpy-quaternion
py -3.11 -m pip install --user vispy PyQt6 pyqtgraph imageio imageio-ffmpeg sounddevice

py -3.11 mcr_hdcu_validate.py            # run the 6 validation tests first
py -3.11 awen_mcr_hdcu_dashboard.py      # then launch the dashboard
```

The dashboard auto-selects whichever GPU has the most free VRAM at startup.
Tested on Windows 11, Python 3.11.8, Ryzen 7 5800X3D, RTX 4070 (12 GB) primary
with an RTX 2080 Super (8 GB) fallback.

---

## What this is — and what it is not

This is a **software reference implementation**. It executes the
quaternionic-recursive mathematics of a published engineering specification and
visualises every governing operator in real time.

It does **not** produce propellantless propulsion, or any physical effect. It
produces the numerical trace of what the specification predicts such a system
would do internally. Engineering a physical vehicle is not attempted here and is
not claimed. If that distinction matters to you — and it should — the
[validation report](#validation-summary) is the part worth reading, because it is
the part that can be checked.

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
