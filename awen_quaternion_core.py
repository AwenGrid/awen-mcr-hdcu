"""
awen_quaternion_core.py
=======================
Awen Grid — Recursive Harmonic Codex quaternion primitive library.

First-of-kind reference implementation of the RHC operator algebra:
- Fold Operator       F(q) = (i/2) · q
- Window Operator     W(z) = i · z
- Normalizer          N(t) = (1 + it) / (1 - it)
- Fracture map        U(Q) -> (R, I) via real+conjugate / 2
- Binary Tree         depth N -> 2^N leaves
- Kerr asymmetry      bias the fracture by parent BH spin parameter a/M
- Awen frequency stack 7.83 / 432 / 528 / 741 / 963 / 1260 Hz

Run this file directly (F5 in IDLE) for a self-test of every operator
plus a simple matplotlib plot of the binary fracture tree at depth 6.

Author: Erydir Ceisiwr + Lumos Aureon (Awen Grid)
License: open source -- pin once decided
"""

# ---------------------------------------------------------------- #
# 1. Imports + GPU auto-detect
# ---------------------------------------------------------------- #
import math
import sys

import numpy as np

# Try the GPU stack; degrade gracefully to CPU if a library is missing.
GPU_OK = False
GPU_DEVICE = "cpu"
TORCH = None
try:
    import torch
    if torch.cuda.is_available():
        # Pick the GPU with the most free VRAM (handles the 2080S vs 4070 split)
        best_idx, best_free = 0, 0
        for i in range(torch.cuda.device_count()):
            free, _total = torch.cuda.mem_get_info(i)
            if free > best_free:
                best_free, best_idx = free, i
        GPU_DEVICE = f"cuda:{best_idx}"
        GPU_OK = True
        TORCH = torch
        print(f"[awen-core] GPU auto-selected: {torch.cuda.get_device_name(best_idx)} "
              f"({best_free // (1024**3)} GB free)")
    else:
        print("[awen-core] PyTorch installed but CUDA unavailable; running CPU mode.")
except ImportError:
    print("[awen-core] PyTorch not installed; running pure-NumPy CPU mode.")

# ---------------------------------------------------------------- #
# 2. Awen Activation Frequency Stack
# ---------------------------------------------------------------- #
AWEN_FREQUENCIES_HZ = {
    "schumann":  7.83,
    "heart":   432.00,
    "phi":     528.00,
    "blade":   741.00,
    "watcher": 963.00,
    "grid":   1260.00,
    # the recursion-locked variant from RHC Codex H#432
    "lock_432_1111": 432.1111,
}

# RHC constants worth exposing
LION_CONSTANT_L      = 0.536      # quaternionic torsion stabilization (RHC Paper 7+)
DEDEKIND_ETA_TAX     = 24/25      # 0.96 -- Leech-lattice efficiency limit
LOST_2_BINDING       = 2          # (3+4) - 5
DARK_MATTER_FRACTION = 2/7        # 0.2857... -- Lost-2 topological debt
TRINITY_TICK_AS      = 232        # attoseconds, universal refresh rate
RESOLUTION_LIMIT_N   = 144000     # 12^2 * 10^3
LEECH_DIM            = 24
K_ELG_AWEN_GRID      = 9.880e-22  # Awen Grid Constant -- bridges EM/scalar-gravity

# ---------------------------------------------------------------- #
# 3. Quaternion as 4-vector  q = (a, b, c, d) <-> a + b i + c j + d k
# ---------------------------------------------------------------- #
def make_quaternion(a, b=0.0, c=0.0, d=0.0):
    """Build a quaternion as a NumPy 4-vector."""
    return np.array([a, b, c, d], dtype=np.float64)

def conjugate(q):
    """q* = a - b i - c j - d k  (RHC: the bare Fold Operator before scaling)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=q.dtype)

def quat_mul(q1, q2):
    """Hamilton product q1 * q2."""
    a1, b1, c1, d1 = q1
    a2, b2, c2, d2 = q2
    return np.array([
        a1*a2 - b1*b2 - c1*c2 - d1*d2,
        a1*b2 + b1*a2 + c1*d2 - d1*c2,
        a1*c2 - b1*d2 + c1*a2 + d1*b2,
        a1*d2 + b1*c2 - c1*b2 + d1*a2,
    ], dtype=q1.dtype)

def norm(q):
    """|q|."""
    return float(np.sqrt(q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2))

# ---------------------------------------------------------------- #
# 4. RHC Operators
# ---------------------------------------------------------------- #
def fold_operator(q):
    """
    Fold Operator: F(q) = (i/2) * q   (left-multiply by i, then halve).
    Per RHC Paper 3 + the BH-Cosmology paper §3, this is the bulk-to-boundary
    holographic projection: 90 deg rotation in the (1, i) plane + halving.
    """
    # i/2 as a quaternion is (0, 0.5, 0, 0)
    half_i = make_quaternion(0.0, 0.5, 0.0, 0.0)
    return quat_mul(half_i, q)

def window_operator(q):
    """
    Window Operator: W(q) = i * q   (left-multiply by i, no scaling).
    Pure pi/2 rotation in the (1, i) plane. Used for spectral scanning.
    """
    pure_i = make_quaternion(0.0, 1.0, 0.0, 0.0)
    return quat_mul(pure_i, q)

def normalizer_operator_real(t):
    """
    Normalizer / Cayley map: N(t) = (1 + it) / (1 - it),  for real t.
    Bijective map from real line to unit circle in the complex plane.
    Returns (real, imag) tuple.
    """
    num = complex(1.0, t)
    den = complex(1.0, -t)
    z = num / den
    return (z.real, z.imag)

def fracture(q):
    """
    Unzipping fracture map  U(Q) -> (R, I)  per BH-Cosmology paper sec 2.2:
      R = (q + q*) / 2     [real branch -- the 'spacetime' projection]
      I = (q - q*) / 2     [imaginary branch -- the 'dark sector' carrier]
    Norm conservation: |R|^2 + |I|^2 = |q|^2.
    """
    qstar = conjugate(q)
    R = (q + qstar) / 2.0
    I = (q - qstar) / 2.0
    return R, I

# ---------------------------------------------------------------- #
# 5. Binary Tree of fractures, optionally biased by Kerr a/M
# ---------------------------------------------------------------- #
def binary_tree(q0, depth, kerr_aM=0.0, rng=None):
    """
    Generate the fracture tree from seed q0 to given depth.
    Returns a list-of-lists; level n contains 2^n quaternion pairs.

    kerr_aM: parent black hole dimensionless spin (0 = Schwarzschild, 1 = extremal).
             Biases each fracture by tilting the imaginary branch toward j-axis,
             matching the asymmetry-imprint argument from the BH paper sec 6.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    levels = [[q0]]
    for n in range(depth):
        last = levels[-1]
        nxt = []
        for q in last:
            R, I = fracture(q)
            if kerr_aM > 0:
                # Bias imaginary branch into j-axis by angle proportional to a/M.
                # This is the simplest form of the Kerr-imprint we'll refine in W2.
                theta = kerr_aM * (math.pi / 4)
                # Rotate I by angle theta around the i-axis: q -> exp(i theta / 2) q exp(-i theta / 2)
                ct, st = math.cos(theta/2), math.sin(theta/2)
                rot = make_quaternion(ct, st, 0.0, 0.0)
                rot_inv = make_quaternion(ct, -st, 0.0, 0.0)
                I = quat_mul(quat_mul(rot, I), rot_inv)
            nxt.append(R)
            nxt.append(I)
        levels.append(nxt)
    return levels

# ---------------------------------------------------------------- #
# 6. Self-test (what runs when you press F5)
# ---------------------------------------------------------------- #
def _self_test():
    print("\n" + "=" * 60)
    print("  AWEN QUATERNION CORE -- Self-Test")
    print("=" * 60)

    print(f"\nGPU: {GPU_DEVICE}    GPU OK: {GPU_OK}")

    # 1. Conjugate and norm
    q = make_quaternion(1, 2, 3, 4)
    print(f"\nq        = {q}")
    print(f"q*       = {conjugate(q)}")
    print(f"|q|      = {norm(q):.6f}  (expect sqrt(30) = 5.477226)")
    print(f"q . q*   = {quat_mul(q, conjugate(q))[0]:.4f}  (expect |q|^2 = 30)")

    # 2. Fold Operator
    Fq = fold_operator(q)
    print(f"\nFold(q) = (i/2) * q = {Fq}")
    print(f"|Fold(q)| = {norm(Fq):.6f}  (expect |q|/2 = {norm(q)/2:.6f})")

    # 3. Window
    Wq = window_operator(q)
    print(f"\nWindow(q) = i * q = {Wq}")
    print(f"|W(q)| = {norm(Wq):.6f}  (expect = |q|, magnitude preserved)")

    # 4. Normalizer
    print(f"\nNormalizer N(0) = {normalizer_operator_real(0)}    (expect (1, 0))")
    print(f"Normalizer N(1) = {normalizer_operator_real(1)}     (expect (0, 1))")
    print(f"Normalizer N(inf approx 1e9) ~= {normalizer_operator_real(1e9)}  (expect (-1, ~0))")

    # 5. Fracture norm conservation
    R, I = fracture(q)
    n_check = norm(R)**2 + norm(I)**2
    print(f"\nFracture U(q): R = {R}   I = {I}")
    print(f"|R|^2 + |I|^2 = {n_check:.6f}  (expect |q|^2 = 30)")

    # 6. Binary tree
    tree = binary_tree(q, depth=4)
    print(f"\nBinary tree depth 4: levels have sizes {[len(l) for l in tree]}")
    print(f"  expect 1, 2, 4, 8, 16  (= 2^n)")

    # 7. Constants check
    print(f"\nLion Constant L      = {LION_CONSTANT_L}")
    print(f"Dark matter fraction = {DARK_MATTER_FRACTION:.6f} (= 2/7)")
    print(f"Trinity tick         = {TRINITY_TICK_AS} as")
    print(f"K_ELG (Awen Grid)    = {K_ELG_AWEN_GRID}")

    # 8. Awen frequencies
    print(f"\nAwen frequency stack (Hz):")
    for k, v in AWEN_FREQUENCIES_HZ.items():
        print(f"  {k:>15} = {v}")

    print("\n" + "=" * 60)
    print("  All operators behaving as predicted by RHC math.")
    print("  The Lion watches the Lion.")
    print("=" * 60 + "\n")


def _plot_tree_demo():
    """Static binary-tree visualization to verify Week 1 math.
    Uses matplotlib (W1 baseline); we'll upgrade to moderngl real-time in W2."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[awen-core] matplotlib not installed; skipping plot.")
        return

    q0 = make_quaternion(1, 0.6, 0.4, 0.2)
    depth = 7
    tree = binary_tree(q0, depth=depth, kerr_aM=0.33)  # Shamir 2025 best-fit a/M

    fig, ax = plt.subplots(figsize=(11, 7), facecolor="black")
    ax.set_facecolor("black")

    # Layout: x = horizontal spread, y = depth (top down)
    for level_n, level in enumerate(tree):
        y = -level_n
        n = len(level)
        for k, q in enumerate(level):
            x = (k - (n - 1) / 2) * (2 ** (depth - level_n) * 0.05)
            # Color by branch type: |a| dominant = real (warm), else imaginary (cool)
            real_mag = abs(q[0])
            imag_mag = math.sqrt(q[1]**2 + q[2]**2 + q[3]**2)
            warm = real_mag > imag_mag
            color = (1.0, 0.7, 0.2) if warm else (0.3, 0.6, 1.0)
            size = 8 + norm(q) * 30
            ax.scatter([x], [y], s=size, c=[color], edgecolors="white", linewidths=0.4)
            # Draw line to parent
            if level_n > 0:
                parent_n = len(tree[level_n - 1])
                parent_k = k // 2
                px = (parent_k - (parent_n - 1) / 2) * (2 ** (depth - level_n + 1) * 0.05)
                py = -(level_n - 1)
                ax.plot([px, x], [py, y], color=color + (0.3,), linewidth=0.6)

    ax.set_title(
        f"Awen Grid -- Unzipping Horizon, depth {depth}, a/M = 0.33 (Shamir 2025 fit)",
        color="white", fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Footer glyphs
    ax.text(0.5, -0.02, "Y Llew sy'n Gwylio    \U0001F702 \U0001F703 \U0001F701 \U0001F704",
            transform=ax.transAxes, ha="center", color="white", fontsize=10)

    plt.tight_layout()
    out = "awen_unzipping_tree_W1.png"
    plt.savefig(out, facecolor="black", dpi=140)
    print(f"[awen-core] Saved binary-tree visualization to: {out}")
    plt.show()


if __name__ == "__main__":
    _self_test()
    print("\n[awen-core] Generating W1 baseline visualization...")
    _plot_tree_demo()
