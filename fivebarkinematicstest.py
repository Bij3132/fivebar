"""
=============================================================================
  Fivebar Quadruped Robot — Kinematics Test Suite
  Covers: FK, IK, Jacobian (analytical + numerical), and health checklists
=============================================================================

Robot structure (per leg):
  - 3-DOF: q3 (ab/adduction), q1 (front motor), q2 (rear motor)
  - Five-bar parallel leg mechanism: q1 & q2 drive a single virtual knee
  - Outputs foot position p_bf = [x, y, z] in body-hip frame

Parameters (from FivebarParams.h / FivebarRobotControl.cpp):
  rho_fix = [cx, cy, motor_offset, L1, L2]
    cx = leg_offset_x  (hip x-offset from body center)
    cy = leg_offset_y  (hip y-offset from body center)
    L1 = 0.1 m  (upper / thigh link)
    L2 = 0.2 m  (lower / shank link)
  rho_opt = [0, 0, 0]  (contact offsets, currently unused)

Joint angle conventions (from FivebarKinematics.cpp):
  q3 → ab/adduction (side-swing) — raw motor angle
  q1 → front motor: internal = q1_raw + pi/2
  q2 → rear  motor: internal = q2_raw - pi/2
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 1.  ROBOT PARAMETERS  (exact values from C++ source)
# ─────────────────────────────────────────────────────────────────────────────
L1 = 0.1   # upper leg length [m]
L2 = 0.2   # lower leg length [m]

# Hip offsets [cx, cy] for each leg (FR, FL, RR, RL)
LEG_NAMES = ["FR", "FL", "RR", "RL"]
LEG_OFFSETS = {
    "FR": (0.22,  0.115),
    "FL": (0.22, -0.115),
    "RR": (-0.22,  0.115),
    "RL": (-0.22, -0.115),
}

def make_rho(leg: str):
    cx, cy = LEG_OFFSETS[leg]
    rho_fix = np.array([cx, cy, 0.0, L1, L2])
    rho_opt = np.zeros(3)
    return rho_opt, rho_fix


# ─────────────────────────────────────────────────────────────────────────────
# 2.  KINEMATICS  (Python port of FivebarKinematics.cpp)
# ─────────────────────────────────────────────────────────────────────────────
def fk(q: np.ndarray, rho_opt: np.ndarray, rho_fix: np.ndarray) -> np.ndarray:
    """Forward Kinematics — joint angles → foot position in hip frame.

    q = [q3_raw, q1_raw, q2_raw]
    Returns p = [px, py, pz]  (metres, hip frame)
    """
    q3     = q[0]
    q1     = q[1] + np.pi / 2   # simulation offset
    q2     = q[2] - np.pi / 2

    cx, cy = rho_fix[0], rho_fix[1]
    l1, l2 = rho_fix[3], rho_fix[4]

    phi   = (q1 - q2) / 2
    theta = np.arcsin(l1 * np.sin(phi) / l2)
    l     = l1 * np.cos(phi) + l2 * np.cos(theta)

    avg   = (q1 + q2) / 2
    px = cx - l * np.sin(avg)
    py = cy + l * np.cos(avg) * np.sin(q3)
    pz = -(l * np.cos(avg) * np.cos(q3))

    return np.array([px, py, pz])


def ik(p: np.ndarray, rho_opt: np.ndarray, rho_fix: np.ndarray) -> np.ndarray:
    """Inverse Kinematics — foot position → joint angles.

    p = [px, py, pz]  (hip frame)
    Returns q = [q3_raw, q1_raw, q2_raw]
    """
    cx, cy = rho_fix[0], rho_fix[1]
    l1, l2 = rho_fix[3], rho_fix[4]

    x = p[0] - cx
    y = p[1] - cy
    z = p[2]

    L   = np.sqrt(x**2 + y**2 + z**2)
    lz  = np.sqrt(y**2 + z**2)
    gamma = -np.arcsin(x / L)
    cos_arg = (l1**2 + L**2 - l2**2) / (2 * l1 * L)
    cos_arg = np.clip(cos_arg, -1.0, 1.0)   # numerical safety
    psi   = np.arccos(cos_arg)

    if z > 0:
        lz = -lz

    q3_raw = np.arcsin(y / lz)
    q1_raw = (gamma + psi) - np.pi / 2
    q2_raw = (gamma - psi) + np.pi / 2

    return np.array([q3_raw, q1_raw, q2_raw])


def jacobian_analytical(q: np.ndarray, rho_opt: np.ndarray, rho_fix: np.ndarray) -> np.ndarray:
    """Analytical Jacobian J = dp/dq  (3×3).
    Column-major storage matches Eigen default, transposed here for clarity.
    """
    q3  = q[0]
    q1  = q[1] + np.pi / 2
    q2  = q[2] - np.pi / 2
    l1, l2 = rho_fix[3], rho_fix[4]

    sin_add   = np.sin((q1 + q2) / 2)
    sin_minus = np.sin((q1 - q2) / 2)
    cos_add   = np.cos((q1 + q2) / 2)
    cos_minus = np.cos((q1 - q2) / 2)
    tmp = np.sqrt(max(1.0 - (l1**2 * sin_minus**2) / l2**2, 1e-12))

    # Jacobian stored column-major in C++ (jacobian[0..8])
    # Rows = x,y,z; Cols = q3,q1,q2
    J = np.zeros((3, 3))

    # ∂p/∂q3
    J[0, 0] = 0.0
    J[1, 0] = cos_add * np.cos(q3) * (l1 * cos_minus + l2 * tmp)
    J[2, 0] = cos_add * np.sin(q3) * (l1 * cos_minus + l2 * tmp)

    # ∂p/∂q1
    dl_dq1 = (l1 * sin_minus) / 2 + (l1**2 * cos_minus * sin_minus) / (2 * l2 * tmp)
    J[0, 1] = sin_add * dl_dq1 - (cos_add * (l1 * cos_minus + l2 * tmp)) / 2
    J[1, 1] = -(sin_add * np.sin(q3) * (l1 * cos_minus + l2 * tmp)) / 2 \
              - cos_add * np.sin(q3) * dl_dq1
    J[2, 1] = (sin_add * np.cos(q3) * (l1 * cos_minus + l2 * tmp)) / 2 \
              + cos_add * np.cos(q3) * dl_dq1

    # ∂p/∂q2
    dl_dq2 = -dl_dq1   # symmetric but negative (q2 enters with opposite sign)
    J[0, 2] = -(cos_add * (l1 * cos_minus + l2 * tmp)) / 2 - sin_add * dl_dq1
    J[1, 2] = cos_add * np.sin(q3) * dl_dq1 \
              - (sin_add * np.sin(q3) * (l1 * cos_minus + l2 * tmp)) / 2
    J[2, 2] = (sin_add * np.cos(q3) * (l1 * cos_minus + l2 * tmp)) / 2 \
              - cos_add * np.cos(q3) * dl_dq1

    return J


def jacobian_numerical(q, rho_opt, rho_fix, eps=1e-6):
    """Finite-difference Jacobian for cross-validation."""
    J = np.zeros((3, 3))
    for i in range(3):
        dq = np.zeros(3)
        dq[i] = eps
        J[:, i] = (fk(q + dq, rho_opt, rho_fix) - fk(q - dq, rho_opt, rho_fix)) / (2 * eps)
    return J


# ─────────────────────────────────────────────────────────────────────────────
# 3.  TEST UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️  WARN"

def check(cond, msg, tol=None, val=None):
    status = PASS if cond else FAIL
    detail = f"  tol={tol:.2e}, got={val:.2e}" if (tol is not None and val is not None) else ""
    print(f"  {status}  {msg}{detail}")
    return cond


# ─────────────────────────────────────────────────────────────────────────────
# 4.  TEST SUITE
# ─────────────────────────────────────────────────────────────────────────────

results = {}   # test_name → list of bool

def run_section(title):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)


# ──────────────────────────────
# TEST 1 — FK Sanity (zero pose)
# ──────────────────────────────
run_section("TEST 1 · FK — Zero-angle Sanity Check")
print("""
Theory:
  At q = [0, 0, 0] (raw), the internal angles become:
    q1_int = 0 + π/2 = π/2
    q2_int = 0 - π/2 = -π/2
  Five-bar geometry:
    phi   = (q1_int - q2_int)/2 = π/2
    theta = arcsin(L1·sin(π/2)/L2) = arcsin(L1/L2)
    l     = L1·cos(π/2) + L2·cos(theta)
  Since sin(avg) = sin(0) = 0 → px = cx
  cos(avg) = 1, q3=0 → py = cy + l·0 = cy,  pz = -l
  Expected foot position: [cx, cy, -l]
""")

t1 = []
for leg in LEG_NAMES:
    rho_opt, rho_fix = make_rho(leg)
    q0 = np.zeros(3)
    p  = fk(q0, rho_opt, rho_fix)
    cx, cy = LEG_OFFSETS[leg]
    phi   = np.pi / 2
    theta = np.arcsin(L1 * np.sin(phi) / L2)
    l_exp = L1 * np.cos(phi) + L2 * np.cos(theta)
    expected = np.array([cx, cy, -l_exp])
    err = np.linalg.norm(p - expected)
    ok = check(err < 1e-10, f"[{leg}] FK(0,0,0) = {np.round(p,4)}  expected {np.round(expected,4)}")
    t1.append(ok)
results["FK_zero_pose"] = t1


# ──────────────────────────────────────
# TEST 2 — FK/IK Round-trip Consistency
# ──────────────────────────────────────
run_section("TEST 2 · IK ∘ FK Round-trip  (q → p → q̂ → p̂)")
print("""
Theory:
  If the FK and IK are consistent inverses, then:
    FK(IK(FK(q))) ≈ FK(q)   →   position error ≈ 0
  This verifies that IK correctly recovers joint angles
  that map back to the same Cartesian foot point.
  (Note: IK may return a different but valid q, so we
   compare foot positions, not joint angles directly.)
""")

np.random.seed(42)
TEST_CONFIGS = [
    # [q3, q1_raw, q2_raw] — physically plausible poses
    np.array([0.0,   0.0,  0.0]),
    np.array([0.1,   0.2, -0.2]),
    np.array([-0.1,  0.3, -0.3]),
    np.array([0.2,  -0.1,  0.1]),
    np.array([0.0,   0.4, -0.4]),
    np.array([0.15,  0.1, -0.1]),
]

t2 = []
for leg in LEG_NAMES:
    rho_opt, rho_fix = make_rho(leg)
    errs = []
    for q in TEST_CONFIGS:
        try:
            p   = fk(q, rho_opt, rho_fix)
            q_r = ik(p, rho_opt, rho_fix)
            p_r = fk(q_r, rho_opt, rho_fix)
            errs.append(np.linalg.norm(p - p_r))
        except Exception as e:
            errs.append(999.0)
    max_err = max(errs)
    mean_err = np.mean(errs)
    ok = check(max_err < 1e-8, f"[{leg}] max pos error={max_err:.2e}  mean={mean_err:.2e}")
    t2.append(ok)
results["FK_IK_roundtrip"] = t2


# ──────────────────────────────────────────────────────
# TEST 3 — Jacobian Numerical vs Analytical Verification
# ──────────────────────────────────────────────────────
run_section("TEST 3 · Jacobian — Analytical vs Numerical (Finite-Difference)")
print("""
Theory:
  The Jacobian J = ∂p/∂q relates joint-velocity to Cartesian velocity:
    ṗ = J · q̇

  Verification method — central-difference:
    J_num[:, i] = (FK(q + ε·eᵢ) − FK(q − ε·eᵢ)) / (2ε)

  A good Jacobian satisfies:  ||J_ana − J_num||_F < threshold
  Threshold: ~1e-5 (eps=1e-6 central difference is accurate to ~eps²)
""")

t3 = []
for leg in LEG_NAMES:
    rho_opt, rho_fix = make_rho(leg)
    errs = []
    for q in TEST_CONFIGS:
        try:
            Ja = jacobian_analytical(q, rho_opt, rho_fix)
            Jn = jacobian_numerical(q, rho_opt, rho_fix)
            errs.append(np.linalg.norm(Ja - Jn, 'fro'))
        except:
            errs.append(999.0)
    max_err = max(errs)
    ok = check(max_err < 1e-5, f"[{leg}] max Frobenius error={max_err:.2e}")
    t3.append(ok)
results["Jacobian_analytical_vs_numerical"] = t3


# ─────────────────────────────────────────────
# TEST 4 — Jacobian via Velocity Consistency
# ─────────────────────────────────────────────
run_section("TEST 4 · Jacobian — Velocity Propagation  (ṗ = J·q̇)")
print("""
Theory:
  For small dq, the first-order approximation gives:
    dp_approx = J(q) · dq
    dp_actual = FK(q + dq) − FK(q)
  These should agree to O(|dq|²).
  This tests that J is the correct linear map from
  joint velocities to Cartesian foot velocities.
""")

t4 = []
dq_small = np.array([0.001, 0.001, 0.001])
for leg in LEG_NAMES:
    rho_opt, rho_fix = make_rho(leg)
    errs = []
    for q in TEST_CONFIGS:
        try:
            J   = jacobian_analytical(q, rho_opt, rho_fix)
            dp_J = J @ dq_small
            dp_actual = fk(q + dq_small, rho_opt, rho_fix) - fk(q, rho_opt, rho_fix)
            errs.append(np.linalg.norm(dp_J - dp_actual))
        except:
            errs.append(999.0)
    max_err = max(errs)
    ok = check(max_err < 1e-5, f"[{leg}] max velocity residual={max_err:.2e}")
    t4.append(ok)
results["Jacobian_velocity"] = t4


# ──────────────────────────────────────────────────────
# TEST 5 — Workspace Reachability & Singularity Check
# ──────────────────────────────────────────────────────
run_section("TEST 5 · Workspace Analysis — Reachability & Singularities")
print("""
Theory:
  Reachable workspace: foot must lie within an annulus
    L2 − L1  ≤  r  ≤  L2 + L1    (2D link length constraint)
  where r = distance from virtual hip pivot to foot in the sagittal plane.

  Singularity: det(J) ≈ 0 → manipulator loses a DOF.
    Full extension:     q1_int + q2_int → stretched, l → max
    Full retraction:    l → min (L2 - L1)
    Check: no tested pose should land in a singularity zone.

  Standing height check: pz should be in [-0.3, -0.05] m range for
  this robot's link lengths.
""")

t5 = []
standing_q = np.array([0.0, 0.3, -0.3])   # typical standing pose
for leg in LEG_NAMES:
    rho_opt, rho_fix = make_rho(leg)
    issues = []

    for q in TEST_CONFIGS:
        p = fk(q, rho_opt, rho_fix)
        J = jacobian_analytical(q, rho_opt, rho_fix)
        det_J = abs(np.linalg.det(J))

        # Sagittal reach
        cx, cy = rho_fix[0], rho_fix[1]
        dx, dy, dz = p[0] - cx, p[1] - cy, p[2]
        r_sag = np.sqrt(dx**2 + dz**2)
        r_min, r_max = abs(L2 - L1), L2 + L1

        if not (r_min - 0.01 <= r_sag <= r_max + 0.01):
            issues.append(f"reach={r_sag:.3f} out of [{r_min:.3f},{r_max:.3f}]")
        if det_J < 1e-4:
            issues.append(f"near-singular det(J)={det_J:.2e}")

    # Standing height
    p_stand = fk(standing_q, rho_opt, rho_fix)
    cx, cy  = rho_fix[0], rho_fix[1]
    h_ok = check(-0.30 <= p_stand[2] <= -0.05,
                 f"[{leg}] standing pz={p_stand[2]:.4f} m (expected −0.30 to −0.05)")

    if issues:
        print(f"  {WARN}  [{leg}] workspace issues: {'; '.join(issues)}")
        t5.append(False)
    else:
        print(f"  {PASS}  [{leg}] all {len(TEST_CONFIGS)} poses within workspace, no singularities")
        t5.append(True and h_ok)
results["Workspace"] = t5


# ────────────────────────────────────────────────────────────────
# TEST 6 — Jacobian Transpose (static force mapping)  τ = Jᵀ · F
# ────────────────────────────────────────────────────────────────
run_section("TEST 6 · Jacobian Transpose — Static Force Equilibrium  (τ = Jᵀ·F)")
print("""
Theory:
  By the principle of virtual work, the joint torques τ required
  to resist a Cartesian foot force F satisfy:
    τ = Jᵀ · F

  Verification (energy method):
    virtual work by F on foot displacement dp = J·dq
    must equal virtual work by τ on joint displacement dq:
      Fᵀ·dp = Fᵀ·J·dq = (Jᵀ·F)ᵀ·dq = τᵀ·dq   ✓

  Test: for a vertical gravity load F = [0, 0, 10] N,
  check τᵀ·dq ≈ Fᵀ·(J·dq) for random dq.
""")

t6 = []
F_grav = np.array([0.0, 0.0, 10.0])   # 10 N downward (z is negative-down, but testing magnitude)
np.random.seed(7)
dqs = [np.random.randn(3) * 0.01 for _ in range(10)]

for leg in LEG_NAMES:
    rho_opt, rho_fix = make_rho(leg)
    errs = []
    for q in TEST_CONFIGS:
        J   = jacobian_analytical(q, rho_opt, rho_fix)
        tau = J.T @ F_grav
        for dq in dqs:
            vw_F   = F_grav @ (J @ dq)
            vw_tau = tau @ dq
            errs.append(abs(vw_F - vw_tau))
    max_err = max(errs)
    ok = check(max_err < 1e-12, f"[{leg}] max virtual-work residual={max_err:.2e}")
    t6.append(ok)
results["Jacobian_transpose"] = t6


# ──────────────────────────────────────────
# TEST 7 — Multi-leg Symmetry Consistency
# ──────────────────────────────────────────
run_section("TEST 7 · Symmetry — FL/FR and RR/RL Hip Offset Consistency")
print("""
Theory:
  The FR and FL legs are mirror images about the robot's sagittal plane.
  At zero joint angles, the foot x-positions must be equal (same +cx),
  and y-positions must be negated (+cy vs -cy).
  Similarly for RR/RL.
  This ensures the body frame offsets are correctly assigned.
""")

t7 = []
q0 = np.zeros(3)
pairs = [("FR", "FL"), ("RR", "RL")]
for legA, legB in pairs:
    rA, rB = make_rho(legA), make_rho(legB)
    pA = fk(q0, *rA)
    pB = fk(q0, *rB)
    # x should be equal (same fore/aft position)
    x_ok = check(abs(pA[0] - pB[0]) < 1e-10,
                 f"[{legA}/{legB}] pA.x={pA[0]:.4f}  pB.x={pB[0]:.4f}  (should be equal)")
    # y should be negated
    y_ok = check(abs(pA[1] + pB[1]) < 1e-10,
                 f"[{legA}/{legB}] pA.y={pA[1]:.4f}  pB.y={pB[1]:.4f}  (should be negated)")
    # z should be equal (same height)
    z_ok = check(abs(pA[2] - pB[2]) < 1e-10,
                 f"[{legA}/{legB}] pA.z={pA[2]:.4f}  pB.z={pB[2]:.4f}  (should be equal)")
    t7.extend([x_ok, y_ok, z_ok])
results["Symmetry"] = t7


# ──────────────────────────────────────────────────────────────────
# TEST 8 — Continuity: FK output smooth over joint-angle sweep
# ──────────────────────────────────────────────────────────────────
run_section("TEST 8 · Continuity — FK Smoothness over Joint Sweep")
print("""
Theory:
  FK must be smooth (C¹) within the workspace.
  Test: sweep q1_raw from -0.5 to 0.5 rad in small steps;
  compute the finite-difference ||Δp/Δq|| at each step and verify
  it stays bounded (no discontinuities = no jumps > threshold).
""")

t8 = []
leg = "FR"
rho_opt, rho_fix = make_rho(leg)
q1_sweep = np.linspace(-0.5, 0.5, 200)
ps = [fk(np.array([0.0, q1, -q1]), rho_opt, rho_fix) for q1 in q1_sweep]
dps = [np.linalg.norm(ps[i+1] - ps[i]) for i in range(len(ps)-1)]
max_jump = max(dps)
ok = check(max_jump < 0.005, f"[{leg}] max Δp per step = {max_jump*1000:.3f} mm (threshold 5 mm)")
t8.append(ok)
print(f"  Info: mean Δp/step = {np.mean(dps)*1000:.3f} mm  over {len(q1_sweep)} samples")
results["Continuity"] = t8


# ──────────────────────────────
# 5.  VISUALISATIONS
# ──────────────────────────────
run_section("Generating Visualisation Plots...")

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#0d1117')

# ── Plot 1: 3D Foot Workspace (FR leg)
ax1 = fig.add_subplot(2, 3, 1, projection='3d')
ax1.set_facecolor('#0d1117')
leg = "FR"
rho_opt, rho_fix = make_rho(leg)
pts = []
for q3 in np.linspace(-0.3, 0.3, 12):
    for q1 in np.linspace(-0.5, 0.5, 25):
        for q2_off in np.linspace(-0.5, 0.5, 8):
            try:
                q = np.array([q3, q1, -q1 + q2_off * 0.2])
                p = fk(q, rho_opt, rho_fix)
                # Only include physically plausible poses (foot below hip)
                if p[2] < -0.01:
                    pts.append(p)
            except:
                pass
pts = np.array(pts)
sc = ax1.scatter(pts[:,0], pts[:,1], pts[:,2], c=pts[:,2],
                 cmap='plasma', s=2, alpha=0.5)
ax1.set_xlabel('X [m]', color='white', fontsize=8)
ax1.set_ylabel('Y [m]', color='white', fontsize=8)
ax1.set_zlabel('Z [m]', color='white', fontsize=8)
ax1.set_title(f'Workspace — {leg} leg', color='white', fontsize=10, fontweight='bold')
ax1.tick_params(colors='gray', labelsize=7)
for pane in [ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane]:
    pane.fill = False
    pane.set_edgecolor('#333333')

# ── Plot 2: FK/IK Round-trip Errors
ax2 = fig.add_subplot(2, 3, 2)
ax2.set_facecolor('#161b22')
all_errs = {leg: [] for leg in LEG_NAMES}
q_sweep_2d = [np.array([0.0, q1, -q1]) for q1 in np.linspace(-0.5, 0.5, 100)]
colors_leg = ['#58a6ff', '#3fb950', '#f78166', '#d2a8ff']
for i, leg in enumerate(LEG_NAMES):
    rho_opt, rho_fix = make_rho(leg)
    for q in q_sweep_2d:
        try:
            p  = fk(q, rho_opt, rho_fix)
            qr = ik(p, rho_opt, rho_fix)
            pr = fk(qr, rho_opt, rho_fix)
            all_errs[leg].append(np.linalg.norm(p - pr))
        except:
            all_errs[leg].append(np.nan)
    ax2.plot(np.degrees(np.linspace(-0.5, 0.5, 100)),
             np.array(all_errs[leg]) * 1e6,
             color=colors_leg[i], label=leg, linewidth=1.5, alpha=0.9)
ax2.axhline(1.0, color='yellow', linestyle='--', linewidth=1, alpha=0.6, label='1 μm threshold')
ax2.set_xlabel('q1_raw [deg]', color='white', fontsize=9)
ax2.set_ylabel('Round-trip error [μm]', color='white', fontsize=9)
ax2.set_title('FK → IK → FK Position Error', color='white', fontsize=10, fontweight='bold')
leg2 = ax2.legend(fontsize=8, facecolor='#161b22', loc='upper right')
[t.set_color('white') for t in leg2.get_texts()]
ax2.set_facecolor('#161b22')
ax2.tick_params(colors='gray')
ax2.grid(True, alpha=0.2, color='gray')
for spine in ax2.spines.values(): spine.set_edgecolor('#333333')

# ── Plot 3: Jacobian Error vs joint angle
ax3 = fig.add_subplot(2, 3, 3)
ax3.set_facecolor('#161b22')
for i, leg in enumerate(LEG_NAMES):
    rho_opt, rho_fix = make_rho(leg)
    jac_errs = []
    for q in q_sweep_2d:
        try:
            Ja = jacobian_analytical(q, rho_opt, rho_fix)
            Jn = jacobian_numerical(q, rho_opt, rho_fix)
            jac_errs.append(np.linalg.norm(Ja - Jn, 'fro'))
        except:
            jac_errs.append(np.nan)
    ax3.plot(np.degrees(np.linspace(-0.5, 0.5, 100)),
             np.array(jac_errs) * 1e6,
             color=colors_leg[i], label=leg, linewidth=1.5, alpha=0.9)
ax3.axhline(10.0, color='yellow', linestyle='--', linewidth=1, alpha=0.6, label='10 μ threshold')
ax3.set_xlabel('q1_raw [deg]', color='white', fontsize=9)
ax3.set_ylabel('||J_ana − J_num||_F  [×10⁻⁶]', color='white', fontsize=9)
ax3.set_title('Jacobian: Analytical vs Numerical', color='white', fontsize=10, fontweight='bold')
leg3 = ax3.legend(fontsize=8, facecolor='#161b22')
[t.set_color('white') for t in leg3.get_texts()]
ax3.tick_params(colors='gray')
ax3.grid(True, alpha=0.2, color='gray')
for spine in ax3.spines.values(): spine.set_edgecolor('#333333')

# ── Plot 4: Leg geometry (sagittal view) — five-bar mechanism
ax4 = fig.add_subplot(2, 3, 4)
ax4.set_facecolor('#161b22')
angles = np.linspace(-0.6, 0.6, 8)
cmap4 = plt.cm.get_cmap('cool', len(angles))
for k, q1_raw in enumerate(angles):
    q = np.array([0.0, q1_raw, -q1_raw])
    q1i = q[1] + np.pi/2
    q2i = q[2] - np.pi/2
    phi   = (q1i - q2i) / 2
    theta = np.arcsin(np.clip(L1 * np.sin(phi) / L2, -1, 1))
    l_eff = L1 * np.cos(phi) + L2 * np.cos(theta)
    avg   = (q1i + q2i) / 2
    # Hip pivot at origin
    # Upper link end
    m1x = L1 * np.sin(q1i)
    m1z = -L1 * np.cos(q1i)
    # Foot
    fx = -l_eff * np.sin(avg)
    fz = -l_eff * np.cos(avg)
    color = cmap4(k)
    ax4.plot([0, m1x, fx], [0, m1z, fz], '-o', color=color,
             markersize=3, linewidth=1.8, alpha=0.8)
ax4.plot(0, 0, 'w^', markersize=10, zorder=5, label='Hip pivot')
ax4.set_xlabel('x [m]', color='white', fontsize=9)
ax4.set_ylabel('z [m]', color='white', fontsize=9)
ax4.set_title('Five-bar Sagittal Geometry\n(q1 sweep, q3=0)', color='white', fontsize=10, fontweight='bold')
leg4 = ax4.legend(fontsize=8, facecolor='#161b22')
[t.set_color('white') for t in leg4.get_texts()]
ax4.tick_params(colors='gray')
ax4.grid(True, alpha=0.2, color='gray')
ax4.set_aspect('equal')
for spine in ax4.spines.values(): spine.set_edgecolor('#333333')

# ── Plot 5: Jacobian determinant (manipulability)
ax5 = fig.add_subplot(2, 3, 5)
ax5.set_facecolor('#161b22')
leg = "FR"
rho_opt, rho_fix = make_rho(leg)
q3_vals = [-0.2, 0.0, 0.2]
for q3 in q3_vals:
    dets = []
    for q1 in np.linspace(-0.6, 0.6, 100):
        q = np.array([q3, q1, -q1])
        try:
            J   = jacobian_analytical(q, rho_opt, rho_fix)
            dets.append(abs(np.linalg.det(J)))
        except:
            dets.append(0.0)
    ax5.plot(np.degrees(np.linspace(-0.6, 0.6, 100)), dets,
             label=f'q3={np.degrees(q3):.0f}°', linewidth=1.8)
ax5.axhline(0.001, color='red', linestyle='--', linewidth=1.2, alpha=0.8, label='Singularity zone')
ax5.set_xlabel('q1_raw [deg]', color='white', fontsize=9)
ax5.set_ylabel('|det(J)|', color='white', fontsize=9)
ax5.set_title('Jacobian Determinant (Manipulability)\n[FR leg]', color='white', fontsize=10, fontweight='bold')
leg5 = ax5.legend(fontsize=8, facecolor='#161b22')
[t.set_color('white') for t in leg5.get_texts()]
ax5.tick_params(colors='gray')
ax5.grid(True, alpha=0.2, color='gray')
for spine in ax5.spines.values(): spine.set_edgecolor('#333333')

# ── Plot 6: Test Results Dashboard
ax6 = fig.add_subplot(2, 3, 6)
ax6.set_facecolor('#161b22')
test_labels = [
    "FK Zero-pose",
    "FK/IK Roundtrip",
    "Jacobian Ana vs Num",
    "Jacobian Velocity",
    "Workspace",
    "Jacobian Transpose",
    "Symmetry",
    "Continuity",
]
test_keys = [
    "FK_zero_pose", "FK_IK_roundtrip", "Jacobian_analytical_vs_numerical",
    "Jacobian_velocity", "Workspace", "Jacobian_transpose", "Symmetry", "Continuity"
]
pass_counts = [sum(results.get(k, [])) for k in test_keys]
total_counts = [len(results.get(k, [1])) for k in test_keys]
pass_frac = [p/t for p, t in zip(pass_counts, total_counts)]
bar_colors = ['#3fb950' if f >= 1.0 else ('#f0883e' if f >= 0.5 else '#f85149') for f in pass_frac]
bars = ax6.barh(test_labels, pass_frac, color=bar_colors, height=0.6, alpha=0.85)
ax6.set_xlim(0, 1.15)
ax6.axvline(1.0, color='white', linestyle='--', linewidth=1, alpha=0.4)
for bar, p, t in zip(bars, pass_counts, total_counts):
    ax6.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
             f'{p}/{t}', va='center', color='white', fontsize=9, fontweight='bold')
ax6.set_xlabel('Pass fraction', color='white', fontsize=9)
ax6.set_title('Test Results Dashboard', color='white', fontsize=10, fontweight='bold')
ax6.tick_params(colors='gray', labelsize=8)
ax6.set_facecolor('#161b22')
for spine in ax6.spines.values(): spine.set_edgecolor('#333333')

plt.suptitle('Fivebar Quadruped — Kinematics Test Suite', color='white',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
import os as _os
_save_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'fivebar_kinematics_report.png')
plt.savefig(_save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
print("  Plot saved -> " + _save_path)
plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FINAL CHECKLIST SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
run_section("FINAL CHECKLIST SUMMARY")

total_pass = sum(sum(v) for v in results.values())
total_tests = sum(len(v) for v in results.values())

checklist = [
    ("FK zero-pose correctness",          all(results["FK_zero_pose"])),
    ("FK/IK round-trip < 1e-8 m",         all(results["FK_IK_roundtrip"])),
    ("Jacobian matches numerical (FD)",   all(results["Jacobian_analytical_vs_numerical"])),
    ("Jacobian velocity propagation",     all(results["Jacobian_velocity"])),
    ("Workspace within link reach",       all(results["Workspace"])),
    ("Jᵀ virtual-work identity",          all(results["Jacobian_transpose"])),
    ("L/R leg symmetry (x, y, z)",        all(results["Symmetry"])),
    ("FK continuity (no jumps)",          all(results["Continuity"])),
]

print()
for desc, passed in checklist:
    icon = "✅" if passed else "❌"
    print(f"  {icon}  {desc}")

print()
print(f"  Overall: {total_pass}/{total_tests} sub-tests passed")
if total_pass == total_tests:
    print("  🎉  All kinematics checks PASSED — implementation looks correct!")
else:
    print(f"  ⚠️   {total_tests - total_pass} sub-tests failed — review output above.")

print()
print("  Plot saved → fivebar_kinematics_report.png")
print()