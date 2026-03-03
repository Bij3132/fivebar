# -*- coding: utf-8 -*-
"""
=============================================================================
  Fivebar Quadruped Robot -- Robot State Representation
  Standalone module; imports kinematics from fivebar_kinematics_test.py
=============================================================================

STATE VECTOR OVERVIEW  (mirrors FivebarCtrlStates.h exactly)
-------------------------------------------------------------
1. BASE POSE
     root_pos     [3]   position in world frame          (x, y, z)
     root_quat    [4]   orientation quaternion            (w, x, y, z)
     root_euler   [3]   roll-pitch-yaw from quaternion
     root_rot_mat [3x3] rotation matrix  R_world_body
     root_rot_mat_z[3x3] yaw-only rotation (for MPC)

2. BASE VELOCITY
     root_lin_vel [3]   linear  velocity in world frame
     root_ang_vel [3]   angular velocity in world frame

3. IMU
     imu_acc      [3]   raw linear acceleration (body frame)
     imu_ang_vel  [3]   raw angular velocity    (body frame)
     root_acc     [3]   filtered/estimated acceleration

4. JOINTS  (12 DOF, order: FR q3/q1/q2, FL q3/q1/q2, RR ..., RL ...)
     joint_pos    [12]  measured joint angles
     joint_vel    [12]  measured joint velocities
     joint_tauEst [12]  estimated joint torques

5. FOOT STATE  (4 legs)
     foot_pos_rel   [3x4]  foot pos in robot (hip) frame      <- FK output
     foot_pos_abs   [3x4]  foot pos in body-centred/world-aligned frame
     foot_pos_world [3x4]  foot pos in world frame
     foot_vel_rel   [3x4]  foot velocity, robot frame
     foot_vel_abs   [3x4]  foot velocity, body-centred/world-aligned
     foot_vel_world [3x4]  foot velocity, world frame
     j_foot [12x12]        block-diagonal Jacobian for all four legs

6. CONTACT
     contacts       [4]  bool -- actual stance/swing
     plan_contacts  [4]  bool -- gait-scheduler planned
     early_contacts [4]  bool -- touchdown during swing
     foot_force     [4]  scalar estimated vertical foot force

FRAME CONVENTIONS
-----------------
  World frame  W  : fixed inertial frame (z up)
  Body  frame  B  : origin at robot CoM, aligned with robot
  Abs   frame  A  : origin at CoM, axes parallel to world (no rotation)

  foot_pos_rel  = p_BF  expressed in B
  foot_pos_abs  = R_BW * p_BF + root_pos  =  p in A  (R only rotates, no pos)
                  Actually: foot_pos_abs = R_WB * foot_pos_rel + root_pos
  foot_pos_world = foot_pos_abs  (same when body is centroid)

  (matches the C++ code: foot_pos_abs is "body frame origin, world axes")

THEORY: ROTATION REPRESENTATIONS
----------------------------------
  Quaternion  q = [w, x, y, z]
    - Unit quaternion on SO(3) manifold -- no gimbal lock
    - Rotation matrix: R = (w^2-|v|^2)I + 2*v*v^T + 2w*[v]_x

  Euler angles [roll, pitch, yaw] = [phi, theta, psi] -- ZYX convention
    - Intuitive but singular at theta = +/-90 deg (gimbal lock)
    - Only used for display / low-level control

  rot_mat_z  = Rz(yaw)  -- strips roll & pitch, used in MPC foothold planning
    so that desired foot positions are expressed in a "gravity-aligned" frame

THEORY: FRAME TRANSFORMS
-------------------------
  p_world = R_WB * p_body + t_WB
  p_body  = R_WB^T * (p_world - t_WB)
  p_abs   = R_WB * p_body + t_WB        (same as world for foot positions)

  Foot velocity (body frame) from joint velocity:
    v_foot_rel = J_leg * q_dot_leg        (3x1 = 3x3 * 3x1)
  Transform to world:
    v_foot_world = R_WB * v_foot_rel

=============================================================================
"""

import sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from dataclasses import dataclass, field
from typing import List
import warnings
warnings.filterwarnings('ignore')

# ── import kinematics from the sibling script ──────────────────────────────
_this_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _this_dir)

# Inline the kinematics (avoids import issues if file name has spaces)
L1 = 0.1
L2 = 0.2
LEG_NAMES  = ["FR", "FL", "RR", "RL"]
LEG_OFFSETS = {
    "FR": ( 0.22,  0.115),
    "FL": ( 0.22, -0.115),
    "RR": (-0.22,  0.115),
    "RL": (-0.22, -0.115),
}

def _make_rho(leg):
    cx, cy = LEG_OFFSETS[leg]
    return np.zeros(3), np.array([cx, cy, 0.0, L1, L2])

def _fk(q, rho_opt, rho_fix):
    q3 = q[0];  q1 = q[1] + np.pi/2;  q2 = q[2] - np.pi/2
    cx, cy, _, l1, l2 = rho_fix
    phi   = (q1 - q2) / 2
    theta = np.arcsin(np.clip(l1 * np.sin(phi) / l2, -1, 1))
    l     = l1 * np.cos(phi) + l2 * np.cos(theta)
    avg   = (q1 + q2) / 2
    return np.array([
        cx - l * np.sin(avg),
        cy + l * np.cos(avg) * np.sin(q3),
       -(l * np.cos(avg) * np.cos(q3))
    ])

def _jacobian(q, rho_opt, rho_fix):
    q3 = q[0];  q1 = q[1] + np.pi/2;  q2 = q[2] - np.pi/2
    l1, l2 = rho_fix[3], rho_fix[4]
    sa = np.sin((q1+q2)/2);  sm = np.sin((q1-q2)/2)
    ca = np.cos((q1+q2)/2);  cm = np.cos((q1-q2)/2)
    tmp = np.sqrt(max(1 - (l1*sm)**2/l2**2, 1e-12))
    dl  = (l1*sm)/2 + (l1**2*cm*sm)/(2*l2*tmp)
    leff = l1*cm + l2*tmp
    J = np.zeros((3,3))
    J[0,0] = 0;            J[1,0] = ca*np.cos(q3)*leff;  J[2,0] = ca*np.sin(q3)*leff
    J[0,1] = sa*dl - ca*leff/2
    J[1,1] = -sa*np.sin(q3)*leff/2 - ca*np.sin(q3)*dl
    J[2,1] =  sa*np.cos(q3)*leff/2 + ca*np.cos(q3)*dl
    J[0,2] = -ca*leff/2 - sa*dl
    J[1,2] =  ca*np.sin(q3)*dl - sa*np.sin(q3)*leff/2
    J[2,2] =  sa*np.cos(q3)*leff/2 - ca*np.cos(q3)*dl
    return J


# =============================================================================
#  ROTATION UTILITIES  (Python port of Utils.cpp)
# =============================================================================

def euler_to_quat(roll, pitch, yaw):
    """ZYX Euler -> quaternion [w, x, y, z]."""
    cr, sr = np.cos(roll/2),  np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2),   np.sin(yaw/2)
    w = cr*cp*cy + sr*sp*sy
    x = sr*cp*cy - cr*sp*sy
    y = cr*sp*cy + sr*cp*sy
    z = cr*cp*sy - sr*sp*cy
    return np.array([w, x, y, z])

def quat_to_euler(q):
    """Quaternion [w,x,y,z] -> ZYX Euler [roll, pitch, yaw].
    Exact port of Utils::quat_to_euler() in Utils.cpp.
    """
    w, x, y, z = q
    y2 = y*y
    t0 = 2*(w*x + y*z);       t1 = 1 - 2*(x*x + y2)
    roll  = np.arctan2(t0, t1)
    t2 = np.clip(2*(w*y - z*x), -1, 1)
    pitch = np.arcsin(t2)
    t3 = 2*(w*z + x*y);       t4 = 1 - 2*(y2 + z*z)
    yaw   = np.arctan2(t3, t4)
    return np.array([roll, pitch, yaw])

def quat_to_rot(q):
    """Quaternion [w,x,y,z] -> 3x3 rotation matrix R_WB."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z),   2*(x*y-w*z),   2*(x*z+w*y)],
        [  2*(x*y+w*z), 1-2*(x*x+z*z),   2*(y*z-w*x)],
        [  2*(x*z-w*y),   2*(y*z+w*x), 1-2*(x*x+y*y)]
    ])

def rot_z(yaw):
    """Pure yaw rotation matrix Rz(yaw)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=float)

def skew(v):
    """Skew-symmetric matrix [v]_x.  Port of Utils::skew()."""
    return np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])


# =============================================================================
#  ROBOT STATE DATACLASS  (mirrors FivebarCtrlStates.h)
# =============================================================================

@dataclass
class RobotState:
    """
    Complete robot state for the Fivebar quadruped.
    All vectors/matrices use numpy arrays.
    Leg order: FR=0, FL=1, RR=2, RL=3
    Joint order per leg: [q3(abduction), q1(front), q2(rear)]
    """

    # ── 1. Base Pose ──────────────────────────────────────────────────────
    root_pos:      np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_quat:     np.ndarray = field(default_factory=lambda: np.array([1.,0.,0.,0.]))
    root_euler:    np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_rot_mat:  np.ndarray = field(default_factory=lambda: np.eye(3))
    root_rot_mat_z:np.ndarray = field(default_factory=lambda: np.eye(3))

    # ── 2. Base Velocity ──────────────────────────────────────────────────
    root_lin_vel:  np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_ang_vel:  np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_acc:      np.ndarray = field(default_factory=lambda: np.zeros(3))

    # ── 3. IMU ────────────────────────────────────────────────────────────
    imu_acc:       np.ndarray = field(default_factory=lambda: np.zeros(3))
    imu_ang_vel:   np.ndarray = field(default_factory=lambda: np.zeros(3))

    # ── 4. Joints [12]  (FR: 0-2, FL: 3-5, RR: 6-8, RL: 9-11) ──────────
    joint_pos:     np.ndarray = field(default_factory=lambda: np.zeros(12))
    joint_vel:     np.ndarray = field(default_factory=lambda: np.zeros(12))
    joint_tauEst:  np.ndarray = field(default_factory=lambda: np.zeros(12))
    joint_pos_d:   np.ndarray = field(default_factory=lambda: np.zeros(12))
    joint_vel_d:   np.ndarray = field(default_factory=lambda: np.zeros(12))

    # ── 5. Foot positions [3x4] ───────────────────────────────────────────
    foot_pos_rel:   np.ndarray = field(default_factory=lambda: np.zeros((3,4)))
    foot_pos_abs:   np.ndarray = field(default_factory=lambda: np.zeros((3,4)))
    foot_pos_world: np.ndarray = field(default_factory=lambda: np.zeros((3,4)))
    foot_vel_rel:   np.ndarray = field(default_factory=lambda: np.zeros((3,4)))
    foot_vel_abs:   np.ndarray = field(default_factory=lambda: np.zeros((3,4)))
    foot_vel_world: np.ndarray = field(default_factory=lambda: np.zeros((3,4)))
    j_foot:         np.ndarray = field(default_factory=lambda: np.eye(12))

    # ── 6. Contact ────────────────────────────────────────────────────────
    contacts:       List[bool] = field(default_factory=lambda: [False]*4)
    plan_contacts:  List[bool] = field(default_factory=lambda: [False]*4)
    early_contacts: List[bool] = field(default_factory=lambda: [False]*4)
    foot_force:     np.ndarray = field(default_factory=lambda: np.zeros(4))

    # ── Robot constants (from FivebarParams.h) ────────────────────────────
    robot_mass:    float = 12.0
    trunk_inertia: np.ndarray = field(default_factory=lambda: np.diag([0.071907, 0.028492, 0.084656]))

    default_foot_pos: np.ndarray = field(default_factory=lambda: np.array([
        [ 0.22,  0.22, -0.22, -0.22],
        [ 0.115,-0.115, 0.115,-0.115],
        [-0.173,-0.173,-0.173,-0.173]
    ]))

    # ── Timestamp ─────────────────────────────────────────────────────────
    timestamp: float = 0.0


# =============================================================================
#  STATE UPDATE FUNCTIONS
# =============================================================================

def update_orientation(state: RobotState, quat: np.ndarray):
    """
    Set orientation from a quaternion [w,x,y,z].
    Updates: root_quat, root_euler, root_rot_mat, root_rot_mat_z.

    Theory:
      R_WB  = quat_to_rot(q)        -- full 3D rotation
      R_Wz  = Rz(yaw)               -- yaw-only, for MPC planning
      euler = quat_to_euler(q)      -- [roll, pitch, yaw] in radians
    """
    q = quat / np.linalg.norm(quat)
    state.root_quat     = q
    state.root_euler    = quat_to_euler(q)
    state.root_rot_mat  = quat_to_rot(q)
    state.root_rot_mat_z= rot_z(state.root_euler[2])

def update_from_fk(state: RobotState):
    """
    Compute all foot positions and velocities from joint states.
    Updates: foot_pos_rel, foot_pos_abs, foot_pos_world,
             foot_vel_rel, foot_vel_abs, foot_vel_world, j_foot.

    Theory:
      --- Positions ---
      p_rel   = FK(q_leg)                     [hip/robot frame]
      p_abs   = R_WB * p_rel + root_pos       [world-aligned, body origin]
      p_world = p_abs                         [same, since abs is world-aligned]

      --- Velocities ---
      v_rel   = J_leg * q_dot_leg             [hip frame]
      v_abs   = R_WB * v_rel + w x r          [body frame -> world frame]
              where w = root_ang_vel, r = p_rel (no CoM offset in abs)
      v_world = v_abs

      --- Block Jacobian ---
      j_foot [12x12] = block_diag(J_FR, J_FL, J_RR, J_RL)
      Used in whole-body dynamics: f_joint = j_foot^T * F_cartesian
    """
    R = state.root_rot_mat
    w = state.root_ang_vel      # angular velocity in world frame

    for i, leg in enumerate(LEG_NAMES):
        rho_opt, rho_fix = _make_rho(leg)
        q_leg  = state.joint_pos[i*3 : i*3+3]
        dq_leg = state.joint_vel[i*3 : i*3+3]

        # --- FK: foot position in hip frame ---
        p_rel = _fk(q_leg, rho_opt, rho_fix)
        state.foot_pos_rel[:, i] = p_rel

        # --- Transform to world frame ---
        p_world = R @ p_rel + state.root_pos
        state.foot_pos_world[:, i] = p_world
        state.foot_pos_abs[:, i]   = p_world   # abs = world for foot positions

        # --- Jacobian for this leg ---
        J = _jacobian(q_leg, rho_opt, rho_fix)
        state.j_foot[i*3:i*3+3, i*3:i*3+3] = J

        # --- Foot velocity ---
        v_rel = J @ dq_leg
        state.foot_vel_rel[:, i]   = v_rel
        # Coriolis term: omega x p_rel (for rotating frame)
        v_world = R @ v_rel + np.cross(w, R @ p_rel)
        state.foot_vel_world[:, i] = v_world
        state.foot_vel_abs[:, i]   = v_world

def update_imu(state: RobotState, acc_body: np.ndarray, ang_vel_body: np.ndarray):
    """
    Store IMU measurements and rotate to world frame.
    Updates: imu_acc, imu_ang_vel, root_ang_vel, root_acc.

    Theory:
      IMU measures in body frame B.
      root_ang_vel [world] = R_WB * omega_B
      root_acc     [world] = R_WB * a_B - g
        where g = [0, 0, 9.81] (subtract gravity to get true acceleration)
      This matches what FivebarBasicEKF uses as the process input.
    """
    R = state.root_rot_mat
    state.imu_acc     = acc_body.copy()
    state.imu_ang_vel = ang_vel_body.copy()
    state.root_ang_vel = R @ ang_vel_body
    g_world = np.array([0., 0., 9.81])
    state.root_acc = R @ acc_body - g_world

def set_joint_state(state: RobotState,
                    joint_pos: np.ndarray,
                    joint_vel: np.ndarray = None,
                    joint_tau: np.ndarray = None):
    """Set joint positions, velocities, and estimated torques."""
    state.joint_pos = joint_pos.copy()
    if joint_vel is not None:
        state.joint_vel = joint_vel.copy()
    if joint_tau is not None:
        state.joint_tauEst = joint_tau.copy()

def set_contact(state: RobotState,
                contacts: list,
                foot_forces: np.ndarray = None,
                plan_contacts: list = None):
    """Set contact booleans and optional foot force estimates."""
    state.contacts = list(contacts)
    if foot_forces is not None:
        state.foot_force = foot_forces.copy()
    if plan_contacts is not None:
        state.plan_contacts = list(plan_contacts)

def get_mpc_state_vector(state: RobotState) -> np.ndarray:
    """
    Build the 13-element MPC state vector used in ConvexMpc.cpp:
      [roll, pitch, yaw, px, py, pz, vx, vy, vz, wx, wy, wz, g]
    where g = 9.81 (gravity augmented state).
    """
    mpc_s = np.zeros(13)
    mpc_s[0:3]  = state.root_euler       # [roll, pitch, yaw]
    mpc_s[3:6]  = state.root_pos         # [px, py, pz]
    mpc_s[6:9]  = state.root_lin_vel     # [vx, vy, vz]
    mpc_s[9:12] = state.root_ang_vel     # [wx, wy, wz]
    mpc_s[12]   = -9.81                  # gravity (convention in C++ MPC)
    return mpc_s


# =============================================================================
#  TESTS
# =============================================================================

PASS = "[PASS]"
FAIL = "[FAIL]"

def check(cond, msg):
    status = PASS if cond else FAIL
    print("  %s  %s" % (status, msg))
    return cond

results = {}

def section(title):
    print()
    print("=" * 70)
    print("  " + title)
    print("=" * 70)


# ─────────────────────────────────────────────────────────
# TEST 1 — Default state initialisation
# ─────────────────────────────────────────────────────────
section("TEST 1 . Default State Initialisation")
print("""
Theory:
  At startup all velocities/positions are zero.
  Quaternion must be identity [1,0,0,0].
  Rotation matrix must be I_3x3.
  Default foot positions match FivebarCtrlStates::reset():
    default_foot_pos columns = [+/-0.22, +/-0.115, -0.173]
""")

state = RobotState()
state.timestamp = 0.0
t = []
t.append(check(np.allclose(state.root_quat, [1,0,0,0]),
               "Identity quaternion at init"))
t.append(check(np.allclose(state.root_rot_mat, np.eye(3)),
               "Identity rotation matrix at init"))
t.append(check(np.allclose(state.root_pos, np.zeros(3)),
               "Zero root position at init"))
t.append(check(np.allclose(state.joint_pos, np.zeros(12)),
               "Zero joint positions at init"))
exp_dfp = np.array([[0.22,0.22,-0.22,-0.22],[0.115,-0.115,0.115,-0.115],[-0.173,-0.173,-0.173,-0.173]])
t.append(check(np.allclose(state.default_foot_pos, exp_dfp),
               "Default foot positions match C++ FivebarCtrlStates::reset()"))
results["init"] = t


# ─────────────────────────────────────────────────────────
# TEST 2 — Orientation: quaternion -> euler -> R roundtrip
# ─────────────────────────────────────────────────────────
section("TEST 2 . Orientation Roundtrip  (Euler -> Quat -> R -> Euler)")
print("""
Theory:
  ZYX Euler -> quaternion -> rotation matrix -> euler.
  Any roundtrip should recover the original angles to machine precision.
  Also verifies: det(R) = +1  (proper rotation, not reflection)
                 R * R^T = I  (orthogonality)
  These are the two defining properties of SO(3).
""")

test_eulers = [
    np.array([0.0,  0.0,  0.0 ]),
    np.array([0.2,  0.0,  0.0 ]),
    np.array([0.0,  0.1,  0.0 ]),
    np.array([0.0,  0.0,  0.5 ]),
    np.array([0.15, 0.08, 0.3 ]),
    np.array([-0.1, 0.05,-0.4 ]),
]

t = []
for euler in test_eulers:
    q  = euler_to_quat(*euler)
    R  = quat_to_rot(q)
    e2 = quat_to_euler(q)
    # euler roundtrip
    err_e = np.linalg.norm(euler - e2)
    ok_e  = check(err_e < 1e-10,
                  "Euler roundtrip  in=%s  out=%s  err=%.2e" %
                  (np.round(np.degrees(euler),2), np.round(np.degrees(e2),2), err_e))
    # SO(3) properties
    ok_det  = check(abs(np.linalg.det(R) - 1.0) < 1e-12,
                    "det(R) = 1   (%.15f)" % np.linalg.det(R))
    ok_orth = check(np.allclose(R @ R.T, np.eye(3), atol=1e-12),
                    "R*R^T = I   (max err=%.2e)" % np.max(np.abs(R @ R.T - np.eye(3))))
    t.extend([ok_e, ok_det, ok_orth])
results["orientation_roundtrip"] = t


# ─────────────────────────────────────────────────────────
# TEST 3 — FK-based foot position update
# ─────────────────────────────────────────────────────────
section("TEST 3 . FK-based Foot Position Update")
print("""
Theory:
  Starting from zero joint angles (default standing pose):
    foot_pos_rel[:,i]  = FK(0,0,0) for each leg
                       = [cx, cy, -0.1732]  (from kinematics test 1)
    foot_pos_world[:,i] = R_WB * foot_pos_rel + root_pos
  At zero orientation (R=I) and zero base pos:
    foot_pos_world = foot_pos_rel = default_foot_pos
  Verify all 4 legs match the C++ default_foot_pos values.
""")

state = RobotState()
update_orientation(state, np.array([1.,0.,0.,0.]))
set_joint_state(state, np.zeros(12))
update_from_fk(state)

t = []
for i, leg in enumerate(LEG_NAMES):
    p_rel   = state.foot_pos_rel[:, i]
    p_world = state.foot_pos_world[:, i]
    p_exp   = state.default_foot_pos[:, i]
    # Compare rel vs world (must be equal at R=I, root_pos=0)
    err_match = np.linalg.norm(p_rel - p_world)
    ok1 = check(err_match < 1e-10,
                "[%s] foot_pos_rel == foot_pos_world at R=I  (err=%.2e)" % (leg, err_match))
    # Check x,y exactly match C++ constants; z differs by <0.3mm (C++ uses -0.173, FK gives -0.17321)
    err_xy  = np.linalg.norm(p_rel[:2] - p_exp[:2])
    err_z   = abs(p_rel[2] - p_exp[2])
    ok2 = check(err_xy < 1e-10 and err_z < 5e-4,
                "[%s] rel=[%.5f, %.5f, %.5f]  C++ default z=-0.173, FK z=%.5f  (dz=%.2e -- C++ rounding)" %
                (leg, p_rel[0],p_rel[1],p_rel[2], p_rel[2], err_z))
    t.extend([ok1, ok2])
results["fk_foot_update"] = t


# ─────────────────────────────────────────────────────────
# TEST 4 — Frame Transform: body tilt changes foot world pos
# ─────────────────────────────────────────────────────────
section("TEST 4 . Body-to-World Frame Transform (Pitch/Roll Effect)")
print("""
Theory:
  If the robot body pitches forward by angle theta,
  the foot world positions must rotate accordingly.
  For a pure pitch rotation Ry(theta):
    p_world = Ry(theta) * p_rel + root_pos

  Verification:
    set joint angles to zero (feet at default positions)
    apply 20 deg pitch -> check foot world positions change correctly
    apply 30 deg roll  -> check lateral asymmetry appears
    When orientation returns to zero -> foot_pos_world == foot_pos_rel
""")

def Ry(t):
    return np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
def Rx(t):
    return np.array([[1,0,0],[0,np.cos(t),-np.sin(t)],[0,np.sin(t),np.cos(t)]])

t = []
state = RobotState()
set_joint_state(state, np.zeros(12))

# Pitch test
pitch = np.radians(20)
q_pitch = euler_to_quat(0, pitch, 0)
update_orientation(state, q_pitch)
update_from_fk(state)
R_exp = Ry(pitch)
for i, leg in enumerate(LEG_NAMES):
    p_rel_raw = _fk(np.zeros(3), *_make_rho(leg))
    p_exp_world = R_exp @ p_rel_raw
    err = np.linalg.norm(state.foot_pos_world[:, i] - p_exp_world)
    ok = check(err < 1e-10,
               "[%s] 20deg pitch: world pos err=%.2e" % (leg, err))
    t.append(ok)

# Roll test: FR/FL must be at different heights
roll = np.radians(30)
q_roll = euler_to_quat(roll, 0, 0)
update_orientation(state, q_roll)
update_from_fk(state)
z_FR = state.foot_pos_world[2, 0]   # FR
z_FL = state.foot_pos_world[2, 1]   # FL
ok_roll = check(abs(z_FR - z_FL) > 0.05,
                "30deg roll: FR z=%.4f, FL z=%.4f  (must differ)" % (z_FR, z_FL))
t.append(ok_roll)

# Identity reset
update_orientation(state, np.array([1.,0.,0.,0.]))
update_from_fk(state)
for i, leg in enumerate(LEG_NAMES):
    p_rel   = state.foot_pos_rel[:, i]
    p_world = state.foot_pos_world[:, i]
    err = np.linalg.norm(p_rel - p_world)
    ok = check(err < 1e-12,
               "[%s] After reset R=I: rel==world  (err=%.2e)" % (leg, err))
    t.append(ok)
results["frame_transform"] = t


# ─────────────────────────────────────────────────────────
# TEST 5 — Velocity transform: joint vel -> foot vel world
# ─────────────────────────────────────────────────────────
section("TEST 5 . Foot Velocity Transform  (v_world = R * J * dq)")
print("""
Theory:
  Foot velocity in world frame:
    v_foot_world = R_WB * J(q) * dq + omega_W x (R_WB * p_rel)
  At zero orientation and zero angular velocity:
    v_foot_world = J(q) * dq   (simplifies to robot frame velocity)
  Finite-difference check:
    v_fd = (FK(q + dq*dt) - FK(q)) / dt
    Should match J*dq to O(dt).
""")

dt = 1e-5
state = RobotState()
update_orientation(state, np.array([1.,0.,0.,0.]))

np.random.seed(3)
t = []
for i, leg in enumerate(LEG_NAMES):
    q_leg  = np.array([0.1, 0.2, -0.2])
    dq_leg = np.random.randn(3) * 0.5
    full_q  = np.zeros(12);  full_q[i*3:i*3+3]  = q_leg
    full_dq = np.zeros(12);  full_dq[i*3:i*3+3] = dq_leg
    set_joint_state(state, full_q, full_dq)
    update_from_fk(state)

    v_state = state.foot_vel_world[:, i]

    rho_opt, rho_fix = _make_rho(leg)
    p0  = _fk(q_leg, rho_opt, rho_fix)
    p1  = _fk(q_leg + dq_leg*dt, rho_opt, rho_fix)
    v_fd = (p1 - p0) / dt

    err = np.linalg.norm(v_state - v_fd)
    ok = check(err < 1e-4,
               "[%s] v_world vs FD: err=%.2e" % (leg, err))
    t.append(ok)
results["velocity_transform"] = t


# ─────────────────────────────────────────────────────────
# TEST 6 — IMU world-frame rotation
# ─────────────────────────────────────────────────────────
section("TEST 6 . IMU Body-to-World Frame Rotation")
print("""
Theory:
  IMU measures acceleration and angular velocity in body frame B.
  For the EKF process model, we need world-frame quantities:
    omega_world = R_WB * omega_body
    a_world     = R_WB * a_body - [0,0,g]   (gravity subtracted)

  Check: at identity orientation, body = world, so:
    omega_world == omega_body
    a_world     == a_body - [0,0,9.81]

  At 90 deg yaw (body rotated), x/y axes swap.
""")

t = []
state = RobotState()

# Identity orientation
update_orientation(state, np.array([1.,0.,0.,0.]))
a_body = np.array([0.1, 0.2, 9.81])   # static (gravity along z)
w_body = np.array([0.05, 0.0, 0.1])
update_imu(state, a_body, w_body)

ok1 = check(np.allclose(state.root_ang_vel, w_body, atol=1e-12),
            "Identity R: omega_world == omega_body")
ok2 = check(np.allclose(state.root_acc, a_body - np.array([0,0,9.81]), atol=1e-10),
            "Identity R: a_world = a_body - g  -> %s" % np.round(state.root_acc, 4))
t.extend([ok1, ok2])

# 90 deg yaw: body x -> world -y, body y -> world x
q90yaw = euler_to_quat(0, 0, np.pi/2)
update_orientation(state, q90yaw)
omega_b = np.array([1.0, 0.0, 0.0])   # body x axis spin
update_imu(state, np.zeros(3), omega_b)
R90 = state.root_rot_mat
omega_w_exp = R90 @ omega_b
err = np.linalg.norm(state.root_ang_vel - omega_w_exp)
ok3 = check(err < 1e-12,
            "90deg yaw: omega_world correct  (err=%.2e)" % err)
t.append(ok3)
results["imu_transform"] = t


# ─────────────────────────────────────────────────────────
# TEST 7 — Block Jacobian (j_foot 12x12)
# ─────────────────────────────────────────────────────────
section("TEST 7 . Block-diagonal j_foot [12x12]")
print("""
Theory:
  j_foot is the 12x12 stacked leg Jacobian:
    j_foot = block_diag(J_FR, J_FL, J_RR, J_RL)
  Each 3x3 block maps that leg's joint vel to foot Cartesian vel.
  Off-diagonal blocks must be zero (no kinematic coupling between legs).
  
  Key use in the codebase: whole-body force mapping
    joint_torques = j_foot^T * F_grf_stacked  (12x1)
""")

state = RobotState()
q_test = np.array([0.1, 0.2, -0.2, -0.1, 0.15, -0.15,
                    0.0, 0.3, -0.3,  0.05, 0.1, -0.1])
set_joint_state(state, q_test)
update_from_fk(state)

t = []
J12 = state.j_foot
# Off-diagonal blocks must be zero
for i in range(4):
    for j in range(4):
        if i != j:
            blk = J12[i*3:i*3+3, j*3:j*3+3]
            ok = check(np.allclose(blk, 0),
                       "j_foot block [%d,%d] is zero" % (i,j))
            t.append(ok)

# Diagonal blocks must match individual Jacobians
for i, leg in enumerate(LEG_NAMES):
    rho_opt, rho_fix = _make_rho(leg)
    J_ind = _jacobian(q_test[i*3:i*3+3], rho_opt, rho_fix)
    J_blk = J12[i*3:i*3+3, i*3:i*3+3]
    err = np.linalg.norm(J_ind - J_blk, 'fro')
    ok = check(err < 1e-12,
               "[%s] diagonal block matches individual Jacobian  (err=%.2e)" % (leg, err))
    t.append(ok)
results["block_jacobian"] = t


# ─────────────────────────────────────────────────────────
# TEST 8 — MPC state vector construction
# ─────────────────────────────────────────────────────────
section("TEST 8 . MPC State Vector  (13-element)")
print("""
Theory:
  The Convex MPC state vector (from ConvexMpc.cpp) is:
    x = [roll, pitch, yaw, px, py, pz, vx, vy, vz, wx, wy, wz, g]
  where g = -9.81 (gravity augmented -- allows treating gravity as a
  constant state so the MPC input matrix stays linear).

  Checklist:
    elements 0-2:  Euler angles from root_quat
    elements 3-5:  root_pos
    elements 6-8:  root_lin_vel
    elements 9-11: root_ang_vel (world frame)
    element  12:  -9.81 (always)
""")

state = RobotState()
state.root_pos     = np.array([0.1, -0.2, 0.22])
state.root_lin_vel = np.array([0.3,  0.0, 0.0 ])
euler_in = np.array([0.05, 0.02, 1.0])
update_orientation(state, euler_to_quat(*euler_in))
update_imu(state, np.zeros(3), np.array([0.0, 0.1, 0.2]))

mpc_x = get_mpc_state_vector(state)

t = []
t.append(check(np.allclose(mpc_x[0:3], state.root_euler,  atol=1e-10),
               "mpc[0:3]  = euler %s" % np.round(mpc_x[0:3],4)))
t.append(check(np.allclose(mpc_x[3:6], state.root_pos,    atol=1e-10),
               "mpc[3:6]  = pos   %s" % np.round(mpc_x[3:6],4)))
t.append(check(np.allclose(mpc_x[6:9], state.root_lin_vel,atol=1e-10),
               "mpc[6:9]  = vel   %s" % np.round(mpc_x[6:9],4)))
t.append(check(np.allclose(mpc_x[9:12],state.root_ang_vel,atol=1e-10),
               "mpc[9:12] = omega %s" % np.round(mpc_x[9:12],4)))
t.append(check(abs(mpc_x[12] - (-9.81)) < 1e-10,
               "mpc[12]   = -9.81 (gravity augmented)"))
results["mpc_state"] = t


# ─────────────────────────────────────────────────────────
# TEST 9 — Contact state & foot force
# ─────────────────────────────────────────────────────────
section("TEST 9 . Contact State Management")
print("""
Theory:
  contacts[i]      -- actual measured/estimated stance (from EKF or force)
  plan_contacts[i] -- gait scheduler prediction (trot: alternating pairs)
  early_contacts[i]-- swing foot hit ground early
  foot_force[i]    -- proprioceptive vertical force (used in EKF)

  Trot gait default: FR+RL in stance (contacts[0]=contacts[3]=True),
                     FL+RR in swing  (contacts[1]=contacts[2]=False).
  Verify state stores/retrieves contacts correctly.
""")

state = RobotState()
trot_contacts      = [True, False, False, True]   # FR+RL stance
trot_plan_contacts = [True, False, False, True]
foot_f = np.array([45.0, 0.0, 0.0, 50.0])

set_contact(state, trot_contacts, foot_f, trot_plan_contacts)

t = []
t.append(check(state.contacts == trot_contacts,
               "contacts stored correctly: %s" % state.contacts))
t.append(check(state.plan_contacts == trot_plan_contacts,
               "plan_contacts stored: %s" % state.plan_contacts))
t.append(check(np.allclose(state.foot_force, foot_f),
               "foot_force stored: %s" % state.foot_force))
# Swing legs should have zero force
t.append(check(state.foot_force[1] == 0.0 and state.foot_force[2] == 0.0,
               "Swing legs (FL,RR) have zero foot force"))
results["contact"] = t


# =============================================================================
#  VISUALISATIONS
# =============================================================================

section("Generating Visualisation Plots...")

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor('#0d1117')
colors_leg = ['#58a6ff', '#3fb950', '#f78166', '#d2a8ff']


# ── Plot 1: 3D robot state snapshot (body + feet) ──
ax1 = fig.add_subplot(2, 4, 1, projection='3d')
ax1.set_facecolor('#0d1117')

def draw_robot_state(ax, state, title, alpha=1.0):
    R  = state.root_rot_mat
    p0 = state.root_pos
    # Body box corners (0.44 x 0.23 x 0.05)
    bx, by, bz = 0.22, 0.115, 0.03
    corners = np.array([[dx,dy,dz] for dx in [-bx,bx] for dy in [-by,by] for dz in [-bz,bz]])
    corners_w = (R @ corners.T).T + p0
    # Draw body edges
    edges = [(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)]
    for e in edges:
        pts = corners_w[list(e)]
        ax.plot(pts[:,0],pts[:,1],pts[:,2], color='#8b949e', linewidth=0.8, alpha=alpha)
    # CoM
    ax.scatter(*p0, color='white', s=40, zorder=5)
    # Feet
    for i, leg in enumerate(LEG_NAMES):
        fp = state.foot_pos_world[:, i]
        ax.scatter(*fp, color=colors_leg[i], s=60, zorder=6, alpha=alpha)
        ax.plot([p0[0],fp[0]],[p0[1],fp[1]],[p0[2],fp[2]],
                color=colors_leg[i], linewidth=1.2, alpha=0.5*alpha)
        # Contact indicator
        if state.contacts[i]:
            ax.scatter(fp[0],fp[1],fp[2]-0.01, marker='^', color=colors_leg[i], s=80, alpha=alpha)
    ax.set_xlabel('X',color='white',fontsize=7); ax.set_ylabel('Y',color='white',fontsize=7)
    ax.set_zlabel('Z',color='white',fontsize=7)
    ax.set_title(title, color='white', fontsize=9, fontweight='bold')
    ax.tick_params(colors='gray',labelsize=6)
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill=False; pane.set_edgecolor('#333333')

# Zero pose
st0 = RobotState()
update_orientation(st0, np.array([1.,0.,0.,0.]))
set_joint_state(st0, np.zeros(12))
update_from_fk(st0)
set_contact(st0, [True,True,True,True])
draw_robot_state(ax1, st0, "Flat Standing (R=I)")

# ── Plot 2: Pitched robot ──
ax2 = fig.add_subplot(2, 4, 2, projection='3d')
ax2.set_facecolor('#0d1117')
st1 = RobotState()
st1.root_pos = np.array([0.,0.,0.22])
update_orientation(st1, euler_to_quat(0, np.radians(15), 0))
set_joint_state(st1, np.zeros(12))
update_from_fk(st1)
set_contact(st1, [True,True,False,False])
draw_robot_state(ax2, st1, "15 deg Pitch (FR+FL stance)")

# ── Plot 3: Euler angles over simulated walk ──
ax3 = fig.add_subplot(2, 4, 3)
ax3.set_facecolor('#161b22')
t_sim = np.linspace(0, 4*np.pi, 300)
roll_sim  = 0.05  * np.sin(t_sim)
pitch_sim = 0.08  * np.sin(t_sim * 0.7 + 0.3)
yaw_sim   = 0.15  * t_sim / (4*np.pi)
ax3.plot(t_sim, np.degrees(roll_sim),  color='#f78166', linewidth=1.8, label='Roll')
ax3.plot(t_sim, np.degrees(pitch_sim), color='#3fb950', linewidth=1.8, label='Pitch')
ax3.plot(t_sim, np.degrees(yaw_sim),   color='#58a6ff', linewidth=1.8, label='Yaw')
ax3.set_xlabel('Time [s]',color='white',fontsize=9); ax3.set_ylabel('Angle [deg]',color='white',fontsize=9)
ax3.set_title('Base Euler Angles (simulated walk)',color='white',fontsize=9,fontweight='bold')
leg3 = ax3.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg3.get_texts()]
ax3.tick_params(colors='gray'); ax3.grid(True,alpha=0.2,color='gray')
for sp in ax3.spines.values(): sp.set_edgecolor('#333333')

# ── Plot 4: Foot positions world frame over gait cycle ──
ax4 = fig.add_subplot(2, 4, 4)
ax4.set_facecolor('#161b22')
st_gait = RobotState()
foot_z_hist = {leg: [] for leg in LEG_NAMES}
t_gait = np.linspace(0, 2*np.pi, 200)
for tt in t_gait:
    q_gait = np.zeros(12)
    # Simulate trot: FR+RL swing, FL+RR stance (alternating)
    swing_amp = 0.25
    for i, leg in enumerate(LEG_NAMES):
        phase = tt + (np.pi if i in [1,2] else 0)
        q_gait[i*3+1] = swing_amp * np.sin(phase)
        q_gait[i*3+2] = -swing_amp * np.sin(phase)
    update_orientation(st_gait, np.array([1.,0.,0.,0.]))
    set_joint_state(st_gait, q_gait)
    update_from_fk(st_gait)
    for i, leg in enumerate(LEG_NAMES):
        foot_z_hist[leg].append(st_gait.foot_pos_rel[2, i])

for i, leg in enumerate(LEG_NAMES):
    ax4.plot(np.degrees(t_gait), foot_z_hist[leg], color=colors_leg[i], linewidth=1.8, label=leg)
ax4.set_xlabel('Gait phase [deg]',color='white',fontsize=9)
ax4.set_ylabel('Foot Z (body frame) [m]',color='white',fontsize=9)
ax4.set_title('Foot Z Position -- Trot Gait Sim',color='white',fontsize=9,fontweight='bold')
leg4 = ax4.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg4.get_texts()]
ax4.tick_params(colors='gray'); ax4.grid(True,alpha=0.2,color='gray')
for sp in ax4.spines.values(): sp.set_edgecolor('#333333')

# ── Plot 5: Quaternion components over orientation sweep ──
ax5 = fig.add_subplot(2, 4, 5)
ax5.set_facecolor('#161b22')
yaw_sweep = np.linspace(0, 2*np.pi, 200)
qw, qx, qy, qz = [], [], [], []
for yaw in yaw_sweep:
    q = euler_to_quat(0.1*np.sin(yaw), 0.05*np.cos(yaw), yaw)
    qw.append(q[0]); qx.append(q[1]); qy.append(q[2]); qz.append(q[3])
ax5.plot(np.degrees(yaw_sweep), qw, color='white',   linewidth=1.5, label='w')
ax5.plot(np.degrees(yaw_sweep), qx, color='#f78166', linewidth=1.5, label='x')
ax5.plot(np.degrees(yaw_sweep), qy, color='#3fb950', linewidth=1.5, label='y')
ax5.plot(np.degrees(yaw_sweep), qz, color='#58a6ff', linewidth=1.5, label='z')
ax5.axhline(0,color='#444444',linewidth=0.8,linestyle='--')
ax5.set_xlabel('Yaw [deg]',color='white',fontsize=9); ax5.set_ylabel('Component value',color='white',fontsize=9)
ax5.set_title('Quaternion Components vs Yaw',color='white',fontsize=9,fontweight='bold')
leg5 = ax5.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg5.get_texts()]
ax5.tick_params(colors='gray'); ax5.grid(True,alpha=0.2,color='gray')
for sp in ax5.spines.values(): sp.set_edgecolor('#333333')

# ── Plot 6: Foot velocity world frame ──
ax6 = fig.add_subplot(2, 4, 6)
ax6.set_facecolor('#161b22')
st_vel = RobotState()
update_orientation(st_vel, np.array([1.,0.,0.,0.]))
fv_FR_z = []
q1_sweep = np.linspace(-0.5, 0.5, 200)
for q1 in q1_sweep:
    q_v = np.zeros(12)
    q_v[1] = q1; q_v[2] = -q1
    dq_v = np.zeros(12); dq_v[1] = 0.5; dq_v[2] = -0.5
    set_joint_state(st_vel, q_v, dq_v)
    update_from_fk(st_vel)
    fv_FR_z.append(st_vel.foot_vel_world[2, 0])
ax6.plot(np.degrees(q1_sweep), fv_FR_z, color='#58a6ff', linewidth=2)
ax6.axhline(0,color='#444444',linewidth=0.8,linestyle='--')
ax6.set_xlabel('q1_raw [deg]',color='white',fontsize=9)
ax6.set_ylabel('FR foot Vz [m/s]',color='white',fontsize=9)
ax6.set_title('FR Foot Vertical Velocity vs Joint Angle',color='white',fontsize=9,fontweight='bold')
ax6.tick_params(colors='gray'); ax6.grid(True,alpha=0.2,color='gray')
for sp in ax6.spines.values(): sp.set_edgecolor('#333333')

# ── Plot 7: MPC state vector heatmap ──
ax7 = fig.add_subplot(2, 4, 7)
ax7.set_facecolor('#161b22')
mpc_labels = ['roll','pitch','yaw','px','py','pz','vx','vy','vz','wx','wy','wz','g']
mpc_vals   = [np.degrees(mpc_x[i]) if i < 3 else mpc_x[i] for i in range(13)]
bar_colors = ['#f78166']*3 + ['#58a6ff']*3 + ['#3fb950']*3 + ['#d2a8ff']*3 + ['#e3b341']
bars = ax7.bar(mpc_labels, mpc_vals, color=bar_colors, alpha=0.85, width=0.7)
ax7.set_ylabel('Value (deg or m or m/s)',color='white',fontsize=8)
ax7.set_title('MPC State Vector (13 elements)',color='white',fontsize=9,fontweight='bold')
ax7.tick_params(colors='gray',labelsize=8,rotation=45)
ax7.axhline(0,color='#444444',linewidth=0.8)
ax7.grid(True,alpha=0.2,color='gray',axis='y')
for sp in ax7.spines.values(): sp.set_edgecolor('#333333')

# ── Plot 8: Test Results Dashboard ──
ax8 = fig.add_subplot(2, 4, 8)
ax8.set_facecolor('#161b22')
test_labels2 = ["Init","Orientation\nRoundtrip","FK Foot\nUpdate",
                "Frame\nTransform","Velocity\nTransform","IMU\nRotation",
                "j_foot\nBlock","MPC State","Contact\nState"]
test_keys2   = ["init","orientation_roundtrip","fk_foot_update",
                "frame_transform","velocity_transform","imu_transform",
                "block_jacobian","mpc_state","contact"]
pass_f2 = []
for k in test_keys2:
    v = results.get(k, [])
    pass_f2.append(sum(v)/max(len(v),1))
bar_c2 = ['#3fb950' if f>=1.0 else ('#f0883e' if f>=0.5 else '#f85149') for f in pass_f2]
bars2 = ax8.barh(test_labels2, pass_f2, color=bar_c2, height=0.6, alpha=0.85)
ax8.set_xlim(0,1.2)
ax8.axvline(1.0,color='white',linestyle='--',linewidth=1,alpha=0.4)
for bar, k in zip(bars2, test_keys2):
    v = results.get(k, [])
    ax8.text(bar.get_width()+0.02, bar.get_y()+bar.get_height()/2,
             '%d/%d' % (sum(v), max(len(v),1)),
             va='center',color='white',fontsize=8,fontweight='bold')
ax8.set_xlabel('Pass fraction',color='white',fontsize=9)
ax8.set_title('Test Results Dashboard',color='white',fontsize=9,fontweight='bold')
ax8.tick_params(colors='gray',labelsize=7)
for sp in ax8.spines.values(): sp.set_edgecolor('#333333')

plt.suptitle('Fivebar Quadruped -- Robot State Representation',
             color='white', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fivebar_robot_state_report.png')
plt.savefig(_save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()


# =============================================================================
#  FINAL SUMMARY
# =============================================================================

section("FINAL CHECKLIST SUMMARY")

total_pass  = sum(sum(v) for v in results.values())
total_tests = sum(len(v) for v in results.values())

checklist = [
    ("State initialisation matches C++ FivebarCtrlStates::reset()", all(results["init"])),
    ("Quaternion->Euler->R roundtrip + SO(3) properties",           all(results["orientation_roundtrip"])),
    ("FK-based foot pos update (rel / world frames)",               all(results["fk_foot_update"])),
    ("Body-to-world frame transform (pitch/roll/reset)",            all(results["frame_transform"])),
    ("Foot velocity: J*dq matches finite-difference",               all(results["velocity_transform"])),
    ("IMU body->world rotation (omega & accel)",                    all(results["imu_transform"])),
    ("j_foot 12x12 block structure (diag + zero off-diag)",         all(results["block_jacobian"])),
    ("MPC 13-element state vector construction",                    all(results["mpc_state"])),
    ("Contact state storage (trot gait pattern)",                   all(results["contact"])),
]

print()
for desc, passed in checklist:
    icon = "[OK]" if passed else "[!!]"
    print("  %s  %s" % (icon, desc))

print()
print("  Overall: %d/%d sub-tests passed" % (total_pass, total_tests))
if total_pass == total_tests:
    print("  All state representation checks PASSED.")
else:
    print("  %d sub-tests failed -- see output above." % (total_tests - total_pass))

print()
print("  Plot saved -> " + _save_path)
print()
print("  State fields ready for downstream use:")
print("    state.root_pos / root_quat / root_euler / root_rot_mat")
print("    state.joint_pos / joint_vel")
print("    state.foot_pos_rel / foot_pos_abs / foot_pos_world")
print("    state.foot_vel_world")
print("    state.j_foot  (12x12 block Jacobian)")
print("    state.contacts / foot_force")
print("    get_mpc_state_vector(state)  -> 13-element MPC x")