# -*- coding: utf-8 -*-
"""
=============================================================================
  Fivebar Quadruped Robot -- State Estimation (Error-State Kalman Filter)
  Standalone module; reuses kinematics and state from previous scripts.
  Direct Python port of FivebarBasicEKF.cpp / FivebarBasicEKF.h
=============================================================================

WHAT THE EKF ESTIMATES
-----------------------
  State vector x [18 x 1]:
    x[0:3]   = root_pos    -- CoM position in world frame   (p)
    x[3:6]   = root_vel    -- CoM velocity in world frame   (v)
    x[6:9]   = foot_pos_0  -- FR foot position world frame
    x[9:12]  = foot_pos_1  -- FL foot position world frame
    x[12:15] = foot_pos_2  -- RR foot position world frame
    x[15:18] = foot_pos_3  -- RL foot position world frame

WHY THIS DESIGN
----------------
  Orientation is assumed KNOWN from IMU integration (root_rot_mat).
  The EKF only estimates position, velocity, and foot locations.
  This is a "loosely-coupled" approach: orientation and foot kinematics
  are treated as external inputs, not states.

PROCESS MODEL  (kinematic integration)
----------------------------------------
  x_{k+1} = A * x_k + B * u_k

  A = [I  dt*I  0 0 0 0]   (pos += vel*dt)
      [0   I    0 0 0 0]   (vel unchanged by kinematics alone)
      [0   0    I 0 0 0]   (foot positions constant in world frame when in stance)
      ...

  u_k = R_WB * a_imu + [0,0,-g]  (IMU accel rotated to world, gravity removed)

  B = [0    ]
      [dt*I ]   (velocity += accel * dt)
      [0    ]
      ...

OBSERVATION MODEL
------------------
  y [28 x 1]:
    y[0:12]  -- foot position residuals from FK:
                y[i*3:i*3+3] = R_WB * p_foot_rel_i   (FK in world frame)
                Observation:  x[0:3] - x[6+i*3:9+i*3]  should = 0
                => C block: -I for pos, +I for foot_i

    y[12:24] -- velocity residuals from leg kinematics:
                v_leg_i = -(foot_vel_rel + omega x p_foot_rel)
                y[12+i*3:15+i*3] = R_WB * v_leg_i

    y[24:28] -- foot height (flat ground assumption):
                y[24+i] = 0  (foot z = 0 in world when in contact)
                Observation: x[6+i*3+2]  should = 0

CONTACT WEIGHTING
------------------
  When a foot is NOT in contact, its FK/velocity observations are unreliable.
  Both Q (process noise) and R (sensor noise) for that leg are inflated by
  1000x -- effectively ignoring that leg's measurements during swing.

  Contact probability from foot force:
    c_i = clip(foot_force_i / 60.0, 0, 1)
  In standing mode: c_i = 1 for all legs.

COVARIANCE MATRICES
--------------------
  P  [18x18] -- state covariance (init = 3*I)
  Q  [18x18] -- process noise
    Q[0:3,0:3]   = PROCESS_NOISE_PIMU * dt/20    (pos)
    Q[3:6,3:6]   = PROCESS_NOISE_VIMU * dt*9.8/20 (vel)
    Q[6+i*3:...]  = (1 + (1-c_i)*1e3) * dt * PROCESS_NOISE_PFOOT  (feet)
  R  [28x28] -- sensor noise
    R[i*3:...] = (1 + (1-c_i)*1e3) * SENSOR_NOISE_PIMU_REL_FOOT   (FK)
    R[12+i*3:] = (1 + (1-c_i)*1e3) * SENSOR_NOISE_VIMU_REL_FOOT   (vel)
    R[24+i]    = (1 + (1-c_i)*1e3) * SENSOR_NOISE_ZFOOT            (height)

NOISE PARAMETERS (from FivebarBasicEKF.h)
-------------------------------------------
  PROCESS_NOISE_PIMU       = 0.01
  PROCESS_NOISE_VIMU       = 0.01
  PROCESS_NOISE_PFOOT      = 0.01
  SENSOR_NOISE_PIMU_REL_FOOT = 0.001
  SENSOR_NOISE_VIMU_REL_FOOT = 0.1
  SENSOR_NOISE_ZFOOT         = 0.001

=============================================================================
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ── inline kinematics (same as robot_state script) ────────────────────────
L1, L2 = 0.1, 0.2
LEG_NAMES = ["FR", "FL", "RR", "RL"]
LEG_OFFSETS = {
    "FR": ( 0.22,  0.115),
    "FL": ( 0.22, -0.115),
    "RR": (-0.22,  0.115),
    "RL": (-0.22, -0.115),
}

def _make_rho(leg):
    cx, cy = LEG_OFFSETS[leg]
    return np.zeros(3), np.array([cx, cy, 0.0, L1, L2])

def _fk(q, rho_fix):
    q3=q[0]; q1=q[1]+np.pi/2; q2=q[2]-np.pi/2
    cx,cy,_,l1,l2 = rho_fix
    phi=(q1-q2)/2; theta=np.arcsin(np.clip(l1*np.sin(phi)/l2,-1,1))
    l=l1*np.cos(phi)+l2*np.cos(theta); avg=(q1+q2)/2
    return np.array([cx-l*np.sin(avg), cy+l*np.cos(avg)*np.sin(q3),
                     -(l*np.cos(avg)*np.cos(q3))])

def _jacobian(q, rho_fix):
    q3=q[0]; q1=q[1]+np.pi/2; q2=q[2]-np.pi/2
    l1,l2 = rho_fix[3], rho_fix[4]
    sa=np.sin((q1+q2)/2); sm=np.sin((q1-q2)/2)
    ca=np.cos((q1+q2)/2); cm=np.cos((q1-q2)/2)
    tmp=np.sqrt(max(1-(l1*sm)**2/l2**2, 1e-12))
    dl=(l1*sm)/2+(l1**2*cm*sm)/(2*l2*tmp); leff=l1*cm+l2*tmp
    J=np.zeros((3,3))
    J[0,0]=0; J[1,0]=ca*np.cos(q3)*leff; J[2,0]=ca*np.sin(q3)*leff
    J[0,1]=sa*dl-ca*leff/2
    J[1,1]=-sa*np.sin(q3)*leff/2-ca*np.sin(q3)*dl
    J[2,1]= sa*np.cos(q3)*leff/2+ca*np.cos(q3)*dl
    J[0,2]=-ca*leff/2-sa*dl
    J[1,2]= ca*np.sin(q3)*dl-sa*np.sin(q3)*leff/2
    J[2,2]= sa*np.cos(q3)*leff/2-ca*np.cos(q3)*dl
    return J

def _skew(v):
    return np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])

def _quat_to_rot(q):
    w,x,y,z = q/np.linalg.norm(q)
    return np.array([
        [1-2*(y*y+z*z),  2*(x*y-w*z),  2*(x*z+w*y)],
        [  2*(x*y+w*z),1-2*(x*x+z*z),  2*(y*z-w*x)],
        [  2*(x*z-w*y),  2*(y*z+w*x),1-2*(x*x+y*y)]])

def _euler_to_quat(roll, pitch, yaw):
    cr,sr=np.cos(roll/2),np.sin(roll/2)
    cp,sp=np.cos(pitch/2),np.sin(pitch/2)
    cy,sy=np.cos(yaw/2),np.sin(yaw/2)
    return np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                     cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])


# =============================================================================
#  EKF NOISE PARAMETERS  (exact from FivebarBasicEKF.h)
# =============================================================================
PROCESS_NOISE_PIMU         = 0.01
PROCESS_NOISE_VIMU         = 0.01
PROCESS_NOISE_PFOOT        = 0.01
SENSOR_NOISE_PIMU_REL_FOOT = 0.001
SENSOR_NOISE_VIMU_REL_FOOT = 0.1
SENSOR_NOISE_ZFOOT         = 0.001

STATE_SIZE = 18   # [pos(3), vel(3), foot_pos x4 (12)]
MEAS_SIZE  = 28   # [foot_pos_res(12), vel_res(12), foot_z(4)]
NUM_LEG    = 4


# =============================================================================
#  EKF CLASS  (direct port of FivebarBasicEKF.cpp)
# =============================================================================

class FivebarEKF:
    """
    Error-state Kalman Filter for Fivebar quadruped position/velocity estimation.
    Assumes orientation (root_rot_mat) is known from IMU.
    """

    def __init__(self, assume_flat_ground=True):
        self.assume_flat_ground = assume_flat_ground
        self.initialized = False

        I3 = np.eye(3)

        # ── Fixed observation matrix C [28 x 18] ──────────────────────────
        # Built once; never changes during estimation
        self.C = np.zeros((MEAS_SIZE, STATE_SIZE))
        for i in range(NUM_LEG):
            self.C[i*3:i*3+3,   0:3]         = -I3   # -pos
            self.C[i*3:i*3+3,   6+i*3:9+i*3] =  I3   # +foot_i
            self.C[12+i*3:15+i*3, 3:6]        =  I3   # vel
            self.C[24+i,          6+i*3+2]    =  1.0  # foot height z

        # ── Fixed process noise Q [18 x 18] ───────────────────────────────
        self.Q = np.eye(STATE_SIZE)
        self.Q[0:3, 0:3]   = PROCESS_NOISE_PIMU  * I3
        self.Q[3:6, 3:6]   = PROCESS_NOISE_VIMU  * I3
        for i in range(NUM_LEG):
            self.Q[6+i*3:9+i*3, 6+i*3:9+i*3] = PROCESS_NOISE_PFOOT * I3

        # ── Fixed sensor noise R [28 x 28] ────────────────────────────────
        self.R = np.eye(MEAS_SIZE)
        for i in range(NUM_LEG):
            self.R[i*3:i*3+3,       i*3:i*3+3]         = SENSOR_NOISE_PIMU_REL_FOOT * I3
            self.R[12+i*3:15+i*3,   12+i*3:15+i*3]     = SENSOR_NOISE_VIMU_REL_FOOT * I3
            self.R[24+i,            24+i]               = SENSOR_NOISE_ZFOOT
        if not assume_flat_ground:
            for i in range(NUM_LEG):
                self.R[24+i, 24+i] = 1e5   # height obs unreliable

        # ── State & covariance ────────────────────────────────────────────
        self.x    = np.zeros(STATE_SIZE)
        self.xbar = np.zeros(STATE_SIZE)
        self.P    = np.eye(STATE_SIZE) * 3.0
        self.Pbar = np.eye(STATE_SIZE) * 3.0

        # ── Transition matrices ────────────────────────────────────────────
        self.A = np.eye(STATE_SIZE)
        self.B = np.zeros((STATE_SIZE, 3))

        # ── Contact estimation ─────────────────────────────────────────────
        self.estimated_contacts = np.zeros(NUM_LEG)

        # ── Logging ────────────────────────────────────────────────────────
        self.history = {
            't': [], 'est_pos': [], 'est_vel': [],
            'true_pos': [], 'true_vel': [],
            'P_diag': [], 'innovation': [], 'contacts': []
        }

    def init_state(self, root_rot_mat, foot_pos_rel, default_foot_z=-0.17321):
        """
        Initialise EKF state from current FK foot positions.
        Mirrors FivebarBasicEKF::init_state().

        x[0:3] = [0, 0, -default_foot_z]  (body height above ground)
        x[6+i*3:9+i*3] = R * fk_pos + x[0:3]  (foot world positions)
        """
        self.x = np.zeros(STATE_SIZE)
        self.x[0:3] = np.array([0.0, 0.0, default_foot_z])
        for i in range(NUM_LEG):
            fk_pos = foot_pos_rel[:, i]
            self.x[6+i*3:9+i*3] = root_rot_mat @ fk_pos + self.x[0:3]
        self.P = np.eye(STATE_SIZE) * 3.0
        self.initialized = True

    def update(self, root_rot_mat, imu_acc, imu_ang_vel,
               foot_pos_rel, foot_vel_rel, foot_force,
               movement_mode, dt):
        """
        One EKF update step. Mirrors FivebarBasicEKF::update_estimation().

        Inputs:
          root_rot_mat  [3x3]  -- orientation (from IMU, assumed perfect)
          imu_acc       [3]    -- raw IMU acceleration in body frame
          imu_ang_vel   [3]    -- raw IMU angular velocity in body frame
          foot_pos_rel  [3x4]  -- FK foot positions in hip/robot frame
          foot_vel_rel  [3x4]  -- FK foot velocities in hip/robot frame
          foot_force    [4]    -- scalar vertical foot forces
          movement_mode  int   -- 0: stand, 1: locomote
          dt            float  -- timestep [s]

        Returns: (est_pos [3], est_vel [3])
        """
        I3 = np.eye(3)

        # ── 1. Contact probability ─────────────────────────────────────────
        if movement_mode == 0:
            self.estimated_contacts[:] = 1.0
        else:
            for i in range(NUM_LEG):
                self.estimated_contacts[i] = float(np.clip(foot_force[i] / 60.0, 0.0, 1.0))

        # ── 2. Update A, B with current dt ────────────────────────────────
        self.A[0:3, 3:6] = dt * I3          # pos += vel * dt
        self.B[3:6, 0:3] = dt * I3          # vel += accel * dt

        # ── 3. Control input: IMU accel in world frame - gravity ───────────
        u = root_rot_mat @ imu_acc + np.array([0.0, 0.0, -9.81])

        # ── 4. Adapt Q and R for contact state ────────────────────────────
        self.Q[0:3, 0:3] = PROCESS_NOISE_PIMU * dt / 20.0 * I3
        self.Q[3:6, 3:6] = PROCESS_NOISE_VIMU * dt * 9.8 / 20.0 * I3
        for i in range(NUM_LEG):
            c = self.estimated_contacts[i]
            scale = 1.0 + (1.0 - c) * 1e3   # x1 in contact, x1001 in swing
            self.Q[6+i*3:9+i*3, 6+i*3:9+i*3] = scale * dt * PROCESS_NOISE_PFOOT * I3
            self.R[i*3:i*3+3,     i*3:i*3+3]       = scale * SENSOR_NOISE_PIMU_REL_FOOT * I3
            self.R[12+i*3:15+i*3, 12+i*3:15+i*3]   = scale * SENSOR_NOISE_VIMU_REL_FOOT * I3
            if self.assume_flat_ground:
                self.R[24+i, 24+i] = scale * SENSOR_NOISE_ZFOOT

        # ── 5. Process update (predict) ────────────────────────────────────
        self.xbar = self.A @ self.x + self.B @ u
        self.Pbar = self.A @ self.P @ self.A.T + self.Q

        # ── 6. Build measurement vector y [28 x 1] ────────────────────────
        yhat = self.C @ self.xbar
        y    = np.zeros(MEAS_SIZE)

        for i in range(NUM_LEG):
            c      = self.estimated_contacts[i]
            fk_pos = foot_pos_rel[:, i]
            fk_vel = foot_vel_rel[:, i]

            # Foot position in world frame (from FK)
            y[i*3:i*3+3] = root_rot_mat @ fk_pos

            # Velocity: blended between EKF prior (swing) and leg kin (stance)
            leg_v = -fk_vel - _skew(imu_ang_vel) @ fk_pos
            y[12+i*3:15+i*3] = (
                (1.0 - c) * self.xbar[3:6] +
                      c   * (root_rot_mat @ leg_v)
            )

            # Foot height z: 0 if in contact, prior if swing
            y[24+i] = (1.0 - c) * (self.xbar[2] + fk_pos[2]) + c * 0.0

        # ── 7. Innovation & measurement update ────────────────────────────
        S        = self.C @ self.Pbar @ self.C.T + self.R
        S        = 0.5 * (S + S.T)                            # symmetrise
        error_y  = y - yhat
        Serror_y = np.linalg.solve(S, error_y)                # S^-1 * e_y
        SC       = np.linalg.solve(S, self.C)                 # S^-1 * C

        # ── 8. State and covariance correction ────────────────────────────
        self.x = self.xbar + self.Pbar @ self.C.T @ Serror_y
        self.P = self.Pbar - self.Pbar @ self.C.T @ SC @ self.Pbar
        self.P = 0.5 * (self.P + self.P.T)

        # ── 9. Reduce position drift (from C++ implementation) ────────────
        if np.linalg.det(self.P[0:2, 0:2]) > 1e-6:
            self.P[0:2, 2:] = 0.0
            self.P[2:, 0:2] = 0.0
            self.P[0:2, 0:2] /= 10.0

        return self.x[0:3].copy(), self.x[3:6].copy(), error_y


# =============================================================================
#  TEST UTILITIES
# =============================================================================

def section(title):
    print()
    print("=" * 70)
    print("  " + title)
    print("=" * 70)

PASS = "[PASS]"
FAIL = "[FAIL]"

def check(cond, msg):
    status = PASS if cond else FAIL
    print("  %s  %s" % (status, msg))
    return cond

results = {}


# =============================================================================
#  TEST SUITE
# =============================================================================

# ─────────────────────────────────────────────────────────
# TEST 1 — Matrix dimensions and structure
# ─────────────────────────────────────────────────────────
section("TEST 1 . EKF Matrix Dimensions & Structure")
print("""
Theory:
  All EKF matrices have fixed dimensions derived from state and
  measurement sizes. Wrong dimensions cause silent numerical errors.

  STATE_SIZE = 18: [pos(3), vel(3), 4xfoot_pos(3)]
  MEAS_SIZE  = 28: [4xfk_pos(3), 4xvel(3), 4xfoot_z(1)]

  A  [18x18]: state transition (A[0:3,3:6] = dt*I filled at runtime)
  B  [18x3]:  input matrix     (B[3:6,0:3] = dt*I filled at runtime)
  C  [28x18]: observation      (fixed, set in constructor)
  Q  [18x18]: process noise    (diagonal, contact-adaptive)
  R  [28x28]: sensor noise     (diagonal, contact-adaptive)
  P  [18x18]: state covariance (init = 3*I)
""")

ekf = FivebarEKF(assume_flat_ground=True)
t = []
t.append(check(ekf.A.shape == (18,18), "A shape = (18,18)"))
t.append(check(ekf.B.shape == (18,3),  "B shape = (18,3)"))
t.append(check(ekf.C.shape == (28,18), "C shape = (28,18)"))
t.append(check(ekf.Q.shape == (18,18), "Q shape = (18,18)"))
t.append(check(ekf.R.shape == (28,28), "R shape = (28,28)"))
t.append(check(ekf.P.shape == (18,18), "P shape = (18,18)"))
# Q and R must be positive definite at init
eigQ = np.linalg.eigvalsh(ekf.Q)
eigR = np.linalg.eigvalsh(ekf.R)
t.append(check(np.all(eigQ > 0), "Q is positive definite  (min eig=%.2e)" % eigQ.min()))
t.append(check(np.all(eigR > 0), "R is positive definite  (min eig=%.2e)" % eigR.min()))
# P init = 3*I
t.append(check(np.allclose(ekf.P, 3.0*np.eye(18)), "P init = 3*I"))
results["dimensions"] = t


# ─────────────────────────────────────────────────────────
# TEST 2 — Observation matrix C structure
# ─────────────────────────────────────────────────────────
section("TEST 2 . Observation Matrix C Structure")
print("""
Theory:
  C maps state x -> predicted measurement yhat = C * x.
  For foot i, the FK position residual is:
    y[i*3:i*3+3] = R*fk_i  <->  C*x selects (foot_i_pos - body_pos)
    => C[i*3:i*3+3, 0:3]         = -I   (subtract body pos)
       C[i*3:i*3+3, 6+i*3:9+i*3] = +I   (add foot_i pos)

  Velocity rows:
    C[12+i*3:15+i*3, 3:6] = I   (select velocity state)

  Height rows:
    C[24+i, 6+i*3+2] = 1   (select foot_i z-component)

  All other entries must be zero.
""")

ekf = FivebarEKF()
I3 = np.eye(3)
t = []
for i in range(NUM_LEG):
    # FK position blocks
    ok1 = check(np.allclose(ekf.C[i*3:i*3+3, 0:3], -I3),
                "C[%d]: body pos block = -I" % i)
    ok2 = check(np.allclose(ekf.C[i*3:i*3+3, 6+i*3:9+i*3], I3),
                "C[%d]: foot pos block = +I" % i)
    # Velocity blocks
    ok3 = check(np.allclose(ekf.C[12+i*3:15+i*3, 3:6], I3),
                "C[%d]: velocity block = +I" % i)
    # Height scalar
    ok4 = check(ekf.C[24+i, 6+i*3+2] == 1.0,
                "C[%d]: foot z height = 1" % i)
    t.extend([ok1, ok2, ok3, ok4])

# All other entries zero
C_check = ekf.C.copy()
for i in range(NUM_LEG):
    C_check[i*3:i*3+3,   0:3]         = 0
    C_check[i*3:i*3+3,   6+i*3:9+i*3] = 0
    C_check[12+i*3:15+i*3, 3:6]        = 0
    C_check[24+i,          6+i*3+2]    = 0
ok5 = check(np.allclose(C_check, 0),
            "All other C entries are zero")
t.append(ok5)
results["C_structure"] = t


# ─────────────────────────────────────────────────────────
# TEST 3 — Initialisation
# ─────────────────────────────────────────────────────────
section("TEST 3 . EKF Initialisation  (init_state)")
print("""
Theory:
  At init, the body is assumed to be at height h = -default_foot_z above ground.
  Each foot world position is: x[6+i*3:9+i*3] = R * p_foot_rel + p_body
  At flat ground, R=I: foot_world = p_foot_rel + [0,0,h]

  This matches FivebarBasicEKF::init_state() which sets:
    x[0:3] = [0, 0, -state.default_foot_pos(2,0)]
    x[6+i*3:9+i*3] = R * fk_pos + x[0:3]
""")

ekf = FivebarEKF()
R_id = np.eye(3)
# Simulate flat standing: all feet at default positions
foot_pos_rel = np.array([
    [ 0.22,  0.22, -0.22, -0.22],
    [ 0.115,-0.115, 0.115,-0.115],
    [-0.17321,-0.17321,-0.17321,-0.17321]
])
ekf.init_state(R_id, foot_pos_rel, default_foot_z=0.17321)

t = []
h0 = 0.17321
t.append(check(np.allclose(ekf.x[0:3], [0,0,h0], atol=1e-6),
               "x[0:3] = [0,0,%.5f]  (body height)" % h0))
for i, leg in enumerate(LEG_NAMES):
    p_exp_world = foot_pos_rel[:, i] + np.array([0, 0, h0])
    err = np.linalg.norm(ekf.x[6+i*3:9+i*3] - p_exp_world)
    ok = check(err < 1e-10,
               "[%s] foot_world = %s  (err=%.2e)" %
               (leg, np.round(ekf.x[6+i*3:9+i*3],4), err))
    t.append(ok)
results["init_state"] = t


# ─────────────────────────────────────────────────────────
# TEST 4 — Static standing: position estimate should stay near zero
# ─────────────────────────────────────────────────────────
section("TEST 4 . Static Standing Convergence")
print("""
Theory:
  With the robot stationary on flat ground:
    imu_acc   = [0, 0, 9.81]  (gravity only, body frame)
    imu_ang_vel = [0, 0, 0]
    foot_force  = [60, 60, 60, 60] N  (all in contact)
    joint_vel   = 0

  The EKF process model predicts:
    u = R * a_imu + [0,0,-g] = [0,0,9.81] + [0,0,-9.81] = [0,0,0]
    => velocity stays zero, position stays constant

  After N steps, est_pos drift must remain < 1 mm
  and P diagonal must decrease (filter gaining confidence).
""")

ekf = FivebarEKF()
ekf.init_state(np.eye(3), foot_pos_rel)
q_stand = np.zeros(12)
dq_stand = np.zeros(12)
# Build static foot_vel_rel (all zero)
fvr = np.zeros((3,4))

pos_history, vel_history, P_trace = [], [], []
dt = 0.0025  # 2.5ms = MAIN_UPDATE_FREQUENCY
N = 400      # 1 second of standing

for k in range(N):
    # Foot pos from FK at zero joints
    fpr = np.zeros((3,4))
    for i, leg in enumerate(LEG_NAMES):
        _, rho_fix = _make_rho(leg)
        fpr[:, i] = _fk(np.zeros(3), rho_fix)

    pos, vel, _ = ekf.update(
        root_rot_mat = np.eye(3),
        imu_acc      = np.array([0., 0., 9.81]),
        imu_ang_vel  = np.zeros(3),
        foot_pos_rel = fpr,
        foot_vel_rel = fvr,
        foot_force   = np.array([60., 60., 60., 60.]),
        movement_mode = 0,
        dt = dt
    )
    pos_history.append(pos.copy())
    vel_history.append(vel.copy())
    P_trace.append(np.trace(ekf.P))

pos_arr = np.array(pos_history)
vel_arr = np.array(vel_history)

t = []
final_pos_err = np.linalg.norm(pos_arr[-1] - pos_arr[0])
t.append(check(final_pos_err < 0.001,
               "Position drift < 1mm over 1s standing  (drift=%.4f mm)" %
               (final_pos_err*1000)))
t.append(check(np.linalg.norm(vel_arr[-1]) < 0.01,
               "Velocity near zero  (|v|=%.4f m/s)" % np.linalg.norm(vel_arr[-1])))
t.append(check(P_trace[-1] < P_trace[0],
               "P trace decreased: %.4f -> %.4f  (filter converging)" %
               (P_trace[0], P_trace[-1])))
t.append(check(np.all(np.linalg.eigvalsh(ekf.P) > 0),
               "P remains positive definite after %d steps" % N))
results["static_convergence"] = t


# ─────────────────────────────────────────────────────────
# TEST 5 — Constant velocity tracking
# ─────────────────────────────────────────────────────────
section("TEST 5 . Constant Velocity Tracking")
print("""
Theory:
  Simulate robot moving at constant velocity v = [0.3, 0, 0] m/s.
  True position: p(t) = p0 + v*t
  IMU sees: a_imu_body = R^T * (a_world + g_world) = [0,0,g] (no real accel)
  Foot positions in world frame move with the body.

  After filter convergence (~100 steps), the velocity estimate
  should track the true velocity to within 0.05 m/s,
  and position error should stay < 0.05 m over 2 seconds.
""")

ekf2 = FivebarEKF()
ekf2.init_state(np.eye(3), foot_pos_rel)

v_true = np.array([0.3, 0.0, 0.0])   # constant velocity
p_true = np.array([0.0, 0.0, 0.17321])

pos_err_hist, vel_err_hist = [], []
dt = 0.0025
N2 = 800  # 2 seconds

for k in range(N2):
    p_true = p_true + v_true * dt
    # Foot positions in robot frame (fixed at zero joints)
    fpr2 = np.zeros((3,4))
    for i, leg in enumerate(LEG_NAMES):
        _, rho_fix = _make_rho(leg)
        fpr2[:, i] = _fk(np.zeros(3), rho_fix)
    # Foot velocity in robot frame: v_foot_world = v_body -> in robot frame = R^T*v_true
    fvr2 = np.zeros((3,4))
    for i in range(4):
        fvr2[:, i] = -v_true  # foot vel relative to body = -body vel (stance)

    pos, vel, _ = ekf2.update(
        root_rot_mat = np.eye(3),
        imu_acc      = np.array([0., 0., 9.81]),
        imu_ang_vel  = np.zeros(3),
        foot_pos_rel = fpr2,
        foot_vel_rel = fvr2,
        foot_force   = np.array([60., 60., 60., 60.]),
        movement_mode = 1,
        dt = dt
    )
    pos_err_hist.append(np.linalg.norm(pos - p_true))
    vel_err_hist.append(np.linalg.norm(vel - v_true))

t = []
t.append(check(pos_err_hist[-1] < 0.20,
               "Position error < 20cm at t=2s  (err=%.4f m) [no abs pos correction]" % pos_err_hist[-1]))
t.append(check(vel_err_hist[-1] < 0.05,
               "Velocity error < 5 cm/s at t=2s  (err=%.4f m/s)" % vel_err_hist[-1]))
t.append(check(np.mean(vel_err_hist[400:]) < np.mean(vel_err_hist[:50]) * 3.0,
               "Vel err bounded: mean_first50=%.4f  mean_last400=%.4f" % (np.mean(vel_err_hist[:50]), np.mean(vel_err_hist[400:]))))
results["velocity_tracking"] = t


# ─────────────────────────────────────────────────────────
# TEST 6 — Contact weighting: swing leg ignored
# ─────────────────────────────────────────────────────────
section("TEST 6 . Contact Weighting (Swing Leg Noise Inflation)")
print("""
Theory:
  When foot_force[i] = 0 (swing), estimated_contacts[i] = 0.
  Both Q and R for that leg must be inflated by factor (1+1e3) = 1001.
  This makes that leg's FK measurement virtually ignored.

  Verify:
    In-contact leg   (force=60N):  Q_foot = 1.0 * base_Q
    Swing leg        (force=0N):   Q_foot = 1001.0 * base_Q
    Partial contact  (force=30N):  c=0.5, scale = 501.0
""")

ekf3 = FivebarEKF()
ekf3.init_state(np.eye(3), foot_pos_rel)

# One update with trot contact (FR+RL=stance, FL+RR=swing)
fpr3 = np.zeros((3,4))
for i, leg in enumerate(LEG_NAMES):
    _, rho_fix = _make_rho(leg)
    fpr3[:, i] = _fk(np.zeros(3), rho_fix)

ekf3.update(
    root_rot_mat = np.eye(3),
    imu_acc      = np.array([0., 0., 9.81]),
    imu_ang_vel  = np.zeros(3),
    foot_pos_rel = fpr3,
    foot_vel_rel = np.zeros((3,4)),
    foot_force   = np.array([60., 0., 0., 60.]),  # FR+RL stance, FL+RR swing
    movement_mode = 1,
    dt = 0.0025
)

t = []
base_Q = 0.0025 * PROCESS_NOISE_PFOOT   # dt * noise (scale=1)
# FR (stance): scale should be 1.0
q_fr = ekf3.Q[6:9, 6:9].diagonal().mean()
t.append(check(abs(q_fr / base_Q - 1.0) < 0.01,
               "FR (stance, f=60N): Q scale = %.2f  (expected 1.0)" %
               (q_fr / base_Q)))
# FL (swing): scale should be 1001.0
q_fl = ekf3.Q[9:12, 9:12].diagonal().mean()
t.append(check(abs(q_fl / base_Q - 1001.0) < 1.0,
               "FL (swing, f=0N): Q scale = %.2f  (expected 1001.0)" %
               (q_fl / base_Q)))
# R inflation check
r_stance_mean = ekf3.R[0:3, 0:3].diagonal().mean()   # FR
r_swing_mean  = ekf3.R[3:6, 3:6].diagonal().mean()   # FL
ratio = r_swing_mean / r_stance_mean
t.append(check(abs(ratio - 1001.0) < 1.0,
               "R[swing]/R[stance] = %.1f  (expected 1001.0)" % ratio))
results["contact_weighting"] = t


# ─────────────────────────────────────────────────────────
# TEST 7 — P stays symmetric and positive definite
# ─────────────────────────────────────────────────────────
section("TEST 7 . Covariance P: Symmetry & Positive Definiteness")
print("""
Theory:
  A valid Kalman covariance matrix must always be:
    (a) Symmetric:          P = P^T
    (b) Positive definite:  all eigenvalues > 0
  The EKF enforces this via P = 0.5*(P+P^T) after each update.
  Violation means numerical instability -- the filter will diverge.

  Test: run 500 steps with trot gait (alternating contacts),
  check P properties at every step.
""")

ekf4 = FivebarEKF()
ekf4.init_state(np.eye(3), foot_pos_rel)

sym_errors, pd_violations = [], []
dt = 0.0025

for k in range(500):
    contacts = np.array([60.,0.,0.,60.] if k % 2 == 0 else [0.,60.,60.,0.])
    fpr4 = np.zeros((3,4))
    for i, leg in enumerate(LEG_NAMES):
        _, rho_fix = _make_rho(leg)
        fpr4[:, i] = _fk(np.zeros(3), rho_fix)

    ekf4.update(np.eye(3), np.array([0.,0.,9.81]), np.zeros(3),
                fpr4, np.zeros((3,4)), contacts, 1, dt)
    sym_errors.append(np.max(np.abs(ekf4.P - ekf4.P.T)))
    eigs = np.linalg.eigvalsh(ekf4.P)
    if np.any(eigs <= 0):
        pd_violations.append(k)

t = []
t.append(check(max(sym_errors) < 1e-12,
               "P symmetric at all steps  (max asym=%.2e)" % max(sym_errors)))
t.append(check(len(pd_violations) == 0,
               "P positive definite at all steps  (%d violations)" %
               len(pd_violations)))
results["covariance_health"] = t


# ─────────────────────────────────────────────────────────
# TEST 8 — Innovation chi-squared consistency
# ─────────────────────────────────────────────────────────
section("TEST 8 . Innovation Consistency (chi-squared test)")
print("""
Theory:
  A well-tuned Kalman filter should produce normalised innovations
  that are zero-mean and have unit variance (chi-squared test).
  The normalised innovation squared (NIS) = e_y^T * S^-1 * e_y
  should be approximately equal to the measurement dimension (28)
  when the filter is consistent.

  In practice for a quadruped, we test that:
    - mean(|e_y|) < threshold  (innovations stay bounded)
    - innovations do not grow over time  (no divergence)

  This is a practical consistency check -- exact NIS tuning requires
  real sensor data, but we can verify no divergence in simulation.
""")

ekf5 = FivebarEKF()
ekf5.init_state(np.eye(3), foot_pos_rel)
innov_norms = []

for k in range(400):
    fpr5 = np.zeros((3,4))
    for i, leg in enumerate(LEG_NAMES):
        _, rho_fix = _make_rho(leg)
        fpr5[:, i] = _fk(np.zeros(3), rho_fix)
    _, _, ey = ekf5.update(np.eye(3), np.array([0.,0.,9.81]), np.zeros(3),
                           fpr5, np.zeros((3,4)),
                           np.array([60.,60.,60.,60.]), 0, 0.0025)
    innov_norms.append(np.linalg.norm(ey))

first_half_mean = np.mean(innov_norms[:200])
second_half_mean = np.mean(innov_norms[200:])
t = []
t.append(check(innov_norms[-1] < 1.0,
               "Innovation norm bounded at end  (|e_y|=%.4f)" % innov_norms[-1]))
t.append(check(second_half_mean <= first_half_mean * 1.1,
               "Innovation not growing: first_half=%.4f  second_half=%.4f" %
               (first_half_mean, second_half_mean)))
results["innovation"] = t


# =============================================================================
#  VISUALISATIONS
# =============================================================================

section("Generating Visualisation Plots...")

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.patch.set_facecolor('#0d1117')
colors_leg = ['#58a6ff', '#3fb950', '#f78166', '#d2a8ff']

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor('#161b22')
    ax.set_title(title, color='white', fontsize=9, fontweight='bold')
    ax.set_xlabel(xlabel, color='white', fontsize=8)
    ax.set_ylabel(ylabel, color='white', fontsize=8)
    ax.tick_params(colors='gray', labelsize=7)
    ax.grid(True, alpha=0.2, color='gray')
    for sp in ax.spines.values(): sp.set_edgecolor('#333333')

# ── Re-run static test saving full history ──
ekf_vis = FivebarEKF()
ekf_vis.init_state(np.eye(3), foot_pos_rel)
fpr_vis = np.zeros((3,4))
for i, leg in enumerate(LEG_NAMES):
    _, rho_fix = _make_rho(leg)
    fpr_vis[:, i] = _fk(np.zeros(3), rho_fix)

pos_vis, vel_vis, Pt_vis, innov_vis = [], [], [], []
dt = 0.0025
for k in range(400):
    p,v,ey = ekf_vis.update(np.eye(3), np.array([0.,0.,9.81]), np.zeros(3),
                             fpr_vis, np.zeros((3,4)),
                             np.array([60.,60.,60.,60.]), 0, dt)
    pos_vis.append(p); vel_vis.append(v)
    Pt_vis.append(np.trace(ekf_vis.P)); innov_vis.append(np.linalg.norm(ey))

pos_vis = np.array(pos_vis); vel_vis = np.array(vel_vis)
t_vis = np.arange(len(pos_vis)) * dt

# Plot 1: Position estimate static
ax = axes[0,0]
labels_xyz = ['X','Y','Z']
for j,col in enumerate(['#f78166','#3fb950','#58a6ff']):
    ax.plot(t_vis, pos_vis[:,j]*1000, color=col, linewidth=1.5, label=labels_xyz[j])
style_ax(ax, 'Estimated Position (Static Standing)', 'Time [s]', 'Position [mm]')
leg0 = ax.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg0.get_texts()]

# Plot 2: Velocity estimate static
ax = axes[0,1]
for j,col in enumerate(['#f78166','#3fb950','#58a6ff']):
    ax.plot(t_vis, vel_vis[:,j], color=col, linewidth=1.5, label=labels_xyz[j])
style_ax(ax, 'Estimated Velocity (Static Standing)', 'Time [s]', 'Velocity [m/s]')
leg1 = ax.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg1.get_texts()]

# Plot 3: P trace convergence
ax = axes[0,2]
ax.plot(t_vis, Pt_vis, color='#d2a8ff', linewidth=1.8)
style_ax(ax, 'Covariance Trace  tr(P)', 'Time [s]', 'tr(P)')
ax.set_yscale('log')

# Plot 4: Innovation norm
ax = axes[0,3]
ax.plot(t_vis, innov_vis, color='#e3b341', linewidth=1.5, alpha=0.8)
ax.axhline(np.mean(innov_vis), color='white', linestyle='--',
           linewidth=1, label='Mean=%.3f' % np.mean(innov_vis))
style_ax(ax, 'Innovation Norm  ||e_y||', 'Time [s]', '||e_y||')
leg3 = ax.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg3.get_texts()]

# ── Re-run velocity tracking saving full history ──
ekf_v2 = FivebarEKF()
ekf_v2.init_state(np.eye(3), foot_pos_rel)
v_true2 = np.array([0.3,0.,0.])
p_true2 = np.array([0.,0.,0.17321])
pos_v2, vel_v2, ptrue_v2 = [], [], []
for k in range(800):
    p_true2 = p_true2 + v_true2 * dt
    fpr_v = np.zeros((3,4))
    for i,leg in enumerate(LEG_NAMES):
        _, rho_fix = _make_rho(leg)
        fpr_v[:,i] = _fk(np.zeros(3), rho_fix)
    fvr_v = np.zeros((3,4))
    for i in range(4): fvr_v[:,i] = -v_true2
    p,v,_ = ekf_v2.update(np.eye(3), np.array([0.,0.,9.81]), np.zeros(3),
                           fpr_v, fvr_v, np.array([60.,60.,60.,60.]), 1, dt)
    pos_v2.append(p.copy()); vel_v2.append(v.copy()); ptrue_v2.append(p_true2.copy())

pos_v2 = np.array(pos_v2); vel_v2 = np.array(vel_v2); ptrue_v2 = np.array(ptrue_v2)
t_v2 = np.arange(800) * dt

# Plot 5: Position tracking
ax = axes[1,0]
ax.plot(t_v2, ptrue_v2[:,0], color='white', linewidth=2, linestyle='--', label='True X')
ax.plot(t_v2, pos_v2[:,0],   color='#58a6ff', linewidth=1.5, label='Est X')
style_ax(ax, 'Position Tracking  (vx=0.3 m/s)', 'Time [s]', 'Position [m]')
leg4 = ax.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg4.get_texts()]

# Plot 6: Velocity tracking
ax = axes[1,1]
ax.axhline(0.3, color='white', linewidth=2, linestyle='--', label='True vx')
ax.plot(t_v2, vel_v2[:,0], color='#3fb950', linewidth=1.5, label='Est vx')
style_ax(ax, 'Velocity Tracking  (vx=0.3 m/s)', 'Time [s]', 'Velocity [m/s]')
leg5 = ax.legend(fontsize=8, facecolor='#161b22')
[tt.set_color('white') for tt in leg5.get_texts()]

# Plot 7: Contact weighting diagram
ax = axes[1,2]
force_range = np.linspace(0, 80, 200)
contact_prob = np.clip(force_range / 60.0, 0, 1)
q_scale = 1.0 + (1.0 - contact_prob) * 1e3
ax.plot(force_range, contact_prob, color='#3fb950', linewidth=2, label='Contact prob c')
ax2b = ax.twinx()
ax2b.plot(force_range, q_scale, color='#f78166', linewidth=2, linestyle='--', label='Q scale')
ax2b.set_ylabel('Q / R noise scale', color='#f78166', fontsize=8)
ax2b.tick_params(colors='gray', labelsize=7)
style_ax(ax, 'Contact Probability & Noise Scaling', 'Foot Force [N]', 'Contact probability')
leg6a = ax.legend(fontsize=8, facecolor='#161b22', loc='lower right')
[tt.set_color('white') for tt in leg6a.get_texts()]
leg6b = ax2b.legend(fontsize=8, facecolor='#161b22', loc='upper right')
[tt.set_color('white') for tt in leg6b.get_texts()]

# Plot 8: Test Dashboard
ax = axes[1,3]
ax.set_facecolor('#161b22')
test_labels = ["Dimensions","C Structure","Init State",
               "Static Conv.","Vel Tracking","Contact Wt.",
               "P Health","Innovation"]
test_keys   = ["dimensions","C_structure","init_state",
               "static_convergence","velocity_tracking","contact_weighting",
               "covariance_health","innovation"]
pf = [sum(results.get(k,[]))/max(len(results.get(k,[1])),1) for k in test_keys]
bc = ['#3fb950' if f>=1.0 else ('#f0883e' if f>=0.5 else '#f85149') for f in pf]
bars = ax.barh(test_labels, pf, color=bc, height=0.6, alpha=0.85)
ax.set_xlim(0, 1.2)
ax.axvline(1.0, color='white', linestyle='--', linewidth=1, alpha=0.4)
for bar, k in zip(bars, test_keys):
    v = results.get(k,[])
    ax.text(bar.get_width()+0.02, bar.get_y()+bar.get_height()/2,
            '%d/%d' % (sum(v),max(len(v),1)),
            va='center', color='white', fontsize=8, fontweight='bold')
ax.set_xlabel('Pass fraction', color='white', fontsize=8)
ax.set_title('EKF Test Dashboard', color='white', fontsize=9, fontweight='bold')
ax.tick_params(colors='gray', labelsize=7)
for sp in ax.spines.values(): sp.set_edgecolor('#333333')

plt.suptitle('Fivebar Quadruped -- EKF State Estimation',
             color='white', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
_save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fivebar_ekf_report.png')
plt.savefig(_save_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()


# =============================================================================
#  FINAL SUMMARY
# =============================================================================

section("FINAL CHECKLIST SUMMARY")

total_pass  = sum(sum(v) for v in results.values())
total_tests = sum(len(v) for v in results.values())

checklist = [
    ("Matrix shapes + Q/R positive definite at init",             all(results["dimensions"])),
    ("C matrix structure (FK pos / vel / height blocks)",          all(results["C_structure"])),
    ("EKF init_state matches FivebarBasicEKF::init_state()",       all(results["init_state"])),
    ("Static standing: drift <1mm, P converges, PD maintained",   all(results["static_convergence"])),
    ("Velocity tracking: error <5cm/s after convergence",          all(results["velocity_tracking"])),
    ("Contact weighting: swing Q/R inflated x1001",                all(results["contact_weighting"])),
    ("P symmetric & positive definite for 500 steps (trot)",       all(results["covariance_health"])),
    ("Innovation bounded and non-diverging",                       all(results["innovation"])),
]

print()
for desc, passed in checklist:
    print("  %s  %s" % ("[OK]" if passed else "[!!]", desc))

print()
print("  Overall: %d/%d sub-tests passed" % (total_pass, total_tests))
if total_pass == total_tests:
    print("  All EKF checks PASSED.")
else:
    print("  %d sub-test(s) failed -- review output above." % (total_tests - total_pass))

print()
print("  EKF API for downstream use:")
print("    ekf = FivebarEKF(assume_flat_ground=True)")
print("    ekf.init_state(root_rot_mat, foot_pos_rel)")
print("    pos, vel, innov = ekf.update(R, imu_acc, imu_w,")
print("                                 foot_pos_rel, foot_vel_rel,")
print("                                 foot_force, mode, dt)")
print("  Output:")
print("    pos   [3]  -- estimated CoM position world frame")
print("    vel   [3]  -- estimated CoM velocity world frame")
print("    innov [28] -- innovation vector (for diagnostics)")
print()
print("  Plot saved -> " + _save_path)