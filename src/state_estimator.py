"""Stage 5: 6-state Kalman Filter with +/-pi angle unwrapping & occlusion prediction."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.parallax_kinematics import VehicleMeasurement, wrap_angle_pi


@dataclass(slots=True)
class VehicleState:
    """Filtered vehicle state estimate ready for NMPC consumption (SI units)."""

    timestamp_s: float
    dt_s: float
    tag_id: int
    x_m: float
    y_m: float
    yaw_rad: float
    v_mps: float
    omega_radps: float
    vx_mps: float
    vy_mps: float
    tracking_valid: bool
    occluded: bool


class VehicleKalmanFilter:
    """6-state linear Kalman Filter with angle-unwrapped innovation.

    State vector:
        s = [x, y, vx, vy, yaw, omega]^T   (SI units: m, m, m/s, m/s, rad, rad/s)
    Measurement vector:
        z = [x_m, y_m, yaw_rad]^T
    """

    def __init__(
        self,
        tag_id: int,
        max_occlusion_s: float = 0.20,
        default_dt_s: float = 1.0 / 30.0,
        min_dt_s: float = 0.001,
        max_dt_s: float = 0.25,
        accel_xy_mps2: float = 2.5,
        accel_yaw_radps2: float = 4.0,
        meas_std_x_m: float = 0.005,
        meas_std_y_m: float = 0.005,
        meas_std_yaw_rad: float = 0.02,
        initial_cov_diag: Sequence[float] = (0.05, 0.05, 1.0, 1.0, 0.1, 1.0),
        max_jump_m: float = 0.35,
    ) -> None:
        self.tag_id = int(tag_id)
        self.max_occlusion_s = float(max_occlusion_s)
        self.default_dt_s = float(default_dt_s)
        self.min_dt_s = float(min_dt_s)
        self.max_dt_s = float(max_dt_s)
        self.max_jump_m = float(max_jump_m)

        self.q_xy_var = float(accel_xy_mps2) ** 2
        self.q_yaw_var = float(accel_yaw_radps2) ** 2

        self.R = np.diag(
            [
                float(meas_std_x_m) ** 2,
                float(meas_std_y_m) ** 2,
                float(meas_std_yaw_rad) ** 2,
            ]
        ).astype(np.float64)

        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        self._I6 = np.eye(6, dtype=np.float64)
        self._init_cov_diag = np.asarray(initial_cov_diag, dtype=np.float64).reshape(6)

        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.diag(self._init_cov_diag)
        self.initialized = False
        self.last_predict_t: Optional[float] = None
        self.last_meas_t: Optional[float] = None

    def _build_F(self, dt: float) -> np.ndarray:
        F = np.eye(6, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        F[4, 5] = dt
        return F

    def _build_Q(self, dt: float) -> np.ndarray:
        """Continuous white-noise acceleration process covariance Q(dt)."""
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2

        q_pos = 0.25 * dt4 * self.q_xy_var
        q_pv = 0.5 * dt3 * self.q_xy_var
        q_vel = dt2 * self.q_xy_var

        q_yaw = 0.25 * dt4 * self.q_yaw_var
        q_yo = 0.5 * dt3 * self.q_yaw_var
        q_om = dt2 * self.q_yaw_var

        Q = np.zeros((6, 6), dtype=np.float64)
        # x, vx block
        Q[0, 0] = q_pos
        Q[0, 2] = q_pv
        Q[2, 0] = q_pv
        Q[2, 2] = q_vel
        # y, vy block
        Q[1, 1] = q_pos
        Q[1, 3] = q_pv
        Q[3, 1] = q_pv
        Q[3, 3] = q_vel
        # yaw, omega block
        Q[4, 4] = q_yaw
        Q[4, 5] = q_yo
        Q[5, 4] = q_yo
        Q[5, 5] = q_om
        return Q

    def initialize(self, measurement: VehicleMeasurement, timestamp_s: float) -> None:
        """Initialize filter state from first measurement."""
        self.x = np.array(
            [
                measurement.x_m,
                measurement.y_m,
                0.0,
                0.0,
                wrap_angle_pi(measurement.yaw_rad),
                0.0,
            ],
            dtype=np.float64,
        )
        self.P = np.diag(self._init_cov_diag)
        self.initialized = True
        self.last_predict_t = timestamp_s
        self.last_meas_t = timestamp_s

    def predict(self, timestamp_s: float) -> float:
        """Run Kalman Filter prediction step to timestamp_s and return dt_s."""
        if not self.initialized:
            return 0.0

        raw_dt = (
            timestamp_s - self.last_predict_t
            if self.last_predict_t is not None
            else self.default_dt_s
        )
        dt = float(np.clip(raw_dt, self.min_dt_s, self.max_dt_s))

        F = self._build_F(dt)
        Q = self._build_Q(dt)

        self.x = F @ self.x
        self.x[4] = wrap_angle_pi(float(self.x[4]))
        self.P = F @ self.P @ F.T + Q
        self.last_predict_t = timestamp_s
        return dt

    def update(self, measurement: VehicleMeasurement, timestamp_s: float) -> bool:
        """Run Kalman Filter measurement update with +/-pi yaw unwrapping & glare outlier jump gate."""
        if not self.initialized:
            self.initialize(measurement, timestamp_s)
            return True

        z = np.array(
            [measurement.x_m, measurement.y_m, wrap_angle_pi(measurement.yaw_rad)],
            dtype=np.float64,
        )
        pred_z = self.H @ self.x

        # Reject impossible single-frame glare glitch jumps while recently locked
        if (
            self.max_jump_m > 0.0
            and self.last_meas_t is not None
            and (timestamp_s - self.last_meas_t) <= max(0.5, self.max_occlusion_s)
        ):
            jump_m = float(math.hypot(z[0] - pred_z[0], z[1] - pred_z[1]))
            if jump_m > self.max_jump_m:
                return False

        # Unwrap yaw innovation to prevent +/-pi discontinuity jumps
        innov = z - pred_z
        innov[2] = float(
            np.arctan2(
                np.sin(z[2] - pred_z[2]),
                np.cos(z[2] - pred_z[2]),
            )
        )

        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ innov
        self.x[4] = wrap_angle_pi(float(self.x[4]))

        # Joseph stabilized covariance update
        I_KH = self._I6 - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.last_meas_t = timestamp_s
        return True

    def get_state(self, timestamp_s: float, dt_s: float, occluded: bool) -> VehicleState:
        """Build VehicleState snapshot including longitudinal velocity and validity flag."""
        x_m, y_m, vx_mps, vy_mps, yaw_rad, omega_radps = [float(v) for v in self.x]
        v_mps = vx_mps * math.cos(yaw_rad) + vy_mps * math.sin(yaw_rad)

        if self.last_meas_t is None:
            tracking_valid = False
        else:
            occlusion_age = timestamp_s - self.last_meas_t
            tracking_valid = occlusion_age <= self.max_occlusion_s

        return VehicleState(
            timestamp_s=timestamp_s,
            dt_s=dt_s,
            tag_id=self.tag_id,
            x_m=x_m,
            y_m=y_m,
            yaw_rad=yaw_rad,
            v_mps=v_mps,
            omega_radps=omega_radps,
            vx_mps=vx_mps,
            vy_mps=vy_mps,
            tracking_valid=tracking_valid,
            occluded=occluded,
        )


class MultiVehicleStateEstimator:
    """Manages independent 6-state Kalman Filters for each tracked AprilTag ID."""

    def __init__(self, kf_config: dict) -> None:
        self._kf_config = kf_config
        self._filters: Dict[int, VehicleKalmanFilter] = {}

    def _create_filter(self, tag_id: int) -> VehicleKalmanFilter:
        pn = self._kf_config.get("process_noise", {})
        mn = self._kf_config.get("measurement_noise", {})
        return VehicleKalmanFilter(
            tag_id=tag_id,
            max_occlusion_s=float(self._kf_config.get("max_occlusion_s", 0.20)),
            default_dt_s=float(self._kf_config.get("default_dt_s", 1.0 / 30.0)),
            min_dt_s=float(self._kf_config.get("min_dt_s", 0.001)),
            max_dt_s=float(self._kf_config.get("max_dt_s", 0.25)),
            accel_xy_mps2=float(pn.get("accel_xy_mps2", 2.5)),
            accel_yaw_radps2=float(pn.get("accel_yaw_radps2", 4.0)),
            meas_std_x_m=float(mn.get("pos_x_m", 0.005)),
            meas_std_y_m=float(mn.get("pos_y_m", 0.005)),
            meas_std_yaw_rad=float(mn.get("yaw_rad", 0.02)),
            initial_cov_diag=self._kf_config.get(
                "initial_covariance_diag", (0.05, 0.05, 1.0, 1.0, 0.1, 1.0)
            ),
            max_jump_m=float(self._kf_config.get("max_jump_m", 0.35)),
        )

    def step(
        self,
        timestamp_s: float,
        measurements: Iterable[VehicleMeasurement],
    ) -> List[VehicleState]:
        """Advance all active trackers to timestamp_s, updating detected tags and predicting occluded ones."""
        meas_by_id: Dict[int, VehicleMeasurement] = {
            m.tag_id: m for m in measurements
        }

        # Ensure filters exist for any newly observed tags
        for tag_id in meas_by_id:
            if tag_id not in self._filters:
                self._filters[tag_id] = self._create_filter(tag_id)

        states: List[VehicleState] = []
        for tag_id, kf in self._filters.items():
            meas = meas_by_id.get(tag_id)
            if not kf.initialized:
                if meas is not None:
                    kf.initialize(meas, timestamp_s)
                    states.append(kf.get_state(timestamp_s, dt_s=0.0, occluded=False))
                continue

            dt_s = kf.predict(timestamp_s)
            if meas is not None:
                accepted = kf.update(meas, timestamp_s)
                states.append(kf.get_state(timestamp_s, dt_s=dt_s, occluded=not accepted))
            else:
                states.append(kf.get_state(timestamp_s, dt_s=dt_s, occluded=True))

        return states
