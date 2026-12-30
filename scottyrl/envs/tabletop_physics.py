"""Headless CPU MuJoCo physics for the tabletop suction-pick-and-place task."""

from __future__ import annotations

import math
from functools import lru_cache

import mujoco
import numpy as np

TIMESTEP = 0.002
WORKSPACE_LIMIT_MM = 250
CONTACT_RADIUS_MM = 18
LANDING_TOLERANCE_MM = 15
ACTION_STEPS = 200
SENSOR_STEPS = 40
DEFAULT_BUDGET_CALLS = 4
DEFAULT_BUDGET_STEPS = ACTION_STEPS * DEFAULT_BUDGET_CALLS

_GRAVITY = 9.81
_FRICTION_SLIDE = 0.6
_BLOCK_HALF_SIZE = 0.02
_GRIPPER_HALF_HEIGHT = 0.01
_WELD_REL_Z = -(_BLOCK_HALF_SIZE + _GRIPPER_HALF_HEIGHT)
_LIFT_Z = 0.18
_PICK_Z = _BLOCK_HALF_SIZE - _WELD_REL_Z
_PLACE_Z = _PICK_Z + 0.002
_CONTACT_RADIUS_M = CONTACT_RADIUS_MM / 1000.0
_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)

@lru_cache(maxsize=2)
def _compiled_model(pair: bool) -> mujoco.MjModel:
    names = ("red", "blue") if pair else ("red",)
    bodies = "".join(f"""
    <body name="{name}" pos="0 0 {_BLOCK_HALF_SIZE}">
      <freejoint/>
      <geom type="box" size="{_BLOCK_HALF_SIZE} {_BLOCK_HALF_SIZE} {_BLOCK_HALF_SIZE}" mass="0.1"/>
    </body>""" for name in names)
    welds = "".join(f"""
    <weld body1="gripper" body2="{name}" relpose="0 0 {_WELD_REL_Z} 1 0 0 0"
          active="false" solref="0.006 1" solimp="0.95 0.99 0.001"/>""" for name in names)
    return mujoco.MjModel.from_xml_string(f"""
<mujoco model="tabletop">
  <size nuserdata="{int(pair)}"/>
  <option timestep="{TIMESTEP}" gravity="0 0 -{_GRAVITY}" integrator="implicitfast" cone="elliptic"/>
  <default>
    <geom condim="3" friction="{_FRICTION_SLIDE} 0.005 0.0001" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.1" pos="0 0 0"/>
    {bodies}
    <body name="gripper" mocap="true" pos="0 0 {_LIFT_Z}">
      <geom name="gripper_geom" type="cylinder" size="0.012 {_GRIPPER_HALF_HEIGHT}" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <equality>{welds}</equality>
</mujoco>
""")


def _validate_workspace_xy(x: int, y: int) -> tuple[float, float]:
    if abs(x) > WORKSPACE_LIMIT_MM or abs(y) > WORKSPACE_LIMIT_MM:
        raise ValueError(
            f"Coordinates ({x}, {y}) mm outside workspace [-{WORKSPACE_LIMIT_MM}, {WORKSPACE_LIMIT_MM}]"
        )
    return x / 1000.0, y / 1000.0


class World:
    """Independent headless MuJoCo tabletop simulation with idealized top-down suction."""

    def __init__(self, state: list[float] | None = None, *, pair: bool = False) -> None:
        self._model = _compiled_model(pair)
        self._data = mujoco.MjData(self._model)
        gripper_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self._mocap_id = int(self._model.body_mocapid[gripper_id])
        self._state_size = mujoco.mj_stateSize(self._model, _STATE_SPEC)
        if state is not None:
            self.restore(state)

    @property
    def active(self) -> int:
        # User data travels in mjSTATE_INTEGRATION, including between grasps.
        return int(self._data.userdata[0]) if self._model.nuserdata else 0

    @active.setter
    def active(self, index: int) -> None:
        if not self._model.nuserdata or not 0 <= index < self._model.neq or self.holding:
            raise ValueError("Cannot switch to that block")
        self._data.userdata[0] = index

    def _step(self, count: int) -> None:
        mujoco.mj_step(self._model, self._data, nstep=count)

    def sense(self) -> None:
        """A measurement consumes simulation time even when visibility is poor."""
        self._step(SENSOR_STEPS)

    def _position(self, index: int) -> np.ndarray:
        return self._data.qpos[7 * index:7 * index + 3]

    def _move_mocap(self, target: tuple[float, float, float], steps: int) -> None:
        start = self._data.mocap_pos[self._mocap_id].copy()
        goal = np.asarray(target, dtype=np.float64)
        delta = goal - start
        for i in range(1, steps + 1):
            self._data.mocap_pos[self._mocap_id] = start + delta * (i / steps)
            mujoco.mj_step(self._model, self._data)

    def _settle(self, min_steps: int, max_steps: int = 500) -> None:
        self._step(min_steps)
        for _ in range(max_steps - min_steps):
            if self.settled:
                break
            mujoco.mj_step(self._model, self._data)

    def reset(self, x: int, y: int, *, second: tuple[int, int] | None = None) -> None:
        """Place the block at (x, y) mm and settle it under gravity."""
        xm, ym = _validate_workspace_xy(x, y)
        if (second is not None) != (self._model.neq == 2):
            raise ValueError("A paired world requires two initial block positions")
        mujoco.mj_resetData(self._model, self._data)
        self._position(0)[:] = (xm, ym, _BLOCK_HALF_SIZE + 0.002)
        if second is not None:
            self._position(1)[:] = (*_validate_workspace_xy(*second), _BLOCK_HALF_SIZE + 0.002)
        self._data.mocap_pos[self._mocap_id] = [xm, ym, _LIFT_Z]
        self._data.mocap_quat[self._mocap_id] = [1.0, 0.0, 0.0, 0.0]
        self._data.eq_active[self.active] = 0
        mujoco.mj_forward(self._model, self._data)
        self._settle(min_steps=50, max_steps=200)
        self._data.time = 0.0
        mujoco.mj_forward(self._model, self._data)

    def pick(self, x: int, y: int) -> None:
        """Attempt a top-down suction pickup at (x, y) mm over fixed ACTION_STEPS."""
        tx, ty = _validate_workspace_xy(x, y)
        if self.holding:
            self._step(ACTION_STEPS)
            return
        self._move_mocap((tx, ty, _LIFT_Z), 40)
        self._move_mocap((tx, ty, _PICK_Z), 40)
        bx, by, bz = self._position(self.active)
        if math.hypot(bx - tx, by - ty) <= _CONTACT_RADIUS_M and abs(bz - _BLOCK_HALF_SIZE) <= 0.010:
            self._data.eq_active[self.active] = 1
        self._move_mocap((tx, ty, _LIFT_Z), 50)
        self._step(70)

    def place(self, x: int, y: int) -> None:
        """Carry to (x, y) mm, release suction, and settle over fixed ACTION_STEPS."""
        tx, ty = _validate_workspace_xy(x, y)
        cur_z = float(self._data.mocap_pos[self._mocap_id][2])
        self._move_mocap((tx, ty, cur_z), 70)
        self._move_mocap((tx, ty, _PLACE_Z), 40)
        self._data.eq_active[self.active] = 0
        self._move_mocap((tx, ty, _LIFT_Z), 40)
        self._step(50)

    def push(self, dx: int, dy: int) -> None:
        """Slide the resting block on the table by approximately (dx, dy) mm."""
        if self.holding:
            raise RuntimeError("Cannot push block while held")
        if dx == 0 and dy == 0:
            return
        dx_m, dy_m = dx / 1000.0, dy / 1000.0
        dist = math.hypot(dx_m, dy_m)
        speed = math.sqrt(2.0 * _FRICTION_SLIDE * _GRAVITY * dist)
        velocity = self._data.qvel[6 * self.active:6 * self.active + 6]
        velocity[:] = 0.0
        velocity[:2] = (speed * dx_m / dist, speed * dy_m / dist)
        self._settle(min_steps=20, max_steps=500)

    def drop(self) -> None:
        """Release from current lift with lateral slip so the block settles displaced (>=35 mm) before x=90."""
        self._data.eq_active[self.active] = 0
        x_m, y_m, z_m = self._position(self.active)
        x_mm, y_mm = x_m * 1000.0, y_m * 1000.0
        if x_mm <= 35.0:
            target_dx_mm = 52.0
        else:
            target_dx_mm = -max(54.0, (x_mm - 45.0) * 1.15)
        target_dy_mm = -12.0 if y_mm > 0.0 else 12.0

        lift_h = max(0.0, z_m - _BLOCK_HALF_SIZE)
        d_slip = math.hypot(target_dx_mm, target_dy_mm) / 1000.0
        if lift_h > 0.0:
            d_slip *= 1.08
        mu_g = _FRICTION_SLIDE * _GRAVITY
        t_fall = math.sqrt(2.0 * lift_h / _GRAVITY)
        speed = mu_g * (math.sqrt(t_fall * t_fall + 2.0 * d_slip / mu_g) - t_fall)
        norm = math.hypot(target_dx_mm, target_dy_mm)

        velocity = self._data.qvel[6 * self.active:6 * self.active + 6]
        velocity[:] = 0.0
        velocity[:2] = (speed * target_dx_mm / norm, speed * target_dy_mm / norm)
        self._settle(min_steps=30, max_steps=500)

    def snapshot(self) -> list[float]:
        """Return complete mjSTATE_INTEGRATION state vector including grasp state."""
        buf = np.empty(self._state_size, dtype=np.float64)
        mujoco.mj_getState(self._model, self._data, buf, _STATE_SPEC)
        return buf.tolist()

    def restore(self, state: list[float]) -> None:
        """Restore complete mjSTATE_INTEGRATION state vector exactly."""
        if len(state) != self._state_size:
            raise ValueError(f"Expected state length {self._state_size}, got {len(state)}")
        arr = np.asarray(state, dtype=np.float64)
        mujoco.mj_setState(self._model, self._data, arr, _STATE_SPEC)

    @property
    def xy(self) -> tuple[int, int]:
        return self.block_xy(self.active)

    def block_xy(self, index: int) -> tuple[int, int]:
        x, y, _ = self._position(index)
        return round(float(x) * 1000), round(float(y) * 1000)

    @property
    def holding(self) -> bool:
        return bool(self._data.eq_active[self.active])

    @property
    def settled(self) -> bool:
        if self.holding:
            return False
        z_ok = bool(np.all(np.abs(self._data.qpos[2::7] - _BLOCK_HALF_SIZE) <= 0.002))
        velocities = self._data.qvel.reshape(-1, 6)
        lin_ok = float(np.max(np.abs(velocities[:, :3]))) <= 0.002
        ang_ok = float(np.max(np.abs(velocities[:, 3:]))) <= 0.02
        return z_ok and lin_ok and ang_ok

    @property
    def steps(self) -> int:
        return int(round(float(self._data.time) / float(self._model.opt.timestep)))
