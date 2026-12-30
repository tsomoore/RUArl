"""Tests for CPU headless MuJoCo tabletop physics."""

from __future__ import annotations

import math

import pytest

mujoco = pytest.importorskip("mujoco")

from scottyrl.envs.tabletop_physics import (
    ACTION_STEPS,
    CONTACT_RADIUS_MM,
    DEFAULT_BUDGET_STEPS,
    LANDING_TOLERANCE_MM,
    TIMESTEP,
    WORKSPACE_LIMIT_MM,
    World,
)


def test_contract_bounds_and_model_cache_isolation():
    assert CONTACT_RADIUS_MM <= 20
    assert LANDING_TOLERANCE_MM <= 15
    assert DEFAULT_BUDGET_STEPS == 4 * ACTION_STEPS

    w1 = World()
    w2 = World()
    assert w1._model is w2._model
    assert w1._data is not w2._data

    w1.reset(-120, 40)
    w2.reset(-90, -30)
    assert w1.xy == (-120, 40)
    assert w2.xy == (-90, -30)
    assert w1.steps == w2.steps == 0
    assert w1.settled and w2.settled
    assert not w1.holding and not w2.holding

    with pytest.raises(ValueError):
        w1.reset(WORKSPACE_LIMIT_MM + 1, 0)
    with pytest.raises(ValueError):
        w1.pick(0, -WORKSPACE_LIMIT_MM - 1)
    with pytest.raises(ValueError):
        w1.place(WORKSPACE_LIMIT_MM + 10, 0)


def test_pick_contact_radius_miss_and_same_duration_place():
    w = World()
    w.reset(-110, 25)
    # Miss outside contact radius
    w.pick(-110 - 45, 25)
    assert not w.holding
    assert w.settled
    assert w.xy == (-110, 25)
    miss_steps = w.steps
    assert miss_steps == ACTION_STEPS

    # Just outside contact radius also misses
    w.pick(-110 + CONTACT_RADIUS_MM + 3, 25)
    assert not w.holding
    assert w.steps == 2 * ACTION_STEPS

    # Off-center pickup within contact radius succeeds
    w.pick(-110 + CONTACT_RADIUS_MM - 2, 25)
    assert w.holding
    assert not w.settled
    pick_steps = w.steps - 2 * ACTION_STEPS
    assert pick_steps == ACTION_STEPS

    # Place takes exact same duration and lands within tolerance
    w.place(120, -35)
    assert not w.holding
    assert w.settled
    place_steps = w.steps - 3 * ACTION_STEPS
    assert place_steps == pick_steps == ACTION_STEPS
    assert math.dist(w.xy, (120, -35)) <= LANDING_TOLERANCE_MM
    assert w.steps == pytest.approx(round(w._data.time / TIMESTEP))


def test_push_causes_miss_and_drop_slips_before_x90():
    w = World()
    w.reset(-100, -20)
    w.push(55, 10)
    assert not w.holding
    assert w.settled
    assert math.dist(w.xy, (-45, -10)) <= 3

    # Stale coordinate pickup misses after push
    w.pick(-100, -20)
    assert not w.holding

    # Pick at updated location, then drop from lift
    for start_x, start_y in [(-150, -65), (-80, 65), (80, 20), (120, -40), (200, 0)]:
        w.reset(start_x, start_y)
        w.pick(start_x, start_y)
        assert w.holding
        lifted_xy = w.xy
        w.drop()
        assert not w.holding
        assert w.settled
        disp = math.dist(w.xy, lifted_xy)
        assert disp >= 35.0
        assert w.xy[0] < 90

    # Drop from a low/zero lift also settles displaced >= 35 mm before x=90
    w.reset(-100, 0)
    w.drop()
    assert not w.holding and w.settled
    assert math.dist(w.xy, (-100, 0)) >= 35.0
    assert w.xy[0] < 90


def test_held_restore_exact_fork_isolation_and_reproducible_replay():
    w = World()
    w.reset(-130, 15)
    w.pick(-125, 15)
    assert w.holding and not w.settled

    held_snap = w.snapshot()
    assert len(held_snap) == mujoco.mj_stateSize(w._model, int(mujoco.mjtState.mjSTATE_INTEGRATION))

    fork_a = World()
    fork_b = World()
    fork_a.restore(held_snap)
    fork_b.restore(held_snap)

    assert fork_a.holding and fork_b.holding
    assert not fork_a.settled and not fork_b.settled
    assert fork_a.xy == fork_b.xy == w.xy
    assert fork_a.steps == fork_b.steps == w.steps

    # Mutate fork_a differently without affecting fork_b
    fork_a.drop()
    assert not fork_a.holding and fork_a.settled
    assert fork_b.holding and not fork_b.settled
    assert fork_b.snapshot() == held_snap

    # Advance original w and restored fork_b identically: bit-exact held continuation
    w.place(120, 45)
    fork_b.place(120, 45)
    assert w.snapshot() == fork_b.snapshot()
    assert w.xy == fork_b.xy
    assert w.steps == fork_b.steps
    assert math.dist(w.xy, (120, 45)) <= LANDING_TOLERANCE_MM
