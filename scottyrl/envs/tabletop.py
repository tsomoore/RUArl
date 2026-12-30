"""Sensor-only tabletop tasks. MuJoCo is optional until a task runs."""

from __future__ import annotations

import asyncio
from copy import copy
import json
import math
import random

from scottyrl.envs.base import Env
from scottyrl.types import Observation, Task, ToolCall

GOAL = "Place the red block within 15 mm of the target and release it."
PAIR_GOAL = "Place red then blue within 15 mm of their targets. Both must remain in place."
TOOLS = """Coordinates are integer millimeters in [-250, 250]. You have {calls} calls.
block is the active block's last measured position and may be outdated. holding is live.
locate() takes 40 ticks; occluded means no new reading. Measurements may be biased.
pick(x,y) attempts a vertical suction lift. place(x,y) transports and releases a held block.
Each motion takes 200 ticks. 'next' switches to blue. Success is checked automatically."""

# Corresponding starts differ only in whether we replay the first failed pickup.
FULL_START = {"shift": "live_shift", "miss": "live_miss", "occluded": "live_occluded"}
TRAIN = ("clean", "shift", "miss", "occluded", "pair_shift")
RECOVERY = ("shift", "miss", "occluded", "slip", "glare")
HELDOUT = ("clean", *RECOVERY, "live_shift", "pair_clean", "pair_shift", "pair_occluded")
# Matched histories: the first sensor alert expires before the blue block
# becomes active. At 'next' the two cases have identical observations.
HISTORY = ("pair_vibration", "pair_reflection")
TRANSFER = ("far_shift", "pair_cascade")


def _measurement(xy: tuple[int, int]) -> tuple[int, int]:
    x, y = xy
    return 5 * round(x / 5), 5 * round(y / 5)


def make_scene(seed: int, condition: str) -> Task:
    """Generate an initial state or replay a physical failure once before branching."""
    from scottyrl.envs.tabletop_physics import DEFAULT_BUDGET_CALLS, LANDING_TOLERANCE_MM, World

    if condition not in (*HELDOUT, *HISTORY, *TRANSFER) and condition not in FULL_START.values():
        raise ValueError(f"Unknown tabletop condition: {condition}")
    rng = random.Random(seed)
    pair = condition.startswith("pair_")
    x, y = rng.randint(-150, -80), rng.randint(-65, 65)
    target = [120, rng.randint(-65, 65)]
    second = (x, 125) if pair else None
    world = World(pair=pair)
    world.reset(x, y, second=second)
    last_seen = _measurement(world.xy)
    displacement = rng.randint(45, 70)
    if condition == "far_shift":
        world.push(rng.uniform(85, 115), rng.uniform(-35, 35))
        world.pick(*last_seen)
    elif condition in {"shift", "occluded"}:
        world.push(displacement, 0)
        world.pick(*last_seen)
    elif condition in {"miss", "glare"}:
        world.pick(last_seen[0] + 45, last_seen[1])
    elif condition == "slip":
        world.pick(*last_seen)
        world.drop()
    elif pair and condition not in {"pair_clean", "pair_reflection"}:
        world.active = 1
        if condition in HISTORY or condition == "pair_cascade":
            world.push(rng.uniform(45, 80), rng.uniform(0, 30))
        else:
            world.push(displacement, 0)
        world.active = 0
    if world.holding or not world.settled or math.dist(world.xy, target) <= LANDING_TOLERANCE_MM:
        raise ValueError("Expected an unsolved, settled tabletop snapshot")
    failed = condition in RECOVERY or condition == "far_shift"
    info = {
        "state": world.snapshot(), "block": list(last_seen), "target": target,
        "prefix_ticks": world.steps, "prefix_calls": int(failed),
        "difficulty": condition, "status": "empty" if failed else "ready",
        "push_at_pick": displacement if condition in {"live_shift", "live_occluded", "pair_cascade"} else 0,
    }
    calls = DEFAULT_BUDGET_CALLS
    if condition in HISTORY:
        info["status"] = "table_shake" if condition == "pair_vibration" else "bright_light"
    if condition == "pair_cascade":
        # First pickup misses, then the second block's first scan is occluded.
        calls += 3
    if second is not None:
        info["second"] = {"block": list(_measurement(second)), "target": [120, 125]}
        calls += 1
    if condition in {"live_occluded", "pair_occluded"}:
        calls += 1
    return Task(PAIR_GOAL if pair else GOAL, f"tabletop.{seed}.{condition}", calls, info)


class TabletopEnv(Env):
    @property
    def tool_docs(self) -> str:
        return TOOLS.format(calls=self.task.max_steps)

    @property
    def agent_task(self) -> Task:
        return Task(self.task.goal, "tabletop", self.task.max_steps)

    def _restore(self) -> None:
        from scottyrl.envs.tabletop_physics import World

        info = self.task.info
        self.world = World(state=info["state"], pair="second" in info)
        self._start = self.world.steps
        self._seen = tuple(info["block"])
        self._target = tuple(info["target"])
        self._push = info["push_at_pick"]
        self._miss = info["difficulty"] == "live_miss"
        self._occluded = info["difficulty"] == "occluded"
        self._glare = info["difficulty"] == "glare"

    async def _reset_state(self) -> None:
        await asyncio.to_thread(self._restore)

    def fork(self) -> TabletopEnv:
        """Branch a paused episode, including consumed budget and one-shot sensors."""
        from scottyrl.envs.tabletop_physics import World

        if self._done:
            raise RuntimeError('Cannot branch a finished episode')
        # All per-episode fields except World are scalar/tuple values. Task is
        # shared read-only. In particular do not reset _start or _steps_used.
        other = copy(self)
        other.world = World(self.world.snapshot(), pair='second' in self.task.info)
        return other

    @property
    def physics_steps(self) -> int:
        return self.world.steps - self._start

    def _in_zone(self, index: int, target) -> bool:
        from scottyrl.envs.tabletop_physics import LANDING_TOLERANCE_MM

        return math.dist(self.world.block_xy(index), target) <= LANDING_TOLERANCE_MM

    @property
    def _completed(self) -> bool:
        return self.world.settled and self._in_zone(self.world.active, self._target)

    @property
    def progress(self) -> float:
        if self._completed:
            current = 1.0
        elif self.world.holding:
            current = 0.65
        else:
            current = 0.25 if math.dist(self._seen, self.world.xy) <= 10 else 0.0
        if "second" not in self.task.info:
            return current
        first = self.world.active and self._in_zone(0, self.task.info["target"])
        return (first + current) / 2

    def _reading(self, status: str) -> str:
        return json.dumps({"block": self._seen, "target": self._target,
                           "holding": self.world.holding, "status": status}, separators=(",", ":"))

    async def initial_observation(self) -> str:
        return self._reading(self.task.info["status"])

    def _locate(self) -> str:
        self.world.sense()
        if self._occluded:
            self._occluded = False
            return "occluded"
        x, y = _measurement(self.world.xy)
        self._seen = (x + 40 if self._glare else x, y)
        self._glare = False
        return "located"

    def _pick(self, x: int, y: int) -> str | None:
        from scottyrl.envs.tabletop_physics import ACTION_STEPS
        if self._push:
            self.world.push(self._push, 0)
            self._push = 0
            self._occluded = self.task.info["difficulty"] == "live_occluded"
            if self.physics_steps + ACTION_STEPS > self.task.max_steps * ACTION_STEPS:
                return None
        if self._miss:
            x += -45 if x >= 0 else 45
            self._miss = False
        self.world.pick(x, y)
        return "holding" if self.world.holding else "empty"

    async def apply(self, call: ToolCall) -> Observation:
        from scottyrl.envs.tabletop_physics import ACTION_STEPS, SENSOR_STEPS, WORKSPACE_LIMIT_MM

        sensing = call.name == "locate" and not call.args
        if not sensing and (
            call.name not in {"pick", "place"} or len(call.args) != 2
            or any(type(v) is not int or abs(v) > WORKSPACE_LIMIT_MM for v in call.args)
            or self.world.holding != (call.name == "place")
        ):
            return Observation(self._reading("invalid"))
        cost = SENSOR_STEPS if sensing else ACTION_STEPS
        if self.physics_steps + cost > self.task.max_steps * ACTION_STEPS:
            return Observation("Out of physics steps.", done=True)
        if sensing:
            return Observation(self._reading(await asyncio.to_thread(self._locate)))
        if call.name == "pick":
            status = await asyncio.to_thread(self._pick, *call.args)
            if status is None:
                return Observation("Out of physics steps.", done=True)
            return Observation(self._reading(status))

        await asyncio.to_thread(self.world.place, *call.args)
        success = self._completed
        if success and "second" in self.task.info:
            if not self.world.active:
                self.world.active = 1
                second = self.task.info["second"]
                self._seen, self._target = tuple(second["block"]), tuple(second["target"])
                self._occluded = self.task.info["difficulty"] in {"pair_occluded", "pair_cascade"}
                self._glare = self.task.info["difficulty"] == "pair_reflection"
                return Observation(self._reading("next"))
            success = self._in_zone(0, self.task.info["target"])
        return Observation(self._reading("released"), reward=float(success), done=success)
