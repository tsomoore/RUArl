"""Executable examples of the trainer and service contracts.

Each test pins one documented behavior using a small fake in place of the
Tinker service. Passing here is necessary, not sufficient: the tabletop and
counterfactual suites cover the project-specific behavior.
"""

import asyncio

import pytest

from scottyrl.config import ModelConfig, TrainConfig
from scottyrl.tinker_adapter import TinkerSession
from scottyrl.train.sync import SyncTrainer
from scottyrl.types import LLMCall, Task, TokenSequence, Trajectory

# ------------------------------------------------------- submit_update --


class SdkFailure(Exception):
    """A fake SDK error; must reach submit_update's caller unchanged."""


class RecordingFuture:
    """Stands in for the APIFuture the SDK returns from a submission."""

    def __init__(self, client, operation, result, fail):
        self.client = client
        self.operation = operation
        self.result = result
        self.fail = fail

    async def result_async(self):
        # Checked at the moment a result is resolved, so it does not depend
        # on timing and allows either resolution order.
        assert self.client.submitted == {"forward", "optim"}, (
            "submit both operations before resolving either result"
        )
        self.client.events.append(f"resolve_{self.operation}")
        if self.fail:
            raise SdkFailure(f"{self.operation}_result")
        return self.result


class RecordingTrainingClient:
    """Records submissions and resolutions; can fail at any of four stages."""

    def __init__(self, failure_stage=None):
        self.failure_stage = failure_stage
        self.fwd_result = object()
        self.opt_result = object()
        self.submitted = set()
        self.events = []
        self.calls = {}

    async def forward_backward_async(self, data, loss_fn):
        self.events.append("submit_forward")
        self.calls["forward"] = (data, loss_fn)
        if self.failure_stage == "forward_submit":
            raise SdkFailure("forward_submit")
        self.submitted.add("forward")
        return RecordingFuture(
            self, "forward", self.fwd_result, self.failure_stage == "forward_result"
        )

    async def optim_step_async(self, adam_params):
        self.events.append("submit_optim")
        self.calls["optim"] = adam_params
        if self.failure_stage == "optim_submit":
            raise SdkFailure("optim_submit")
        self.submitted.add("optim")
        return RecordingFuture(
            self, "optim", self.opt_result, self.failure_stage == "optim_result"
        )


def make_session(client) -> TinkerSession:
    session = TinkerSession("fake-model")
    session.training_client = client
    return session


def test_submit_update_submits_both_operations_before_resolving_either():
    client = RecordingTrainingClient()
    session = make_session(client)
    datums = [object(), object()]

    fwd_result, opt_result = asyncio.run(
        session.submit_update(datums, loss_fn="ppo", lr=3e-5, grad_clip_norm=1.0)
    )

    # Forward/backward is queued first, then the optimizer step; only then
    # is either result awaited (RecordingFuture asserts that as well).
    assert client.events[:2] == ["submit_forward", "submit_optim"]
    assert sorted(client.events[2:]) == ["resolve_forward", "resolve_optim"]
    assert client.calls["forward"] == (datums, "ppo")  # passed through unchanged
    assert client.calls["optim"].learning_rate == 3e-5
    assert client.calls["optim"].grad_clip_norm == 1.0
    assert fwd_result is client.fwd_result
    assert opt_result is client.opt_result


@pytest.mark.parametrize("failure_stage", ["forward_submit", "optim_submit", "forward_result", "optim_result"])
def test_submit_update_lets_sdk_errors_propagate(failure_stage):
    session = make_session(RecordingTrainingClient(failure_stage))

    # SdkFailure is not a RuntimeError; make sure the SDK error reaches the
    # caller unchanged instead of being wrapped.
    with pytest.raises(SdkFailure, match=failure_stage):
        asyncio.run(
            session.submit_update([object()], loss_fn="ppo", lr=1e-5, grad_clip_norm=1.0)
        )


# ------------------------------------------------------ training loops --
#
# The trainers are driven with their helper methods replaced by tiny fakes,
# so each test isolates the one convention of `train()` it pins. The fake
# session records the snapshot names it is asked for; the fake logger keeps
# every (step, metrics) record.


class FakeSession:
    tokenizer = None

    def __init__(self):
        self.snapshot_names = []

    async def new_sampling_client(self, name):
        self.snapshot_names.append(name)
        return name


class FakeLogger:
    def __init__(self):
        self.records = []

    def log(self, step, metrics):
        self.records.append((step, metrics))


def make_sequence() -> TokenSequence:
    return TokenSequence(tokens=[1, 2], mask=[1], logprobs=[-0.5], advantages=[1.0])


def make_trajectory(reward: float) -> Trajectory:
    return Trajectory(
        task=Task(goal="g", id="t", max_steps=4),
        calls=[LLMCall([1, 2], [3, 4], [-0.1, -0.2])],
        reward=reward,
        num_steps=1,
    )


def make_sync_trainer(**config_overrides):
    config_values = {"group_size": 2, "eval_every": 0}
    config_values.update(config_overrides)
    session = FakeSession()
    logger = FakeLogger()
    trainer = SyncTrainer(
        session=session,
        env_factory=lambda task: None,
        train_tasks=[],
        val_tasks=[],
        model_cfg=ModelConfig(),
        train_cfg=TrainConfig(**config_values),
        logger=logger,
    )
    trainer.make_policy = lambda sampling_client: sampling_client
    return trainer, session, logger


def train_records(logger: FakeLogger) -> list[tuple[int, dict]]:
    return [
        (step, metrics)
        for step, metrics in logger.records
        if any(key.startswith("train/") for key in metrics)
    ]


def test_sync_snapshot_names_are_step_000000_to_num_steps():
    trainer, session, _ = make_sync_trainer(num_steps=2)

    async def collect_batch(policy):
        return []

    def build_batch(groups):
        return [make_sequence()], {}

    async def update(seqs):
        return {}

    trainer.collect_batch = collect_batch
    trainer.build_batch = build_batch
    trainer.update = update

    asyncio.run(trainer.train())
    # step_000000 is the initial policy; step_N follows update N (six digits).
    assert session.snapshot_names == ["step_000000", "step_000001", "step_000002"]


def test_sync_empty_batch_is_a_skipped_step_with_a_record_but_no_update_or_snapshot():
    trainer, session, logger = make_sync_trainer(num_steps=2)
    batches = iter([([], {"num_groups": 1}), ([make_sequence()], {"num_groups": 1})])

    async def collect_batch(policy):
        return [[make_trajectory(1.0), make_trajectory(1.0)]]

    def build_batch(groups):
        return next(batches)

    updates = 0

    async def update(seqs):
        nonlocal updates
        updates += 1
        return {"loss": 0.1}

    trainer.collect_batch = collect_batch
    trainer.build_batch = build_batch
    trainer.update = update

    asyncio.run(trainer.train())

    assert updates == 1
    assert session.snapshot_names == ["step_000000", "step_000002"]
    # record_training logs the skipped step too, marked train/skipped.
    records = train_records(logger)
    assert [step for step, _ in records] == [1, 2]
    assert records[0][1]["train/skipped"] == 1
    assert "train/skipped" not in records[1][1]
    assert records[1][1]["train/loss"] == 0.1


