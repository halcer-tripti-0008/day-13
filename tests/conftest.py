"""Shared fixtures.

The expensive pieces (dataset preparation, pretraining, a small arm matrix) are
built once per session with deliberately short budgets: these tests check
*behaviour and invariants*, while the committed numbers in ``results/`` come
from the full run.  A test that needed 200 epochs to prove a freeze works would
be a slow test measuring the wrong thing.
"""

from __future__ import annotations

import pytest

from src import config, pretraining, transfer


@pytest.fixture(scope="session")
def prepared():
    return transfer.prepare()


@pytest.fixture(scope="session")
def pretrained(prepared):
    return pretraining.pretrain_all(
        prepared.X_source,
        prepared.source_labels,
        seed=config.PRETRAIN_SEED,
        epochs=6,
    )


@pytest.fixture(scope="session")
def small_runs(prepared, pretrained):
    arms = [
        transfer.strategy(name)
        for name in ("scratch", "feature_extract", "frozen_random", "scratch_own_prep")
    ]
    return transfer.run_matrix(
        prepared,
        pretrained,
        seeds=[11, 22],
        strategies=arms,
        epochs=12,
        patience=4,
    )
