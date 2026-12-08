"""Tests for Lorenz96DataLoader time-axis precision and leak-free splits."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from adda.dataset import weak_window
from adda.util.batch import slice_time

from coda.data.loader import Lorenz96DataLoader
from coda.forward_operator.lorenz96 import L96ForwardOperator


def _write_l96_h5(path: Path, shape: tuple[int, ...], dt: float = 0.01) -> None:
    rng = np.random.default_rng(42)
    data = rng.standard_normal(shape, dtype=np.float32)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("first_level", data=data)
        handle.attrs["dt"] = dt


@pytest.mark.parametrize("shape", [(1, 300, 40), (300, 40)])
def test_single_long_l96_temporal_split_and_rollout(tmp_path: Path, shape: tuple[int, ...]):
    h5_path = tmp_path / "l96_single.h5"
    _write_l96_h5(h5_path, shape, dt=0.01)

    window = weak_window(a1=10, a2=10, b1=10, b2=10, w=10, r=20, shift=1)
    loader = Lorenz96DataLoader(path=str(h5_path), window=window, batch_size=4, train_valid_split=0.8)
    loader.setup()

    assert len(loader.train_data.series) == 1
    assert len(loader.valid_data.series) == 1

    train_times = loader.train_data.series[0].observation.state.time_axis
    valid_times = loader.valid_data.series[0].observation.state.time_axis
    assert train_times.dtype == torch.float64
    assert valid_times.dtype == torch.float64
    assert train_times.numel() + valid_times.numel() == 300
    assert float(train_times[-1]) < float(valid_times[0])

    # Every training window ends strictly before every validation window begins
    max_train_end = max(
        float(loader.train_data[i].observation.state.time_axis[-1]) for i in range(len(loader.train_data))
    )
    min_valid_start = min(
        float(loader.valid_data[i].observation.state.time_axis[0]) for i in range(len(loader.valid_data))
    )
    assert max_train_end < min_valid_start

    # Rollout works cleanly with float64 time_axis and float32 state fields
    batch = next(iter(loader.train_dataloader()))
    rollout_window = slice_time(batch, *batch.spec.slices["rollout"])
    x0 = slice_time(rollout_window.ground_truth, 0, 1)
    assert x0.fields["x"].dtype == torch.float32
    op = L96ForwardOperator(forcing=8.0)
    out = op.rollout(output_times=rollout_window.observation.state.time_axis, x0=x0)
    assert out.fields["x"].shape == rollout_window.ground_truth.fields["x"].shape
    assert torch.isfinite(out.fields["x"]).all()


def test_long_l96_time_axis_precision(tmp_path: Path):
    num_steps = 100_000
    dt = 0.01
    h5_path = tmp_path / "l96_100k.h5"
    _write_l96_h5(h5_path, (1, num_steps, 40), dt=dt)

    window = weak_window(a1=5, a2=5, b1=5, b2=5, w=5, r=10, shift=1)
    loader = Lorenz96DataLoader(path=str(h5_path), window=window, train_valid_split=0.8)
    loader.setup()

    train_times = loader.train_data.series[0].observation.state.time_axis
    valid_times = loader.valid_data.series[0].observation.state.time_axis
    full_times = torch.cat([train_times, valid_times])
    assert full_times.numel() == num_steps
    assert full_times.dtype == torch.float64
    assert torch.allclose(
        torch.diff(full_times), torch.full((num_steps - 1,), dt, dtype=torch.float64), atol=1e-12, rtol=0.0
    )


def test_multi_trajectory_l96_splits_by_trajectory(tmp_path: Path):
    h5_path = tmp_path / "l96_multi.h5"
    _write_l96_h5(h5_path, (5, 200, 40), dt=0.01)

    window = weak_window(a1=10, a2=10, b1=10, b2=10, w=10, r=20, shift=1)
    loader = Lorenz96DataLoader(path=str(h5_path), window=window, train_valid_split=0.8)
    loader.setup()

    assert len(loader.train_data.series) == 4
    assert len(loader.valid_data.series) == 1
    for train_series in loader.train_data.series:
        assert not torch.equal(
            train_series.ground_truth.fields["x"], loader.valid_data.series[0].ground_truth.fields["x"]
        )


@pytest.mark.parametrize("bad_split", [0.0, 1.0, -0.2, 1.5])
def test_invalid_train_valid_split_raises(tmp_path: Path, bad_split: float):
    h5_path = tmp_path / "l96_bad.h5"
    _write_l96_h5(h5_path, (1, 100, 40))
    window = weak_window(a1=5, a2=5, b1=5, b2=5, w=5, r=10, shift=1)
    loader = Lorenz96DataLoader(path=str(h5_path), window=window, train_valid_split=bad_split)
    with pytest.raises(ValueError, match="train_valid_split"):
        loader.setup()
