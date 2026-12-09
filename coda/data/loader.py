"""Module containing dataloaders used in this repo."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Literal

import h5py
import netCDF4 as nc
import numpy as np
import pytorch_lightning as pl
import torch
from adda.dataset import collate_series, FixedStepWindowDataset, Series, WindowSpec
from adda.observation.data import MaskedStateObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp, random_sparse_noisy_obs
from adda.system.state import State
from adda.util.batch import slice_time, split
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset

from coda.data.feature_builder import npzd_forcing_scale

# nersc/ecosmo stores its nitrogen tracers as mg C m-3. The molar C:N ratio is 6.625 and the carbon mass is 12.01 mg
# per mmol, both from ecosmo_operational.F90. Dividing by this factor returns mmol N m-3, the unit of the NPZD tracers.
MG_C_PER_MMOL_N = 6.625 * 12.01


class BaseDataLoader(pl.LightningDataModule):
    train_valid_split: float = 0.8
    shuffle_train: bool = True
    shuffle_valid: bool = False
    shuffle_test: bool = False
    batch_size: int = 1
    batch_size_test: int | Literal["single_pass", "same"] = "same"
    drop_last_batch: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    train_data: Dataset = None
    valid_data: Dataset = None
    test_data: Dataset = None

    def __init__(self, window: WindowSpec, test_window: WindowSpec | None = None):
        super().__init__()
        self.window = window
        self.test_window = test_window

    def tracer_std(self) -> dict[str, float] | None:
        return None

    def forcing_std(self) -> dict[str, float] | None:
        return None

    def _get_batch_size_test(self) -> int:
        if isinstance(self.batch_size_test, int):
            return self.batch_size_test
        elif self.batch_size_test in ("same", "same_as_train"):
            return self.batch_size
        elif self.batch_size_test == "single_pass":
            return len(self.test_data)
        else:
            raise ValueError(f"Unsupported batch size test type: {self.batch_size_test}")

    def _loader(self, dataset: Dataset, shuffle: bool, batch_size: int) -> DataLoader:
        return DataLoader(
            dataset=dataset,
            shuffle=shuffle,
            batch_size=batch_size,
            drop_last=self.drop_last_batch,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_series,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_data, self.shuffle_train, self.batch_size)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.valid_data, self.shuffle_valid, self.batch_size)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_data, self.shuffle_test, self._get_batch_size_test())


class Lorenz96DataLoader(BaseDataLoader):
    def __init__(
        self,
        path: str,
        window: WindowSpec,
        noise_amplitude: float = 1.0,
        observation_probability: float = 0.25,
        train_valid_split: float = 0.8,
        shuffle_train: bool = True,
        shuffle_valid: bool = False,
        batch_size: int = 1,
        drop_last_batch: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        test_window: WindowSpec | None = None,
    ):
        super().__init__(window=window, test_window=test_window)
        self._path = path
        self.train_valid_split = train_valid_split
        self._sigma = noise_amplitude
        self._p_obs = observation_probability
        self.shuffle_train = shuffle_train
        self.shuffle_valid = shuffle_valid
        self.batch_size = batch_size
        self.drop_last_batch = drop_last_batch
        self.num_workers = num_workers
        self.pin_memory = pin_memory

    def setup(self, *args, **kwargs):
        if not 0.0 < self.train_valid_split < 1.0:
            raise ValueError(f"train_valid_split must be between 0 and 1, got {self.train_valid_split}.")
        with h5py.File(self._path, "r") as file:
            x = torch.from_numpy(file["first_level"][:])
            if x.ndim == 2:
                x = x.unsqueeze(0)
            time_step = float(file.attrs["dt"])
            time_axis = torch.arange(x.shape[1], dtype=torch.float64) * time_step
        ground_truth, operators, observations = random_sparse_noisy_obs(
            x=x,
            obs_noise_sd=self._sigma,
            p_obs=self._p_obs,
            time_axis=time_axis,
        )
        series = [
            Series(observation=obs, operator=op, ground_truth=truth)
            for obs, op, truth in zip(
                split(observations, dim=0),
                split(operators, dim=0),
                split(ground_truth, dim=0),
            )
        ]
        if len(series) == 1:
            split_idx = int(x.shape[1] * self.train_valid_split)
            train_series = [slice_time(series[0], 0, split_idx)]
            valid_series = [slice_time(series[0], split_idx, x.shape[1])]
        else:
            split_idx = min(len(series) - 1, max(1, int(len(series) * self.train_valid_split)))
            train_series = series[:split_idx]
            valid_series = series[split_idx:]
        self.train_data = FixedStepWindowDataset(self.window, train_series)
        self.valid_data = FixedStepWindowDataset(self.window, valid_series)


def pseudo_observations_at_hours(
    truth: State,
    date_time_axis: Sequence[datetime],
    observed_names: Sequence[str],
    observation_hours: Sequence[int],
    field_scale: Mapping[str, float],
    obs_scale_factor: Mapping[str, float],
) -> tuple[MaskedIidGaussianObsOp, MaskedStateObservationSet]:
    """Sample noisy tracer values at selected clock hours.

    The truth state is hourly. A step is observed when its timestamp's hour is in ``observation_hours``. Unobserved
    steps stay masked, and sampled concentrations are clamped at zero.

    Args:
        truth (State): hourly tracer state to sample from.
        date_time_axis (Sequence[datetime]): one timestamp per time step, aligned with ``truth``.
        observed_names (Sequence[str]): tracer names to observe.
        observation_hours (Sequence[int]): clock hours to keep, such as 0, 6, 12, and 18.
        field_scale (Mapping[str, float]): per-tracer scale from the training simulation.
        obs_scale_factor (Mapping[str, float]): multiplies ``field_scale`` to set the observation noise.

    Returns:
        tuple[MaskedIidGaussianObsOp, MaskedStateObservationSet]: operator and the sampled observations.
    """
    hours = torch.tensor([t.hour for t in np.asarray(date_time_axis).ravel()])
    idx = torch.nonzero(torch.isin(hours, torch.tensor(observation_hours))).squeeze(-1)

    mask = TensorDict(
        {
            key: torch.zeros(truth.fields[key].shape, dtype=torch.bool, device=truth.fields[key].device)
            for key in truth.fields.keys()
        },
        batch_size=truth.fields.batch_size,
    )
    for key in observed_names:
        mask[key][:, idx, ...] = True
    mask = State(mask, time_axis=truth.time_axis)

    sigma = TensorDict(
        {
            key: torch.zeros(truth.fields[key].shape, dtype=torch.float32, device=truth.fields[key].device)
            for key in truth.fields.keys()
        },
        batch_size=truth.fields.batch_size,
    )
    for key in observed_names:
        sigma[key][:, idx, ...] = field_scale[key] * obs_scale_factor[key]
    sigma = State(sigma, time_axis=truth.time_axis)

    operator = MaskedIidGaussianObsOp(mask=mask, sigma=sigma)
    noise_fields = {}
    for key, value in truth.fields.items():
        scale = sigma.fields[key].to(dtype=value.dtype, device=value.device)
        noise_fields[key] = torch.randn(value.shape, device=value.device, dtype=value.dtype) * scale
    noise = TensorDict(noise_fields, batch_size=truth.fields.batch_size)
    observations = MaskedStateObservationSet(State(truth.fields + noise, time_axis=truth.time_axis), mask)
    for key in observed_names:
        torch.clamp_min_(observations.state.fields[key], 0.0)
    return operator, observations


class GOTMNPZDDataLoader(BaseDataLoader):
    _time_key: str = "time"
    time_axis: torch.Tensor = None
    date_time_axis: list[datetime] = None

    def __init__(
        self,
        path_output_file: str,
        train_start_date: str,
        train_end_date: str,
        test_start_date: str,
        test_end_date: str,
        window: WindowSpec,
        test_window: WindowSpec,
        observed_var_names: Sequence[str] | None = None,
        observation_time: Sequence[int] | None = None,
        obs_scale_factor: float | dict[str, float] = 0.001,
        dynamic_input_names: Sequence[str] | None = None,
        train_valid_split: float = 0.8,
        shuffle_train: bool = True,
        shuffle_valid: bool = False,
        shuffle_test: bool = False,
        batch_size: int = 1,
        batch_size_test: int | Literal["single_pass", "same"] = "same",
        drop_last_batch: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        tracer_components: Mapping[str, Sequence[str]] | None = None,
    ):
        super().__init__(window=window, test_window=test_window)
        self._path_output_file = path_output_file
        self.observed_var_names = tuple(observed_var_names or ("npzd_nut", "npzd_phy", "npzd_zoo", "npzd_det"))
        self.observation_time = tuple(observation_time or (0, 6, 12, 18))
        self.dynamic_input_names = tuple(dynamic_input_names or ("I_0", "h", "nuh", "z", "zeta"))
        self.field_scale = None
        self._forcing_scale = None
        self.train_valid_split = train_valid_split
        self.shuffle_train = shuffle_train
        self.shuffle_valid = shuffle_valid
        self.shuffle_test = shuffle_test
        if isinstance(obs_scale_factor, float):
            self.obs_scale_factor = {key: obs_scale_factor for key in self.observed_var_names}
        else:
            self.obs_scale_factor = obs_scale_factor
        self.batch_size = batch_size
        self.batch_size_test = batch_size_test
        self.drop_last_batch = drop_last_batch
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_start_date = train_start_date
        self.train_end_date = train_end_date
        self.test_start_date = test_start_date
        self.test_end_date = test_end_date
        self.tracer_components = self._tracer_components(tracer_components)

    @staticmethod
    def _tracer_components(components: Mapping[str, Sequence[str]] | None) -> dict[str, tuple[str, ...]] | None:
        if components is None:
            return None
        return {str(name): tuple(sources) for name, sources in components.items()}

    @staticmethod
    def _load_variables_by_names(ds: nc.Dataset, names: list[str], time_axis: torch.Tensor) -> State:
        variables = {}
        for var_name in names:
            # squeeze lon/lat dims and add batch dimension
            variables[var_name] = torch.from_numpy(ds[var_name][:]).squeeze().unsqueeze(0)
        variables = TensorDict(variables, batch_size=variables[names[0]].shape[:2])
        variables = State(variables, time_axis=time_axis)
        return variables

    def tracer_std(self) -> dict[str, float] | None:
        return self.field_scale

    def forcing_std(self) -> dict[str, float] | None:
        return self._forcing_scale

    def load_original_simulation_data(self):
        ds = nc.Dataset(self._path_output_file)
        self.date_time_axis = nc.num2date(
            ds[self._time_key][:],
            units=ds[self._time_key].units,
            calendar=getattr(ds[self._time_key], "calendar", "standard"),
            only_use_python_datetimes=True,
            only_use_cftime_datetimes=False,
        )
        self.time_axis = torch.from_numpy(ds[self._time_key][:])
        dynamic_inputs = self._load_variables_by_names(ds, self.dynamic_input_names, self.time_axis)
        if self.tracer_components is None:
            observed_vars = self._load_variables_by_names(ds, self.observed_var_names, self.time_axis)
        else:
            observed_vars = self._load_aggregated_tracers(ds, self.time_axis)
        return dynamic_inputs, observed_vars

    def _load_aggregated_tracers(self, ds: nc.Dataset, time_axis: torch.Tensor) -> State:
        """Sum grouped source tracers and convert them from mg C m-3 to mmol N m-3.

        Each observed name must be a key of ``tracer_components``. The members of a group are read with the same
        squeezing as a direct load, added, and divided by the ECOSMO carbon-to-nitrogen factor.
        """
        missing = [name for name in self.observed_var_names if name not in self.tracer_components]
        if missing:
            raise KeyError(f"No tracer components configured for {missing}.")
        variables = {}
        for name in self.observed_var_names:
            total = None
            for source in self.tracer_components[name]:
                values = torch.from_numpy(ds[source][:]).squeeze().unsqueeze(0)
                total = values if total is None else total + values
            variables[name] = total / MG_C_PER_MMOL_N
        first = variables[self.observed_var_names[0]]
        return State(TensorDict(variables, batch_size=first.shape[:2]), time_axis=time_axis)

    def _series_for_date_range(
        self,
        dynamic_inputs: State,
        ground_truth: State,
        operator: MaskedIidGaussianObsOp,
        observation_set: MaskedStateObservationSet,
        start_date: str,
        end_date: str,
    ) -> Series:
        start_date = datetime.strptime(start_date, "%Y-%m-%d %H:%M:%S")
        end_date = datetime.strptime(end_date, "%Y-%m-%d %H:%M:%S")
        idx = [i for i, t in enumerate(self.date_time_axis) if start_date <= t <= end_date]
        start_time_axis = self.time_axis[idx[0]]
        end_time_axis = self.time_axis[idx[-1]]
        return Series(
            observation=observation_set.restrict_time_domain(start_time_axis, end_time_axis),
            operator=operator.restrict_time_domain(start_time_axis, end_time_axis),
            ground_truth=ground_truth.restrict_time_domain(start_time_axis, end_time_axis),
            dynamic_input=dynamic_inputs.restrict_time_domain(start_time_axis, end_time_axis),
        )

    def _dataset_for_date_range(
        self,
        dynamic_inputs: State,
        ground_truth: State,
        operator: MaskedIidGaussianObsOp,
        observation_set: MaskedStateObservationSet,
        start_date: str,
        end_date: str,
        window: WindowSpec,
    ) -> FixedStepWindowDataset:
        series = self._series_for_date_range(
            dynamic_inputs,
            ground_truth,
            operator,
            observation_set,
            start_date,
            end_date,
        )
        return FixedStepWindowDataset(window, series)

    def setup(self, *args, **kwargs):
        if self.test_window is None:
            raise RuntimeError("Test window is not set.")
        dynamic_inputs, ground_truth = self.load_original_simulation_data()
        std = ground_truth.fields.std().to(dtype=torch.float32)
        field_scale = {key: float(std[key].detach().reshape(-1)[0]) for key in self.observed_var_names}
        self.field_scale = field_scale
        self._forcing_scale = npzd_forcing_scale(dynamic_inputs)
        operator, observation_set = pseudo_observations_at_hours(
            ground_truth,
            self.date_time_axis,
            self.observed_var_names,
            self.observation_time,
            field_scale,
            self.obs_scale_factor,
        )

        dataset = self._dataset_for_date_range(
            dynamic_inputs,
            ground_truth,
            operator,
            observation_set,
            self.train_start_date,
            self.train_end_date,
            self.window,
        )
        self.train_data, self.valid_data = torch.utils.data.random_split(
            dataset,
            [self.train_valid_split, 1 - self.train_valid_split],
        )
        self.test_data = self._dataset_for_date_range(
            dynamic_inputs,
            ground_truth,
            operator,
            observation_set,
            self.test_start_date,
            self.test_end_date,
            self.test_window,
        )
