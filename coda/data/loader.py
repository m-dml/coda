"""Module containing dataloaders used in this repo."""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal, Optional, Union

import h5py
import netCDF4 as nc
import numpy as np
import pytorch_lightning as pl
import torch
from adda.dataset import collate_series, FixedStepWindowDataset, Series, WindowSpec
from adda.observation.data import MaskedStateObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp, random_sparse_noisy_obs
from adda.system.state import State
from adda.util.batch import split
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset


class BaseDataLoader(pl.LightningDataModule):
    train_valid_split: float = 0.8
    shuffle_train: bool = True
    shuffle_valid: bool = False
    shuffle_test: bool = False
    batch_size: int = 1
    batch_size_test: Union[int, Literal["single_pass", "same"]] = "same"
    drop_last_batch: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    train_data: Dataset = None
    valid_data: Dataset = None
    test_data: Dataset = None

    def __init__(self, window: WindowSpec, test_window: Optional[WindowSpec] = None):
        super().__init__()
        self.window = window
        self.test_window = test_window

    def tracer_std(self) -> Optional[dict[str, float]]:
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

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.train_data,
            shuffle=self.shuffle_train,
            batch_size=self.batch_size,
            drop_last=self.drop_last_batch,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_series,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.valid_data,
            shuffle=self.shuffle_valid,
            batch_size=self.batch_size,
            drop_last=self.drop_last_batch,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_series,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.test_data,
            shuffle=self.shuffle_test,
            batch_size=self._get_batch_size_test(),
            drop_last=self.drop_last_batch,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_series,
        )


class Lorenz96DataLoader(BaseDataLoader):
    def __init__(
        self,
        path: str,
        window: WindowSpec,
        noise_amplitude: float = 1.0,
        observation_probability: float = 0.5,
        train_valid_split: float = 0.8,
        shuffle_train: bool = True,
        shuffle_valid: bool = False,
        batch_size: int = 1,
        drop_last_batch: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
        test_window: Optional[WindowSpec] = None,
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
        with h5py.File(self._path, "r") as file:
            x = torch.from_numpy(file["first_level"][:])
            time_step = float(file.attrs["dt"])
            time_axis = torch.arange(0.0, (x.shape[1]) * time_step, time_step)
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
        dataset = FixedStepWindowDataset(self.window, series)
        self.train_data, self.valid_data = torch.utils.data.random_split(
            dataset,
            [self.train_valid_split, 1 - self.train_valid_split],
        )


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
        observed_var_names: Optional[Sequence[str]] = None,
        observation_time: Optional[Sequence[int]] = None,
        obs_scale_factor: Union[float, dict[str, float]] = 0.001,
        dynamic_input_names: Optional[Sequence[str]] = None,
        train_valid_split: float = 0.8,
        shuffle_train: bool = True,
        shuffle_valid: bool = False,
        shuffle_test: bool = False,
        batch_size: int = 1,
        batch_size_test: Union[int, Literal["single_pass", "same"]] = "same",
        drop_last_batch: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        super().__init__(window=window, test_window=test_window)
        self._path_output_file = path_output_file
        self.observed_var_names = tuple(observed_var_names or ("npzd_nut", "npzd_phy", "npzd_zoo", "npzd_det"))
        self.observation_time = tuple(observation_time or (0, 6, 12, 18))
        self.dynamic_input_names = tuple(dynamic_input_names or ("I_0", "h", "nuh", "z", "zeta"))
        self.field_scale = None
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

    @staticmethod
    def _load_variables_by_names(ds: nc.Dataset, names: list[str], time_axis: torch.Tensor) -> State:
        variables = {}
        for var_name in names:
            # squeeze lon/lat dims and add batch dimension
            variables[var_name] = torch.from_numpy(ds[var_name][:]).squeeze().unsqueeze(0)
        variables = TensorDict(variables, batch_size=variables[names[0]].shape[:2])
        variables = State(variables, time_axis=time_axis)
        return variables

    def tracer_std(self) -> Optional[dict[str, float]]:
        return self.field_scale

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
        observed_vars = self._load_variables_by_names(ds, self.observed_var_names, self.time_axis)
        return dynamic_inputs, observed_vars

    def _daily_pseudo_observations(
        self, observed_vars: State
    ) -> tuple[MaskedIidGaussianObsOp, MaskedStateObservationSet]:
        hours = torch.tensor([t.hour for t in np.asarray(self.date_time_axis).ravel()])
        idx = torch.nonzero(torch.isin(hours, torch.tensor(self.observation_time))).squeeze(-1)

        _mask = torch.full_like(observed_vars.fields, False, dtype=torch.bool)
        for key in self.observed_var_names:
            _mask[key][:, idx, ...] = True
        _mask = State(_mask, time_axis=observed_vars.time_axis)

        _sigma = torch.full_like(observed_vars.fields, 0, dtype=torch.float32)
        for key in self.observed_var_names:
            _sigma[key][:, idx, ...] = self.field_scale[key] * self.obs_scale_factor[key]
        _sigma = State(_sigma, time_axis=observed_vars.time_axis)

        operator = MaskedIidGaussianObsOp(mask=_mask, sigma=_sigma)
        observation_set = operator.sample(observed_vars)
        for key in self.observed_var_names:
            torch.clamp_min_(observation_set.state.fields[key], 0.0)
        return operator, observation_set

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
        self.field_scale = {key: float(std[key].detach().reshape(-1)[0]) for key in self.observed_var_names}
        operator, observation_set = self._daily_pseudo_observations(ground_truth)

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
