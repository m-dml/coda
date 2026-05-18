"""Module containing dataloaders used in this repo."""
from typing import Literal, Union, Optional
from datetime import datetime

import h5py
import netCDF4 as nc
import pytorch_lightning as pl
import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader, Dataset


from adda.observation.data import MaskedStateObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp, random_sparse_noisy_obs
from adda.system.state import State


from coda.data.helpers import split_adda_object_over_batch
from coda.data.sampling import InferenceStrategy, SamplingStrategy, StrongConstraintStrategy, WeakConstraintStrategy
from coda.data.sythetic import collate_samples, MaskedObservationsDataset


class BaseDataLoader(pl.LightningDataModule):
    strategy: SamplingStrategy = None
    train_valid_split: float = 0.8
    shuffle_train: bool = True
    shuffle_valid: bool = False
    shuffle_test: bool = False
    batch_size: int = 1
    batch_size_test: Optional[int, Literal["single_pass", "same"]] = "same"
    drop_last_batch: bool = False
    num_workers: int = 0
    pin_memory: bool = False
    train_data: Dataset = None
    valid_data: Dataset = None

    def set_sampling_strategy(self, strategy: SamplingStrategy):
        """Use this method to set strategy Since strategy objects are dataclasses we cannot provide it as an argument
        during instintiation from hydra config.

        Call this method before calling setup to avoid RuntimeError.
        """
        self.strategy = strategy
        if isinstance(strategy, StrongConstraintStrategy):
            self._inference_strategy = InferenceStrategy(a=strategy.a, b=strategy.b, s=strategy.s)
        elif isinstance(strategy, WeakConstraintStrategy):
            self._inference_strategy = InferenceStrategy(a=strategy.a1, b=strategy.b1, s=strategy.s)
        else:
            raise ValueError(f"Unsupported strategy type: {type(strategy)}")

    def _get_batch_size_test(self) -> int:
        if isinstance(self.batch_size_test, int):
            return self.batch_size_test
        elif self.batch_size_test == "same_as_train":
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
            collate_fn=collate_samples,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.valid_data,
            shuffle=self.shuffle_valid,
            batch_size=self.batch_size,
            drop_last=self.drop_last_batch,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_samples,
        )

    def test_dataloader(self) -> DataLoader:
        batch_size = self._get_batch_size_test()
        return DataLoader(
            dataset=self.test_data,
            shuffle=self.shuffle_test,
            batch_size=self.batch_size_test,
            drop_last=self.drop_last_batch,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=collate_samples,
        )

class Lorenz96DataLoader(BaseDataLoader):
    def __init__(
        self,
        path: str,
        noise_amplitude: float = 1.0,
        observation_probability: float = 0.5,
        train_valid_split: float = 0.8,
        shuffle_train: bool = True,
        shuffle_valid: bool = False,
        batch_size: int = 1,
        drop_last_batch: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        super().__init__()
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
        if self.strategy is None:
            raise RuntimeError("Strategy is not set.")
        with h5py.File(self._path, "r") as file:
            x = torch.from_numpy(file["first_level"][:])
            time_step = float(file.attrs["dt"])
            time_axis = torch.arange(0.0, (x.shape[1]) * time_step, time_step)
        ground_truth, operators, observations = random_sparse_noisy_obs(
            x=x,
            obs_noise_sd=1.0,
            p_obs=0.5,
            time_axis=time_axis,
        )
        for obj in (ground_truth, operators, observations):
            obj = split_adda_object_over_batch(obj)

        _dataset = MaskedObservationsDataset(
            strategy=self.strategy,
            observation=observations,
            operators=operators,
            ground_truth=ground_truth,
        )
        self.train_data, self.valid_data = torch.utils.data.random_split(
            _dataset,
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
        observed_var_names: list[str] = ["npzd_det", "npzd_zoo", "npzd_phy", "npzd_nut"],
        dynamic_input_names: list[str] = ["I_0", "h", "nuh", "z", "zeta"],
        noise_amplitude: Union[float, dict[str, float]] = 1.0,
        train_valid_split: float = 0.8,
        shuffle_train: bool = True,
        shuffle_valid: bool = False,
        shuffle_test: bool = False,
        batch_size: int = 1,
        batch_size_test: Optional[int, Literal["single_pass", "same"]] = "same",
        drop_last_batch: bool = False,
        num_workers: int = 0,
        pin_memory: bool = False,
    ):
        super().__init__()
        self._path_output_file = path_output_file
        self.sigma = noise_amplitude
        self.observed_vars_names = observed_var_names
        self.dynamic_input_names = dynamic_input_names
        self.train_valid_split = train_valid_split
        self.shuffle_train = shuffle_train
        self.shuffle_valid = shuffle_valid
        self.batch_size = batch_size
        self.drop_last_batch = drop_last_batch
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.train_start_date = train_start_date
        self.train_end_date = train_end_date
        self.test_start_date = test_start_date
        self.test_end_date = test_end_date


    @staticmethod
    def __load_variables_by_names(ds: nc.Dataset, names: list[str], time_axis: torch.Tensor) -> State:
        variables = {}
        for var_name in names:
            # squeeze lon/lat dims and add batch dimension
            variables[var_name] = torch.from_numpy(ds[var_name][:]).squeeze().unsqueeze(0)
        variables = TensorDict(variables, batch_size=variables[names[0]].shape[:2])
        variables = State(variables, time_axis=time_axis)
        return variables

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
        dynamic_inputs = self.__load_variables_by_names(ds, self.dynamic_input_names, self.time_axis)
        observed_vars = self.__load_variables_by_names(ds, self.observed_vars_names, self.time_axis)
        return dynamic_inputs, observed_vars

    def _daily_pseudo_observations(
        self, observed_vars: State
    ) -> tuple[MaskedIidGaussianObsOp, MaskedStateObservationSet]:
        hours = torch.array([t.hour for t in torch.asarray(self.date_time_axis).ravel()])
        idx = torch.flatnonzero(hours == 12)
        
        _mask = torch.full_like(observed_vars.fields, False, dtype=torch.bool)
        # unmask every day at 12:00 (usual observation time)
        for key in self.observed_vars_names:
            _mask[key][:, idx, ...] = True
        _mask = State(_mask, time_axis=observed_vars.time_axis)

        # unmask every day at 12:00 (usual observation time)
        _sigma = torch.full_like(observed_vars.fields, 0, dtype=torch.float32)
        for key in self.observed_vars_names:
            _sigma[key][:, idx, ...] = self.sigma[key]
        _sigma = State(_sigma, time_axis=observed_vars.time_axis)

        operator = MaskedIidGaussianObsOp(mask=_mask, sigma=_sigma)
        observation_set = operator.sample(observed_vars)
        for key in self.observed_vars_names:
            torch.clamp_min_(observation_set.state.fields[key], 0.0)
        return operator, observation_set
    
    def _get_dataset_by_date_time_range(
        self, 
        dynamic_inputs: State, 
        ground_truth: State,
        operator: MaskedIidGaussianObsOp,
        observation_set: MaskedStateObservationSet,
        start_date: str,
        end_date: str,
        mode: Literal["train", "test"] = "train",
        ) -> State:
        the_strategy = self._inference_strategy if mode == "test" else self.strategy
        start_date = datetime.strptime(start_date, "%Y-%m-%d %H:%M:%S")
        end_date = datetime.strptime(end_date, "%Y-%m-%d %H:%M:%S")
        idx = [i for i, t in enumerate(self.date_time_axis) if start_date <= t <= end_date]
        start_time_axis = self.date_time_axis[idx[0]]
        end_time_axis = self.date_time_axis[idx[-1]]
        dataset = MaskedObservationsDataset(
            strategy=the_strategy,
            observation=observation_set.restrict_time_domain(start_time_axis, end_time_axis),
            operators=operator.restrict_time_domain(start_time_axis, end_time_axis),
            ground_truth=ground_truth.restrict_time_domain(start_time_axis, end_time_axis),
            dynamic_input=dynamic_inputs.restrict_time_domain(start_time_axis, end_time_axis),
        )
        return dataset


    def setup(self, *args, **kwargs):
        dynamic_inputs, ground_truth = self.load_original_simulation_data()
        operator, observation_set = self._daily_pseudo_observations(ground_truth)

                
        _dataset = self._get_dataset_by_date_time_range(
            dynamic_inputs, 
            ground_truth, 
            operator, 
            observation_set, 
            self.train_start_date, 
            self.train_end_date,
            mode="train",
        )
        self.train_data, self.valid_data = torch.utils.data.random_split(
            _dataset,
            [self.train_valid_split, 1 - self.train_valid_split],
        )
    
        self.test_data = self._get_dataset_by_date_time_range(
            dynamic_inputs, 
            ground_truth, 
            operator, 
            observation_set, 
            self.test_start_date, 
            self.test_end_date,
            mode="test",
        )
