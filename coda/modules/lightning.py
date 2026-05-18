from typing import Literal

import hydra
import pytorch_lightning as pl
import torch
from adda.system.state import State
from omegaconf import DictConfig

from coda.data.feature_builder import FeatureBuilder
from coda.data.helpers import restrict_time_domain_by_index
from coda.data.sampling import Sample
from coda.forward_operator.base import ForwardOperator

# Stage 1: set pipeline for training DA network
# - [ ] add logging metrics during training and validation
# - [ ] see how to change number of outputs in feature builder (for now we have 2 outputs)

# Stage 2: extend to learning correction for forward operator
# - [ ] add lorenz96 two level observation case
# - [ ] add lorenz96 two level observation case with learning correction
# - [ ] add learning correction to npzd model
# - [ ] change naming for lightning modules
# potential names:
# MaskedObservationsDAModel - when we train data assimilation network
# MaskedObservationsCODAModel - when we learn a parametrization for the forward operator

# Stage 3: multi-stream observation case


class CODALightningModule(pl.LightningModule):
    def __init__(
        self,
        optimizer: DictConfig,
        feature_builder: FeatureBuilder,
        network: torch.nn.Module,
        forward_operator: ForwardOperator,
    ):
        super().__init__()
        self.feature_builder = feature_builder
        self.network = network
        self.opt_cfg = optimizer
        self.forward_operator = forward_operator

    def configure_optimizers(self):
        optimizer = hydra.utils.instantiate(self.opt_cfg, params=self.network.parameters())
        return optimizer

    def forward(self, sample: Sample) -> tuple[State, State]:
        features_first, features_second = self.feature_builder.build(sample)
        # stack first and second state features over batch axis
        features = torch.concat((features_first, features_second), dim=0)

        state_tensor = self.network.forward(features)
        split_index = state_tensor.shape[0] // 2

        return (
            self.feature_builder.pack_predictions_into_state(state_tensor[:split_index]),
            self.feature_builder.pack_predictions_into_state(state_tensor[split_index:]),
        )

    def training_step(self, batch: Sample):
        loss = self._weak_constraint_step(batch, stage="training")
        return loss

    def validation_step(self, batch: Sample):
        loss = self._weak_constraint_step(batch, stage="validation")
        return loss

    def _strong_constraint_step(self, batch: Sample, stage: Literal["training", "validation"]) -> torch.Tensor:
        first_state, _ = self.forward(batch)

        # extract time axis from batch
        time_axis = batch.observation.state.time_axis
        left_index, right_index = batch.strategy.rollout_bound
        time_axis = time_axis[left_index:right_index]

        rollout_state = self.forward_operator.rollout(
            output_times=time_axis,
            x0=first_state,
            dynamic_inputs=batch.dynamic_input,
            static_inputs=batch.static_input,
        )

        rollout_observation = restrict_time_domain_by_index(batch.observation, left_index, right_index)
        operator = restrict_time_domain_by_index(batch.operator, left_index, right_index)
        loss = operator.log_prob(x=rollout_state, y=rollout_observation)
        return -loss

    def _weak_constraint_step(self, batch: Sample, stage: Literal["training", "validation"]) -> torch.Tensor:
        first_state, second_state = self.forward(batch)

        # extract time axis from batch
        time_axis = batch.observation.state.time_axis
        if batch.strategy.rollout_shorter_than_window:
            # prepare indexes to rollout up to the window bound (second state)
            left_index, right_index = batch.strategy.window_bound
        else:
            left_index, right_index = batch.strategy.rollout_bound
        time_axis = time_axis[left_index:right_index]

        full_rollout = self.forward_operator.rollout(
            output_times=time_axis,
            x0=first_state,
            dynamic_inputs=batch.dynamic_input,
            static_inputs=batch.static_input,
        )
        if batch.strategy.rollout_shorter_than_window:
            # crop only desired rollout time domain from full rollout
            left_index, right_index = batch.strategy.rollout_local_bound
            local_rollout = restrict_time_domain_by_index(full_rollout, left_index, right_index)
        else:
            local_rollout = full_rollout

        # data missmatch loss function term
        rollout_observation = restrict_time_domain_by_index(batch.observation, left_index, right_index)
        operator = restrict_time_domain_by_index(batch.operator, left_index, right_index)
        logp = operator.log_prob(x=local_rollout, y=rollout_observation)
        self.log(f"{stage}/data_missmatch_loss", logp, batch_size=first_state.fields.shape[0])

        # model error distribution termc
        model_error_distribution = batch.strategy.model_error_distribution(second_state)
        pred_second_state = local_rollout.fields[:, batch.strategy.w, ...].unsqueeze(1)
        logp += model_error_distribution.log_prob(pred_second_state - second_state.fields).sum()
        self.log(f"{stage}/model_error_loss", logp, batch_size=first_state.fields.shape[0])
        return -logp
