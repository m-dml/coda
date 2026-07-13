from typing import Literal

import hydra
import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
from adda.system.state import State
from omegaconf import DictConfig
from tensordict import TensorDict

from coda.data.feature_builder import FeatureBuilder
from coda.data.helpers import restrict_time_domain_by_index
from coda.data.sampling import Sample
from coda.forward_operator.base import ForwardOperator

# Stage 1: set pipeline for training DA network
# - [ ] add logging metrics during training and validation
# - [ ] see how to change number of outputs in feature builder (for now we have 2 outputs)

# Stage 2: set pipeline for learning correction for forward operator
# MaskedObservationsDAModel - when we train data assimilation network
# MaskedObservationsCODAModel - when we learn a parametrization for the forward operator

# Stage 3: multi-stream observation case
debug_mode = True


class MaskedObservationsDAModel(pl.LightningModule):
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
        loss = self.weak_constraint_step(batch, stage="training")
        return loss

    def validation_step(self, batch: Sample):
        loss = self.weak_constraint_step(batch, stage="validation")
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
        logp = operator.log_prob(x=rollout_state, y=rollout_observation)
        self.log(f"{stage}/data_missmatch_loss", logp, batch_size=first_state.fields.shape[0])
        return -logp

    def log_state(self, state: State, name: str, stage: Literal["training", "validation"], max_samples: int = 2):
        for key in state.fields.keys():
            fig, ax = plt.subplots(1, max_samples, figsize=(6, 2), constrained_layout=True)
            for i in range(max_samples):
                im = ax[i].imshow(state.fields[key][i].detach().numpy().T, origin="lower", aspect="auto")
                ax[i].set_title(f"sample {i}")
                plt.colorbar(im)
            self.logger.experiment.add_figure(f"{stage}/{name}/{key}", fig, global_step=self.global_step)
            plt.close(fig)

    def log_tensordict(
        self, tensordict: TensorDict, name: str, stage: Literal["training", "validation"], max_samples: int = 2
    ):
        for key in tensordict.keys():
            fig, ax = plt.subplots(1, max_samples, figsize=(6, 2), constrained_layout=True)
            for i in range(max_samples):
                im = ax[i].imshow(tensordict[key][i].detach().numpy().T, origin="lower", aspect="auto")
                ax[i].set_title(f"sample {i}")
                plt.colorbar(im)
            self.logger.experiment.add_figure(f"{stage}/{name}/{key}", fig, global_step=self.global_step)
            plt.close(fig)

    def _repair_state(self, state: State) -> State:
        for key in state.fields.keys():
            state.fields[key] = torch.clamp_min(state.fields[key], 0.0)
            state.fields[key] = torch.clamp_max(state.fields[key], 50.0)
        return state

    def _weak_constraint_step(self, batch: Sample, stage: Literal["training", "validation"]) -> torch.Tensor:
        first_state, second_state = self.forward(batch)
        first_state = self._repair_state(first_state)
        second_state = self._repair_state(second_state)

        # extract time axis from batch
        time_axis = batch.observation.state.time_axis
        if batch.strategy.rollout_shorter_than_window:
            # prepare indexes to rollout up to the window bound (second state)
            left_index, right_index = batch.strategy.window_bound
        else:
            left_index, right_index = batch.strategy.rollout_bound
        time_axis = time_axis[left_index:right_index]
        first_state.time_axis = time_axis[0]
        full_rollout = self.forward_operator.rollout(
            output_times=time_axis,
            x0=first_state,
            dynamic_inputs=batch.dynamic_input,
            static_inputs=batch.static_input,
        )
        full_rollout = self._repair_state(full_rollout)
        self.log_state(full_rollout, "full_rollout", stage)

        if batch.strategy.rollout_shorter_than_window:
            # crop only desired rollout time domain from full rollout
            left_index, right_index = batch.strategy.rollout_local_bound
            local_rollout = restrict_time_domain_by_index(full_rollout, left_index, right_index)
        else:
            local_rollout = full_rollout

        # data missmatch loss function term
        rollout_observation = restrict_time_domain_by_index(batch.observation, left_index, right_index)
        self.log_state(rollout_observation.state, "rollout_observation", stage)
        operator = restrict_time_domain_by_index(batch.operator, left_index, right_index)
        logp_data_missmatch = operator.log_prob(x=local_rollout, y=rollout_observation)
        self.log(f"{stage}/data_missmatch_loss", -logp_data_missmatch, batch_size=first_state.fields.shape[0])
        # model error distribution term
        model_error_distribution = batch.strategy.model_error_distribution(second_state)
        pred_second_state = local_rollout.fields[:, batch.strategy.w, ...].unsqueeze(1)
        logp_model_error = model_error_distribution.log_prob(pred_second_state - second_state.fields).sum()
        self.log(f"{stage}/model_error_loss", -logp_model_error, batch_size=first_state.fields.shape[0])
        # validation metrics

        print(f"logp_data_missmatch: {logp_data_missmatch}, logp_model_error: {logp_model_error}")
        return -(logp_data_missmatch + batch.strategy.alpha * logp_model_error)

    def weak_constraint_step(self, batch: Sample, stage: Literal["training", "validation"]) -> torch.Tensor:
        first_state, second_state = self.forward(batch)
        first_state = self._repair_state(first_state)
        second_state = self._repair_state(second_state)
        if debug_mode:
            torch.save(first_state, f"first_state_{stage}_{self.global_step}.pt")
            torch.save(second_state, f"second_state_{stage}_{self.global_step}.pt")

        if batch.strategy.rollout_shorter_than_window:
            # prepare indexes to rollout up to the window bound (second state)
            left_index, right_index = batch.strategy.window_bound
        else:
            left_index, right_index = batch.strategy.rollout_bound
        time_axis = batch.observation.state.time_axis[left_index:right_index]

        full_rollout_state = self.forward_operator.rollout(
            output_times=time_axis,
            x0=first_state,
            dynamic_inputs=batch.dynamic_input,
            static_inputs=batch.static_input,
        )
        if debug_mode:
            torch.save(batch.dynamic_input, f"dynamic_input_{stage}_{self.global_step}.pt")
            torch.save(batch.static_input, f"static_input_{stage}_{self.global_step}.pt")

        self.log_state(full_rollout_state, "full_rollout", stage)
        full_rollout_tensordict = full_rollout_state.fields

        if batch.strategy.rollout_shorter_than_window:
            # crop only desired rollout time domain from full rollout
            left_index, right_index = batch.strategy.rollout_local_bound
            time_axis = time_axis[left_index:right_index]
            local_rollout_state = restrict_time_domain_by_index(full_rollout_state, left_index, right_index)
            local_rollout_tensordict = full_rollout_tensordict[:, left_index:right_index, ...]
        else:
            local_rollout_state = full_rollout_state
            local_rollout_tensordict = full_rollout_tensordict
        if debug_mode:
            torch.save(local_rollout_state, f"local_rollout_state_{stage}_{self.global_step}.pt")
        self.log_tensordict(local_rollout_tensordict, "local_rollout", stage)

        # data missmatch loss function term
        rollout_observation_set = restrict_time_domain_by_index(batch.observation.state, left_index, right_index)
        if debug_mode:
            torch.save(rollout_observation_set, f"rollout_observation_set_{stage}_{self.global_step}.pt")
        rollout_observation_tensordict = batch.observation.state.fields[:, left_index:right_index, ...]
        rollout_observation_mask = batch.observation.mask.fields[:, left_index:right_index, ...]
        rollout_observation_mask = rollout_observation_mask[list(rollout_observation_mask.keys())[0]]
        self.log_tensordict(rollout_observation_tensordict, "rollout_observation", stage)

        the_observations = rollout_observation_tensordict[torch.logical_not(rollout_observation_mask)]
        the_predictions = local_rollout_tensordict[torch.logical_not(rollout_observation_mask)]
        loss_data_missmatch_tensordict = ((the_predictions - the_observations) ** 2).sqrt().mean()
        loss_data_missmatch = torch.stack(tuple(loss_data_missmatch_tensordict.values()), dim=0).sum()
        self.log(f"{stage}/data_missmatch_loss", loss_data_missmatch, batch_size=first_state.fields.shape[0])

        predicted_second_state = local_rollout_tensordict[:, batch.strategy.w, ...].unsqueeze(1)
        if debug_mode:
            torch.save(predicted_second_state, f"predicted_second_state_td_{stage}_{self.global_step}.pt")
        loss_model_error_tensordict = ((predicted_second_state - second_state.fields) ** 2).sqrt().mean()
        loss_model_error = torch.stack(tuple(loss_model_error_tensordict.values()), dim=0).sum()
        self.log(f"{stage}/model_error_loss", loss_model_error, batch_size=first_state.fields.shape[0])

        return loss_data_missmatch + batch.strategy.alpha * loss_model_error
