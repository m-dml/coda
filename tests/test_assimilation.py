"""Tests for ONNX export, post-training Assimilator, and forward-operator loading."""

from pathlib import Path

import hydra
import onnx
import pytest
import torch
from adda.dataset import FixedStepWindowDataset, inference_window, Series
from adda.observation.data import MaskedStateObservationSet
from adda.system.state import State
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from tensordict import TensorDict

from coda import Assimilator, export_onnx, load_forward_operator
from coda.data.feature_builder import GOTMNPZDFeatureBuilder
from coda.forward_operator.lorenz96 import L96ForwardOperator
from coda.hydra_configs.config import register_configs
from coda.lightning_module.data_assimilation import DataAssimilationModel
from coda.utils.experiments import Experiment

CONF_DIR = str(Path(__file__).resolve().parents[1] / "conf")
NPZD_FIELDS = ("npzd_nut", "npzd_phy", "npzd_zoo", "npzd_det")
NPZD_SCALES = ({name: float(i + 1) * 0.5 for i, name in enumerate(NPZD_FIELDS)}, {"I_0": 100.0, "nuh": 1.2})


def _compose(experiment: str):
    register_configs()
    with initialize_config_dir(version_base="1.3", config_dir=CONF_DIR):
        return compose(
            config_name="config",
            overrides=[
                f"+experiment={experiment}",
                "hydra/launcher=basic",
                "hydra/hydra_logging=default",
                "hydra/job_logging=default",
            ],
        )


def _l96_obs(batch: int = 1, steps: int = 65, space: int = 40, seed: int = 0) -> MaskedStateObservationSet:
    gen = torch.Generator().manual_seed(seed)
    t = torch.arange(steps, dtype=torch.float32) * 0.05
    mask = torch.rand(batch, steps, space, generator=gen) > 0.25
    vals = torch.randn(batch, steps, space, generator=gen).masked_fill(~mask, float("nan"))
    return MaskedStateObservationSet(
        State(TensorDict({"x": vals}, batch_size=(batch, steps)), time_axis=t),
        State(TensorDict({"x": mask}, batch_size=(batch, steps)), time_axis=t),
    )


def _npzd_data(
    batch: int = 1, steps: int = 55, nlev: int = 50, seed: int = 1
) -> tuple[MaskedStateObservationSet, State]:
    gen = torch.Generator().manual_seed(seed)
    t = torch.arange(steps, dtype=torch.float64) * 3600.0
    mask = torch.zeros(batch, steps, nlev, dtype=torch.bool)
    mask[:, ::12, :] = True
    obs_fields = {
        k: (torch.rand(batch, steps, nlev, generator=gen, dtype=torch.float64) + 0.1).masked_fill(~mask, float("nan"))
        for k in NPZD_FIELDS
    }
    obs = MaskedStateObservationSet(
        State(TensorDict(obs_fields, batch_size=(batch, steps)), time_axis=t),
        State(TensorDict({k: mask.clone() for k in NPZD_FIELDS}, batch_size=(batch, steps)), time_axis=t),
    )
    dyn = State(
        TensorDict(
            {
                "I_0": torch.rand(batch, steps, 1, generator=gen, dtype=torch.float64) * 200.0,
                "nuh": torch.rand(batch, steps, nlev + 1, generator=gen, dtype=torch.float64) * 1e-2 + 1e-5,
            },
            batch_size=(batch, steps),
        ),
        time_axis=t,
    )
    return obs, dyn


def _build_model(
    experiment: str,
    *,
    forward_operator=None,
    field_scale: dict[str, float] | None = None,
    forcing_scale: dict[str, float] | None = None,
    double: bool = False,
) -> tuple[object, DataAssimilationModel]:
    cfg = _compose(experiment)
    fb_kwargs = {"field_scale": field_scale} if field_scale is not None else {}
    if forcing_scale is not None:
        fb_kwargs["forcing_scale"] = forcing_scale
    net = hydra.utils.instantiate(cfg.assimilation_network)
    if double:
        net = net.double()
    model = DataAssimilationModel(
        optimizer=cfg.optimizer,
        feature_builder=hydra.utils.instantiate(cfg.feature_builder, **fb_kwargs),
        network=net,
        forward_operator=forward_operator,
        field_scale=field_scale,
        stochastic_loss="gaussian_nll" if experiment.startswith("stochastic/") else None,
    )
    return cfg, model


def _write_run(run_dir: Path, cfg, model: DataAssimilationModel, *, include_coda_meta: bool = True) -> Path:
    (run_dir / ".hydra").mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / ".hydra" / "config.yaml")
    ckpt_path = run_dir / "checkpoints" / "last.ckpt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {"state_dict": model.state_dict(), "global_step": 10, "epoch": 1}
    if include_coda_meta:
        model.on_save_checkpoint(payload)
    torch.save(payload, ckpt_path)
    return ckpt_path


@pytest.mark.parametrize("stochastic", [False, True])
def test_l96_onnx_export_and_parity(tmp_path: Path, stochastic: bool):
    _, model = _build_model("stochastic/da_l96" if stochastic else "deterministic/da_l96")
    obs = _l96_obs()
    pt_mean, pt_std = Assimilator(model.network, model.feature_builder).assimilate(obs, batch_size=4, return_std=True)
    onnx_da = Assimilator.load(model.export_onnx(tmp_path / "l96.onnx"))
    ox_mean, ox_std = onnx_da.assimilate(obs, batch_size=4, return_std=True)

    assert torch.allclose(ox_mean.time_axis, pt_mean.time_axis)
    assert torch.allclose(ox_mean.fields["x"], pt_mean.fields["x"], atol=1e-5)
    assert (ox_std is not None and pt_std is not None) if stochastic else (ox_std is None and pt_std is None)
    if stochastic:
        assert torch.allclose(ox_std.fields["x"], pt_std.fields["x"], atol=1e-5)


@pytest.mark.parametrize("stochastic", [False, True])
def test_npzd_float64_onnx_export_and_metadata_roundtrip(tmp_path: Path, stochastic: bool):
    field_scale, forcing_scale = NPZD_SCALES
    exp = "stochastic/da_gotm_nns_npzd" if stochastic else "deterministic/da_gotm_nns_npzd"
    _, model = _build_model(exp, field_scale=field_scale, forcing_scale=forcing_scale, double=True)
    model.train()

    onnx_path = model.export_onnx(tmp_path / "npzd.onnx")
    assert next(model.network.parameters()).dtype == torch.float64 and model.network.training
    assert any(prop.key == "coda" for prop in onnx.load(str(onnx_path)).metadata_props)

    pt_da = Assimilator(model.network, model.feature_builder)
    onnx_da = Assimilator.load(onnx_path)
    assert isinstance(onnx_da.feature_builder, GOTMNPZDFeatureBuilder)
    assert onnx_da.feature_builder.field_scale == field_scale
    assert onnx_da.feature_builder.forcing_scale == forcing_scale
    assert tuple(onnx_da.feature_builder.field_order) == NPZD_FIELDS

    for nlev in (50, 41):
        obs, dyn = _npzd_data(nlev=nlev)
        pt_m, pt_s = pt_da.assimilate(obs, dynamic_input=dyn, batch_size=3, return_std=True)
        ox_m, ox_s = onnx_da.assimilate(obs, dynamic_input=dyn, batch_size=3, return_std=True)
        for name in NPZD_FIELDS:
            assert torch.allclose(ox_m.fields[name].float(), pt_m.fields[name].float(), atol=1e-5, rtol=1e-4)
            if stochastic:
                assert ox_s is not None and pt_s is not None
                assert torch.allclose(ox_s.fields[name].float(), pt_s.fields[name].float(), atol=1e-5, rtol=1e-4)


def test_checkpoint_roundtrip_new_and_legacy(tmp_path: Path):
    cfg_l96, l96_model = _build_model("deterministic/da_l96")
    _write_run(tmp_path / "l96_legacy", cfg_l96, l96_model, include_coda_meta=False)
    obs_l96 = _l96_obs(steps=60)
    assert torch.allclose(
        Assimilator.load(tmp_path / "l96_legacy")(obs_l96).fields["x"],
        Assimilator(l96_model.network, l96_model.feature_builder).assimilate(obs_l96).fields["x"],
    )

    field_scale, forcing_scale = NPZD_SCALES
    cfg_npzd, npzd_model = _build_model(
        "stochastic/da_gotm_nns_npzd", field_scale=field_scale, forcing_scale=forcing_scale, double=True
    )
    _write_run(tmp_path / "npzd_new", cfg_npzd, npzd_model, include_coda_meta=True)
    da_npzd = Experiment(tmp_path / "npzd_new").load_assimilator("last")
    assert next(da_npzd.network.parameters()).dtype == torch.float64

    obs_npzd, dyn_npzd = _npzd_data()
    mean_ckpt, std_ckpt = da_npzd.assimilate(obs_npzd, dynamic_input=dyn_npzd, return_std=True)
    mean_ref, std_ref = Assimilator(npzd_model.network, npzd_model.feature_builder).assimilate(
        obs_npzd, dynamic_input=dyn_npzd, return_std=True
    )
    for name in NPZD_FIELDS:
        assert torch.allclose(mean_ckpt.fields[name], mean_ref.fields[name])
        assert (
            std_ckpt is not None and std_ref is not None and torch.allclose(std_ckpt.fields[name], std_ref.fields[name])
        )
    assert da_npzd.export_onnx(tmp_path / "from_exp.onnx").is_file()

    _write_run(tmp_path / "npzd_legacy", cfg_npzd, npzd_model, include_coda_meta=False)
    with pytest.raises(ValueError, match="Legacy GOTM NPZD checkpoint"):
        Assimilator.load(tmp_path / "npzd_legacy")
    da_legacy = Assimilator.load(tmp_path / "npzd_legacy", field_scale=field_scale, forcing_scale=forcing_scale)
    for name in NPZD_FIELDS:
        assert torch.allclose(
            da_legacy.assimilate(obs_npzd, dynamic_input=dyn_npzd).fields[name], mean_ref.fields[name]
        )


def test_assimilate_input_modes_and_batch_size(tmp_path: Path):
    _, model = _build_model("deterministic/da_l96")
    da = Assimilator.load(model.export_onnx(tmp_path / "l96_modes.onnx"))
    obs = _l96_obs(batch=2, steps=60)
    unwindowed = Series(observation=obs, operator=None)
    past, future = da.feature_builder.extents("ic")
    dataset = FixedStepWindowDataset(inference_window(past, future, 2), unwindowed)

    out_obs = da.assimilate(obs, batch_size=3, shift=2)
    out_series = da.assimilate(unwindowed, batch_size=3, shift=2)
    out_ds = da.assimilate(dataset, batch_size=2)
    out_win = da.assimilate(dataset[0])

    assert out_obs.fields["x"].shape == (2, 5, 40)
    assert torch.allclose(out_series.fields["x"], out_obs.fields["x"]) and torch.allclose(
        out_series.time_axis, out_obs.time_axis
    )
    assert torch.allclose(out_ds.fields["x"], out_obs.fields["x"])
    assert out_win.fields["x"].shape == (2, 1, 40)
    assert torch.allclose(out_win.fields["x"][:, 0], out_obs.fields["x"][:, 0])
    assert torch.allclose(out_win.time_axis, out_obs.time_axis[:1])


@pytest.mark.parametrize("stochastic", [False, True])
def test_right_tail_recovery(tmp_path: Path, stochastic: bool):
    _, model = _build_model("stochastic/da_l96" if stochastic else "deterministic/da_l96")
    da_onnx = Assimilator.load(model.export_onnx(tmp_path / "l96_tail.onnx"))
    batch = 1 if stochastic else 2
    obs = _l96_obs(batch=batch, steps=70)
    op = L96ForwardOperator(forcing=8.0)

    mean_base, std_base = da_onnx.assimilate(obs, return_std=True)
    mean_ext, std_ext = da_onnx.assimilate(obs, forward_operator=op, return_std=True)
    past, future = da_onnx.feature_builder.extents("ic")

    assert mean_ext.fields["x"].shape == (batch, 70 - past, 40)
    assert torch.equal(mean_ext.time_axis, obs.state.time_axis[past:])
    assert torch.allclose(mean_ext.fields["x"][:, : mean_base.fields["x"].shape[1]], mean_base.fields["x"])

    tail_ref = op.rollout(output_times=obs.state.time_axis[70 - future - 1 :], x0=mean_base[:, -1:])
    assert torch.allclose(mean_ext.fields["x"][:, mean_base.fields["x"].shape[1] :], tail_ref.fields["x"][:, 1:])

    if stochastic:
        assert std_ext is not None and std_base is not None
        assert std_ext.fields["x"].shape == (batch, 70 - past - future, 40)
        assert torch.equal(std_ext.time_axis, std_base.time_axis) and torch.isfinite(std_ext.fields["x"]).all()
    else:
        assert torch.allclose(mean_ext.fields["x"], da_onnx.assimilate(obs, forward_operator=op.step).fields["x"])


def test_load_forward_operator_pt_and_coda(tmp_path: Path):
    cfg_pt = _compose("deterministic/pt_l96")
    op_pt = hydra.utils.instantiate(cfg_pt.forward_operator)
    with torch.no_grad():
        op_pt.free_parameters.forcing.fill_(11.25)
    _, model_pt = _build_model("deterministic/pt_l96", forward_operator=op_pt)
    _write_run(tmp_path / "l96_pt", cfg_pt, model_pt)

    loaded_pt = Experiment(tmp_path / "l96_pt").load_forward_operator("last")
    assert loaded_pt.free_parameters is not None
    assert torch.isclose(loaded_pt.free_parameters.forcing, torch.tensor(11.25))
    assert torch.isclose(loaded_pt._sim.forcing, torch.tensor(11.25))

    cfg_coda = _compose("deterministic/coda_l96")
    op_coda = hydra.utils.instantiate(
        cfg_coda.forward_operator,
        parametrization_network=hydra.utils.instantiate(cfg_coda.parametrization_network.network),
    )
    with torch.no_grad():
        for p in op_coda.parametrization_network.parameters():
            p.fill_(0.02)
    _, model_coda = _build_model("deterministic/coda_l96", forward_operator=op_coda)
    _write_run(tmp_path / "l96_coda", cfg_coda, model_coda)

    loaded_coda = load_forward_operator(tmp_path / "l96_coda")
    t0 = torch.arange(5, dtype=torch.float32) * 0.05
    x0 = State(TensorDict({"x": torch.zeros(1, 1, 40)}, batch_size=(1, 1)), time_axis=t0[:1])
    assert torch.allclose(loaded_coda.rollout(t0, x0).fields["x"], op_coda.rollout(t0, x0).fields["x"])


def test_error_handling(tmp_path: Path):
    _, model = _build_model("deterministic/da_l96")
    onnx_da = Assimilator.load(export_onnx(model.network, model.feature_builder, tmp_path / "net.onnx"))

    with pytest.raises(TypeError, match="already backed by ONNX"):
        onnx_da.export_onnx(tmp_path / "again.onnx")
    with pytest.raises(FileNotFoundError):
        Assimilator.load(tmp_path / "missing.onnx")
    with pytest.raises(FileNotFoundError):
        Assimilator.load(tmp_path / "missing.ckpt")

    raw_onnx = tmp_path / "raw.onnx"
    torch.onnx.export(model.network.float().eval(), (torch.zeros(1, 4, 51, 32),), str(raw_onnx), dynamo=False)
    with pytest.raises(ValueError, match="no embedded 'coda'"):
        Assimilator.load(raw_onnx)
    with pytest.raises(ValueError, match="shorter than the inference window"):
        onnx_da.assimilate(_l96_obs(steps=10))
