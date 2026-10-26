"""Register Hydra schemas for the installed PyTorch and Lightning classes.

Config names follow the previous mdml-tools catalog: snake_case class name plus ``_base``. Group names follow the module
the class lives in, with the names existing yaml already selects (``convolution``, ``activation``, ``batch_norm``,
``pooling``, ``optimizer``, ``trainer``, ``lightning_callback``).
"""

import importlib
import inspect
import pkgutil
import re
from collections.abc import Iterable

import pytorch_lightning
import pytorch_lightning.callbacks
import torch.nn.modules
import torch.optim
from hydra.conf import ConfigStore
from hydra_zen import builds

# torch.nn submodule -> Hydra group used by the existing yaml files.
_NN_GROUP_ALIASES = {
    "conv": "convolution",
    "batchnorm": "batch_norm",
    "instancenorm": "instance_norm",
    "pixelshuffle": "pixel_shuffle",
    "channelshuffle": "channel_shuffle",
}


def _to_snake_case(name: str) -> str:
    """Convert a class name the same way the mdml-tools catalog did."""
    name = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
    name = re.sub("__([A-Z])", r"_\1", name)
    name = re.sub("([a-z0-9])([A-Z])", r"\1_\2", name)
    return name.lower()


def _config_name(cls: type) -> str:
    return _to_snake_case(cls.__name__) + "_base"


def _required_arg_defaults(cls: type) -> dict:
    """Give required constructor arguments a ``None`` default so a schema can be stored.

    Layer factories fill those arguments later. ``Adam`` is stored with ``params=None`` and ``configure_optimizers``
    overrides ``params`` at instantiation.
    """
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return {}
    defaults = {}
    for name, param in signature.parameters.items():
        if name == "self":
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is inspect.Parameter.empty:
            defaults[name] = None
    return defaults


def _build(cls: type, *, partial: bool):
    return builds(
        cls,
        populate_full_signature=True,
        zen_partial=partial,
        **_required_arg_defaults(cls),
    )


def _store(cs: ConfigStore, cls: type, group: str, *, partial: bool, seen: set[tuple[str, str]]) -> None:
    name = _config_name(cls)
    if (group, name) in seen:
        return
    node = _build(cls, partial=partial)
    cs.store(name=name, node=node, group=group)
    seen.add((group, name))


def _classes_defined_in(module) -> Iterable[type]:
    for name, obj in vars(module).items():
        if name.startswith("_") or not isinstance(obj, type):
            continue
        if obj.__module__ != module.__name__:
            continue
        yield obj


def _walk_package(package) -> Iterable[type]:
    yield from _classes_defined_in(package)
    package_path = getattr(package, "__path__", None)
    if package_path is None:
        return
    for info in pkgutil.walk_packages(package_path, prefix=package.__name__ + "."):
        try:
            module = importlib.import_module(info.name)
        except Exception:
            continue
        yield from _classes_defined_in(module)


def _nn_group(cls: type) -> str | None:
    prefix = "torch.nn.modules."
    if not cls.__module__.startswith(prefix):
        return None
    head = cls.__module__.removeprefix(prefix).split(".", maxsplit=1)[0]
    return _NN_GROUP_ALIASES.get(head, head)


def register_installed_schemas(cs: ConfigStore) -> None:
    """Store schemas for installed ``torch.nn``, optimizers, the Trainer, and Lightning callbacks."""
    seen: set[tuple[str, str]] = set()

    # ``_partial_`` stays false. A network yaml sets it true when it needs a callable,
    # and leaves it false when Hydra should build a finished module such as a head convolution.
    for cls in _walk_package(torch.nn.modules):
        group = _nn_group(cls)
        if group is None:
            continue
        try:
            _store(cs, cls, group, partial=False, seen=seen)
        except Exception:
            continue

    for name in getattr(torch.optim, "__all__", []):
        cls = getattr(torch.optim, name)
        if not isinstance(cls, type) or not issubclass(cls, torch.optim.Optimizer):
            continue
        if cls is torch.optim.Optimizer:
            continue
        try:
            _store(cs, cls, "optimizer", partial=False, seen=seen)
        except Exception:
            continue

    try:
        _store(cs, pytorch_lightning.Trainer, "trainer", partial=False, seen=seen)
    except Exception:
        pass

    for cls in _walk_package(pytorch_lightning.callbacks):
        if cls is pytorch_lightning.callbacks.Callback:
            continue
        group = f"lightning_callback/{_to_snake_case(cls.__name__)}"
        try:
            _store(cs, cls, group, partial=False, seen=seen)
        except Exception:
            continue
