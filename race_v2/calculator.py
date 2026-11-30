"""ASE calculator of the RACE v2 models: one class for both backends (2026-11-30).

    from race_v2 import RACEv2Calculator
    atoms.calc = RACEv2Calculator('ckpt.pkl')                               # JAX (the default backend)
    atoms.calc = RACEv2Calculator('model.pt')                               # a .pt / .pth file -> PyTorch
    atoms.calc = RACEv2Calculator('model.pt', dtype='float32', tp_kernel='cue')
    atoms.get_potential_energy(); atoms.get_forces(); atoms.get_stress()

The backend is JAX unless the model is a PyTorch file (``.pt`` / ``.pth``, made by ``python -m race_v2_torch.convert``) or
``backend='torch'`` is given.  Both backends have the same defaults, so that a benchmark script that only builds the
calculator gets one definition of the model for every task:

  * ``dtype='float64'``: float64, also for a float32-trained checkpoint (the thermal conductivity needs it: kappa SRME
    0.229 in float64, 0.861 in float32 for RACE v2.0, docs/inference_precision.md).  ``'float32'``: float32 with the
    PyTorch backend, the training precision of the checkpoint with the JAX backend.
  * ``core_exclusion=True``: on (the specification stored with the model, else the table of the v2.1 training data).
    ``False``: off; a dict: that specification.

Energy, free_energy, forces and stress (Voigt (6,), eV/Å^3, ASE sign; for a periodic model and a cell periodic in all
three directions, otherwise asking for it raises PropertyNotImplementedError) come from both backends; ``charges``
(RACE_LR) from JAX only, ``energies`` (per atom) from PyTorch only.

This module imports neither JAX nor PyTorch: the chosen backend is imported when the calculator is built, so the same
script runs in an environment that has only one of them.  ``race_v2.inference.predict.ase_calculator`` is a kept name
for ``RACEv2Calculator(..., backend='jax')``; the JAX calculation is defined here only.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import warnings

import numpy as np
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes

BACKENDS = {'jax': 'jax', 'torch': 'torch', 'pytorch': 'torch'}
TORCH_SUFFIXES = ('.pt', '.pth')
_TORCH_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), 'race_v2_torch')


def pick_backend(model, backend=None) -> str:
    """'jax' or 'torch'.  An explicit ``backend`` wins; else a .pt / .pth path or a torch module -> 'torch'; else 'jax'."""
    if backend is not None:
        try:
            return BACKENDS[str(backend).lower()]
        except KeyError:
            raise ValueError(f"backend must be 'jax' or 'torch', not {backend!r}") from None
    if isinstance(model, (str, os.PathLike)):
        return 'torch' if os.fspath(model).lower().endswith(TORCH_SUFFIXES) else 'jax'
    return 'torch' if type(model).__module__.split('.')[0] in ('race_v2_torch', 'racev2_torch', 'torch') else 'jax'


def _torch_calculator_class():
    """race_v2_torch.calculator.RACEv2Calculator.  race_v2_torch is its own project folder (<repo>/race_v2_torch): when
    it is not on the path, that folder of this repository is added."""
    try:
        return importlib.import_module('race_v2_torch.calculator').RACEv2Calculator
    except ModuleNotFoundError as e:
        if e.name not in ('race_v2_torch', 'race_v2_torch.calculator'):
            raise ImportError(f"backend 'torch' needs PyTorch and the packages of race_v2_torch ({e})") from e
        if not os.path.isfile(os.path.join(_TORCH_FOLDER, 'race_v2_torch', 'calculator.py')):
            raise ImportError("backend 'torch' needs the race_v2_torch package: put <BAM_V2>/race_v2_torch on PYTHONPATH") from e
    sys.path.insert(0, _TORCH_FOLDER)
    for name in [m for m in sys.modules if m == 'race_v2_torch' or m.startswith('race_v2_torch.')]:
        del sys.modules[name]                      # the repository root alone gives an empty namespace package of this name
    importlib.invalidate_caches()
    try:
        return importlib.import_module('race_v2_torch.calculator').RACEv2Calculator
    except ModuleNotFoundError as e:
        raise ImportError(f"backend 'torch' needs PyTorch and the packages of race_v2_torch ({e})") from e


class RACEv2Calculator(Calculator):
    """ASE calculator of a RACE v2 model on the JAX (default) or the PyTorch backend; see the module docstring.

    model: a checkpoint (.pkl, JAX) or a converted model file (.pt, PyTorch); a ready Predictor (JAX) or RACEv2 module
        (PyTorch) is used as it is.
    backend: None (by the model, JAX unless it is a .pt / .pth file), 'jax' or 'torch'.
    dtype, core_exclusion: see the module docstring.  x64 (old JAX argument): True / False = dtype 'float64' / 'float32'.
    device: PyTorch only, 'cuda' or 'cpu' (None: 'cuda' when there is one).  JAX chooses its device itself (JAX_PLATFORMS).
    Other keywords go to the backend: race_v2.inference.predict.Predictor (JAX: species_refit, batch_size, max_atoms,
    config) or race_v2_torch.calculator.RACEv2Calculator (PyTorch: tp_kernel, jax_compat, e0, edge_chunk, remat_layers).

    Attributes: backend ('jax' / 'torch'); predictor (JAX); torch_calculator and model (PyTorch)."""

    def __init__(self, model, backend=None, dtype: str = 'float64', core_exclusion=True, device=None, x64=None, **kw):
        super().__init__()
        if x64 is not None:
            dtype = 'float64' if x64 else 'float32'
        if dtype not in ('float64', 'float32'):
            raise ValueError("dtype must be 'float64' or 'float32'")
        self.backend = pick_backend(model, backend)
        self.dtype = dtype
        is_path = isinstance(model, (str, os.PathLike))
        is_torch_file = is_path and os.fspath(model).lower().endswith(TORCH_SUFFIXES)
        if self.backend == 'jax':
            if is_torch_file:
                raise ValueError(f"{model}: a PyTorch model file; use backend='torch' (the JAX backend reads the .pkl checkpoint)")
            if importlib.util.find_spec('jax') is None:
                raise ImportError("backend 'jax' needs JAX, which is not installed here; a converted model (.pt) runs "
                                  "with backend='torch'")
            from race_v2.inference.predict import Predictor
            self.predictor = model if isinstance(model, Predictor) else Predictor(
                model, x64=(dtype == 'float64'), core_exclusion=core_exclusion, **kw)
            if device is not None:
                import jax
                if (str(device).split(':')[0] == 'cuda') != (jax.default_backend() == 'gpu'):
                    warnings.warn(f"device={device!r} is not used by the JAX backend, which runs on "
                                  f"{jax.default_backend()} (set JAX_PLATFORMS to change it)", stacklevel=2)
            self.implemented_properties = ['energy', 'free_energy', 'forces', 'stress', 'charges']
        else:
            if is_path and not is_torch_file:
                raise ValueError(f"{model}: the PyTorch backend reads a converted model file (.pt): "
                                 "python -m race_v2_torch.convert --ckpt <ckpt.pkl> --out <model.pt>")
            cls = _torch_calculator_class()
            if device is None:
                import torch
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.torch_calculator = cls(model, device=device, dtype=dtype, core_exclusion=core_exclusion, **kw)
            self.model = self.torch_calculator.model
            self.device = device
            self.implemented_properties = list(self.torch_calculator.implemented_properties)

    def calculate(self, atoms=None, properties=('energy',), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if atoms is None:
            atoms = self.atoms
        if self.backend == 'torch':
            self.torch_calculator.calculate(atoms, properties, system_changes)
            self.results = dict(self.torch_calculator.results)
            return
        # JAX.  The Atoms object carries info['charge'] / ['spin'] / fragment data under the config's key names.
        a = self.atoms.copy()
        a.info.update(atoms.info)
        e, f, s = self.predictor.predict([a], stress=True)
        self.results = {'energy': float(e[0]), 'free_energy': float(e[0]), 'forces': f[0]}
        if np.all(np.isfinite(s[0])):
            self.results['stress'] = s[0]
        elif 'stress' in properties:
            raise PropertyNotImplementedError(
                'stress needs a model built with periodic true and a cell periodic in all three directions')
        if 'charges' in properties:
            self.results['charges'] = self.predictor.charges([a])[0]
