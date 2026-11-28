"""RACE v2 (myung-group/BAM_V2): adapters of the ASE mode (registered in adapters/__init__.py).

Two adapters for the same model family, one per implementation in the BAM_V2 repository:

  model_type racev2 (race_v2_torch)   PyTorch port, <BAM_V2>/race_v2_torch/race_v2_torch; model_path = a model file written
                                      by `python -m race_v2_torch.convert --ckpt <ckpt.pkl> --out model.pt`
  model_type racev2_jax (race_v2)     the JAX original, package race_v2; model_path = the training checkpoint .pkl
"""
from __future__ import annotations

import os
import numpy as np
from typing import Optional

from .base import MLIPAdapter


class RACEv2TorchAdapter(MLIPAdapter):
    """
    RACE v2, PyTorch port (race_v2_torch.calculator.RACEv2Calculator).

    `dtype`: float64 (the port's reference precision) or float32. `accel: cueq` runs the edge tensor products with one fused
    cuEquivariance kernel per layer (CUDA only; needs cuequivariance-torch and cuequivariance-ops-torch-cu12), `accel: e3nn`
    (default) with the port's plain PyTorch code. `edge_chunk: K` in mlip_config evaluates the plain edge tensor products in
    chunks of K edges and recomputes them in the backward pass (device memory; 0 = off; not used with cueq). The energy is
    the total energy, the model output plus the per-element E0 of the training config. `core_exclusion: false` switches
    the core exclusion off (default on, as the port's calculator).

    Requires: <BAM_V2>/race_v2_torch on PYTHONPATH (the port is not installed by `pip install -e BAM_V2`), torch, ase.
    """

    def __init__(self, device: str = "cpu", dtype: str = "float64"):
        super().__init__(device, dtype)
        self._calculator = None

    def initialize(self, model_path: Optional[str] = None,
                   model_type: str = "racev2", model_size: str = "",
                   **kwargs) -> bool:
        if not model_path or not os.path.exists(model_path):
            print(f"[RACEv2] ❌ model_path is required and must exist (a race_v2_torch model file .pt): {model_path!r}")
            return False
        try:
            from race_v2_torch.calculator import RACEv2Calculator
            edge_chunk = int(kwargs.get("edge_chunk", 0) or 0)
            if self.accel not in ("e3nn", "cueq"):
                print(f"[RACEv2] ❌ accel must be e3nn or cueq, got {self.accel!r}")
                return False
            dtype = "float32" if str(self.dtype) == "float32" else "float64"
            kernel = "cue" if self.accel == "cueq" else "torch"
            print(f"[RACEv2] Loading: {model_path}  device={self.device}  {dtype}  kernel={kernel}  edge_chunk={edge_chunk}")
            core = str(kwargs.get("core_exclusion", "true")).lower() not in ("false", "0", "no", "off")
            self._calculator = RACEv2Calculator(model_path, device=self.device, edge_chunk=edge_chunk, dtype=dtype,
                                                tp_kernel=kernel, core_exclusion=core)
            print("[RACEv2] ✅ Calculator initialised")
            return True
        except ImportError as e:
            print(f"[RACEv2] ❌ Import error: {e}")
            print("[RACEv2] Put <BAM_V2>/race_v2_torch on PYTHONPATH (git clone https://github.com/myung-group/BAM_V2)")
            return False
        except Exception as e:
            print(f"[RACEv2] ❌ Initialisation error: {e}")
            import traceback; traceback.print_exc()
            return False

    def compute_forces(self, positions: np.ndarray, atom_types: np.ndarray,
                       cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
        if self._calculator is None:
            raise RuntimeError("[RACEv2] Calculator not initialised")
        self._ensure_gpu_resources(atom_types)
        self._sync_before()
        self._update_atoms(self._calculator, self._fill_pinned_positions(positions),
                           atom_types, cell, pbc)
        forces_raw = self._atoms.get_forces()
        self._sync_after()
        return self._fill_pinned_forces(forces_raw)


class RACEv2JaxAdapter(MLIPAdapter):
    """
    RACE v2, JAX original (race_v2.inference.predict.ase_calculator).

    model_path is the training checkpoint (.pkl); the model is rebuilt from the config stored in it. JAX picks its device
    itself (the GPU when jax-cuda is installed): `device` is not used. `dtype: float64` runs a float32-trained model in
    float64 (parameters cast, race_v2's own calculator default); `dtype: float32`, the default of mlip_config, runs it in
    the training precision. `core_exclusion: false` in mlip_config switches the core exclusion off (default on, as the
    calculator of race_v2).

    Requires: race_v2 (pip install -e "BAM_V2[jax]"), and cuequivariance-jax for a checkpoint with tp_backend "cue".
    dsMD must be built with the Python of that environment. With a CUDA build of dsMD, set
    XLA_PYTHON_CLIENT_PREALLOCATE=false so that JAX does not take 75 % of the device memory at start-up.
    """

    def __init__(self, device: str = "cpu", dtype: str = "float32"):
        super().__init__(device, dtype)
        self._calculator = None

    def initialize(self, model_path: Optional[str] = None,
                   model_type: str = "racev2_jax", model_size: str = "",
                   **kwargs) -> bool:
        if not model_path or not os.path.exists(model_path):
            print(f"[RACEv2-JAX] ❌ model_path is required and must exist (a race_v2 checkpoint .pkl): {model_path!r}")
            return False
        try:
            import jax
            from race_v2.inference.predict import ase_calculator
            core = str(kwargs.get("core_exclusion", "true")).lower() not in ("false", "0", "no", "off")
            print(f"[RACEv2-JAX] Loading: {model_path}  jax {jax.__version__}  devices={jax.devices()}  dtype={self.dtype}"
                  f"  core_exclusion={core}")
            self._calculator = ase_calculator(model_path, x64=(str(self.dtype) == "float64"), core_exclusion=core)
            print("[RACEv2-JAX] ✅ Calculator initialised")
            return True
        except ImportError as e:
            print(f"[RACEv2-JAX] ❌ Import error: {e}")
            print('[RACEv2-JAX] Install with: git clone https://github.com/myung-group/BAM_V2 && pip install -e "BAM_V2[jax]"')
            return False
        except Exception as e:
            print(f"[RACEv2-JAX] ❌ Initialisation error: {e}")
            import traceback; traceback.print_exc()
            return False

    def compute_forces(self, positions: np.ndarray, atom_types: np.ndarray,
                       cell: np.ndarray, pbc: np.ndarray) -> np.ndarray:
        if self._calculator is None:
            raise RuntimeError("[RACEv2-JAX] Calculator not initialised")
        # no torch here: the base class's pinned buffers and CUDA stream are torch objects
        self._update_atoms(self._calculator, positions, atom_types, cell, pbc)
        return np.ascontiguousarray(self._atoms.get_forces(), dtype=np.float64)


# model_type names of mlip_config for the RACE v2 adapters (ADAPTER_REGISTRY of __init__.py takes them with one line)
RACEV2_ADAPTERS = {
    "racev2":        RACEv2TorchAdapter,   # RACE v2 (BAM_V2): PyTorch port race_v2_torch
    "race_v2_torch": RACEv2TorchAdapter,
    "racev2_jax":    RACEv2JaxAdapter,     # RACE v2 (BAM_V2): the JAX original race_v2
    "race_v2":       RACEv2JaxAdapter,
}
