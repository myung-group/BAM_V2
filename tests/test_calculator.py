"""race_v2.calculator.RACEv2Calculator (2026-11-30): one ASE calculator class for the JAX and the PyTorch backend.
The JAX backend is the default; ``race_v2.inference.predict.ase_calculator`` is a kept name for it.  The numbers of the
JAX calculator itself are covered by test_predict_stress.py (through the kept name)."""
import importlib.util

import numpy as np
import pytest

from test_periodic import _water_box
from test_predict_stress import _checkpoint, _sheared


def test_backend_choice():
    from race_v2.calculator import pick_backend
    assert pick_backend('ckpt.pkl') == 'jax' and pick_backend('some/folder/ckpt') == 'jax'       # JAX is the default
    assert pick_backend('model.pt') == 'torch' and pick_backend('MODEL.PTH') == 'torch'
    assert pick_backend('model.pt', 'jax') == 'jax' and pick_backend('ckpt.pkl', 'torch') == 'torch'
    assert pick_backend('ckpt.pkl', 'PyTorch') == 'torch' and pick_backend(object()) == 'jax'
    with pytest.raises(ValueError, match="backend must be"):
        pick_backend('ckpt.pkl', 'tensorflow')


def test_kept_name_is_the_unified_calculator(tmp_path, x64):
    import race_v2
    from race_v2.calculator import RACEv2Calculator
    from race_v2.inference.predict import Predictor, ase_calculator
    assert race_v2.RACEv2Calculator is RACEv2Calculator
    ck = _checkpoint(tmp_path, x64=False)
    old, new = ase_calculator(ck), RACEv2Calculator(ck)
    assert type(old) is RACEv2Calculator and old.backend == new.backend == 'jax'
    assert old.predictor.promoted and new.predictor.promoted and new.dtype == 'float64'
    a = _sheared(_water_box(seed=0, n=8, L=6.5), 1)
    b = a.copy(); a.calc, b.calc = old, new
    assert a.get_potential_energy() == b.get_potential_energy()
    assert np.array_equal(a.get_forces(), b.get_forces()) and np.array_equal(a.get_stress(), b.get_stress())
    # the numbers are those of the Predictor
    e, f, s = new.predictor.predict([_sheared(_water_box(seed=0, n=8, L=6.5), 1)], stress=True)
    assert abs(b.get_potential_energy() - e[0]) < 1e-9 and np.allclose(b.get_forces(), f[0]) and np.allclose(b.get_stress(), s[0])
    # dtype / the old x64 argument; a ready Predictor is used as it is
    assert not RACEv2Calculator(ck, dtype='float32', core_exclusion=False).predictor.promoted
    assert not RACEv2Calculator(ck, x64=False, core_exclusion=False).predictor.promoted
    p = Predictor(ck)
    assert RACEv2Calculator(p).predictor is p and ase_calculator(p).predictor is p
    with pytest.raises(ValueError, match="dtype must be"):
        RACEv2Calculator(ck, dtype='float16')


def test_wrong_file_for_the_backend(tmp_path):
    from race_v2.calculator import RACEv2Calculator
    with pytest.raises(ValueError, match="backend='torch'"):
        RACEv2Calculator(tmp_path / 'model.pt', backend='jax')
    with pytest.raises(ValueError, match="race_v2_torch.convert"):
        RACEv2Calculator(tmp_path / 'ckpt.pkl', backend='torch')
    if importlib.util.find_spec('torch') is None:            # a .pt file asks for PyTorch: a clear error without it
        with pytest.raises(ImportError, match="backend 'torch' needs"):
            RACEv2Calculator(tmp_path / 'model.pt')
