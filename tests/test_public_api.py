# Geometric Orbit Representatives for Unaligned 3D Tokenization
# Chair of Multimodal Machine Learning, ScaDS.AI Dresden/Leipzig
# Contact: Xiang Chen <xiang.chen@uni-leipzig.de>
# SPDX-License-Identifier: MIT
"""Package-root exports and the README's weight-free Python example."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import orbit_folding
from orbit_folding import checkpoints, geometry, inference

ROOT = Path(__file__).resolve().parents[1]


def test_root_exports_resolve_to_their_defining_functions():
    assert orbit_folding.representative_frame is geometry.representative_frame
    assert orbit_folding.random_rotations is geometry.random_rotations
    assert orbit_folding.load_model is checkpoints.load_model
    assert orbit_folding.encode_observation is inference.encode_observation
    assert orbit_folding.decode_observation is inference.decode_observation
    assert set(orbit_folding.__all__) <= set(dir(orbit_folding))
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        orbit_folding.missing  # noqa: B018


def test_package_import_stays_lightweight():
    code = "import sys, orbit_folding; print('torch' in sys.modules, orbit_folding.__version__)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert result.stdout.split() == ["False", orbit_folding.__version__]


def test_readme_weight_free_example_folds_a_rotated_copy(monkeypatch, capsys):
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "README.md").read_text(encoding="utf-8"), re.S)
    example = next(block for block in blocks if "representative_frame(rotated)" in block)
    monkeypatch.chdir(ROOT)
    torch.manual_seed(0)
    namespace = {}
    exec(compile(example, "README.md", "exec"), namespace)
    a, b = namespace["a"], namespace["b"]
    assert a.dtype == torch.float64 and a.shape == (8192, 3)
    assert torch.allclose(a, b, rtol=0, atol=1e-8 * float(a.abs().max()))
    assert capsys.readouterr().out.startswith("max difference: ")
