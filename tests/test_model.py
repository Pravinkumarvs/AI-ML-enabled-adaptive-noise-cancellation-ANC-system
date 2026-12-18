import numpy as np
import pytest

from anc import ANCConfig, data

tf = pytest.importorskip("tensorflow")
from anc.model import build_model  # noqa: E402

CFG = ANCConfig()


def test_model_shapes_and_size():
    m = build_model(CFG)
    out = m(np.zeros((2, CFG.context, CFG.n_bins, 2), np.float32))
    assert out["spp"].shape == (2, CFG.n_bands) and out["cls"].shape == (2, 3)
    assert m.count_params() < 150_000   # must stay Pi-friendly


def test_dataset_shapes_and_labels():
    d = data.build_dataset(CFG, 3, 5, np.random.default_rng(0), 2.0, verbose=False)
    assert d["X"].shape == (15, CFG.context, CFG.n_bins, 2)
    assert d["spp"].shape == (15, CFG.n_bands) and 0 <= d["spp"].min() and d["spp"].max() <= 1
    assert set(np.unique(d["cls"])) <= {0, 1, 2}
