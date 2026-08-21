import os
import random

import numpy as np
import torch

from hmm.reproducibility import seed_everything


def test_same_seed_is_reproducible():
    seed_everything(123)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    first = (random.random(), np.random.rand(), torch.rand(3))
    seed_everything(123)
    second = (random.random(), np.random.rand(), torch.rand(3))
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert torch.equal(first[2], second[2])