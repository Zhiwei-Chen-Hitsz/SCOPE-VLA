import numpy as np
FIELDS=['training.finite_sample','training.camera_sync']
def starts(table,horizon=20):
    assert horizon==20
    finite,sync=[np.asarray(table[k].to_pylist(),bool).reshape(-1) for k in FIELDS]
    assert (finite & sync).all()
    return np.flatnonzero(finite & sync)
