"""Piper canonical 7-vector (rad, m) <-> ordered USD 9-vector (rad, m)."""
import json
from pathlib import Path
import numpy as np

NAMES = tuple(f'joint{i}' for i in range(1,7)) + ('gripper','gripper_joint1','gripper_joint2')

def checked(a, n):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 0 or a.shape[-1] != n or not np.isfinite(a).all():
        raise ValueError(f'Expected finite (...,{n}) array')
    return a

class PiperMap:
    def __init__(self, config):
        if not isinstance(config, dict):
            config = json.loads(Path(config).read_text(encoding='utf8'))
        if config['schema'] != 'piper-direct-v1' or tuple(config['usd_order']) != NAMES:
            raise ValueError('Unexpected schema or joint order')
        self.offset = checked(config['offset_rad'],6).copy()
        self.sign = checked(config['sign'],6).copy()
        self.x,self.y = np.array(config['opening_to_gap_m'],float).T.copy()
        if (self.offset.shape != (6,) or self.sign.shape != (6,) or not np.all(abs(self.sign)==1)
            or len(self.x)<2 or not np.all(np.isfinite([self.x,self.y]))
            or not np.all(np.diff([self.x,self.y],axis=1)>0)):
            raise ValueError('Invalid calibration')

    def gap(self, opening):
        g = np.asarray(opening,dtype=float)
        if not np.isfinite(g).all() or np.any(g<self.x[0]) or np.any(g>self.x[-1]):
            raise ValueError('Opening outside calibration, no clipping')
        return np.interp(g,self.x,self.y)

    def to_sim(self, real):
        q = checked(real,7)
        half = self.gap(q[...,6:7])/2
        return np.concatenate([q[...,:6]*self.sign+self.offset,q[...,6:7],half,-half],axis=-1)

    def to_real(self, sim, *, actual=False):
        """Canonical telemetry only. actual=True allows contact-deflected slides."""
        q = checked(sim,9)
        out = np.concatenate([(q[...,:6]-self.offset)*self.sign,q[...,6:7]],axis=-1)
        if not actual and not np.allclose(self.to_sim(out)[...,7:],q[...,7:],atol=1e-7,rtol=0):
            raise ValueError('Slave slides inconsistent with master, check order or contact')
        return out
