from pathlib import Path
def make_policy(checkpoint,prompt):
 import jax.numpy as jnp
 from openpi.models.pi0_config import Pi0Config
 from openpi.models import model
 from openpi.policies.policy import Policy
 from openpi.training.config import ModelTransformFactory
 from openpi.shared import normalize
 from openpi import transforms
 from piper_policy import PiperInputs,PiperOutputs
 cfg=Pi0Config(pi05=True,action_horizon=20,dtype='float32')
 stats_files=list((checkpoint/'assets').rglob('norm_stats.json'))
 if len(stats_files)!=1:raise ValueError('Require exactly one norm_stats.json per checkpoint')
 stats=normalize.load(stats_files[0].parent)
 loaded=cfg.load(model.restore_params(checkpoint/'params',dtype=jnp.float32))
 mt=ModelTransformFactory(default_prompt=prompt)(cfg)
 return Policy(loaded,transforms=[PiperInputs(cfg.model_type),transforms.Normalize(stats,use_quantiles=True),*mt.inputs],output_transforms=[*mt.outputs,transforms.Unnormalize(stats,use_quantiles=True),PiperOutputs()],sample_kwargs={'num_steps':10}),stats_files[0]
