import dataclasses, os, json
import functools
import logging
import platform
import signal
import time
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        act, aux = jnp.mean(chunked_loss[...,0]), jnp.mean(chunked_loss[...,1])
        lam = float(os.environ["SIM_LAMBDA"])
        total = aux if lam < 0 else (act if lam == 0 else act + lam*aux)
        return total, (act,aux)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss,(act,aux)), grads = nnx.value_and_grad(loss_fn, has_aux=True, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss, "action_loss":act, "state_loss":aux, "point_rms_mm":10*jnp.sqrt(aux),
        "weighted_aux":max(0.,float(os.environ["SIM_LAMBDA"]))*aux,
        "lr":config.lr_schedule.create()(state.step),
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    # Keep the last good parameters and optimizer state if this update fails.
    # The host will stop and save a diagnostic checkpoint, not train through NaNs.
    valid = jnp.all(jnp.stack([jnp.isfinite(value) for value in info.values()]))
    new_state = jax.lax.cond(valid, lambda _: new_state, lambda _: state, operand=None)
    return new_state, info


def main(config: _config.TrainConfig):
    from pathlib import Path as _Path
    import openpi.models.pi0 as actual
    assert _Path(actual.__file__).resolve()==_Path('openpi/models/pi0.py').resolve()
    assert config.model.pi05 and config.model.action_horizon==20 and config.num_train_steps==1096
    print('EFFECTIVE_CONFIG',config,flush=True)
    _Path('config.txt').write_text(str(config))
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    import hashlib
    print("BATCH_SHA",hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in jax.tree.leaves(batch))).hexdigest(),flush=True)
    for path, value in jax.tree_util.tree_flatten_with_path(batch)[0]:
        value = np.asarray(jax.device_get(value))
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Non-finite input at {path}")
        logging.info("Input %s: range [%s, %s]", path, value.min(), value.max())
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    requested_save = False
    requested_stop = False

    def checkpoint_signal(signum, _frame):
        nonlocal requested_save, requested_stop
        requested_save = True
        requested_stop = requested_stop or signum in (signal.SIGINT, signal.SIGTERM)

    # SIGUSR1 saves and continues; SIGINT/SIGTERM save and exit after a safe step.
    for signum in (signal.SIGUSR1, signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, checkpoint_signal)

    infos = []
    data_seconds = 0.0
    image_bounds = jax.jit(lambda images: {
        key: (jnp.min(value), jnp.max(value), jnp.all(jnp.isfinite(value)))
        for key, value in images.items()
    })
    for step in pbar:
        pre_actions = np.asarray(jax.device_get(batch[1]))
        pre_state = np.asarray(jax.device_get(batch[0].state))
        if (not np.isfinite(pre_actions).all() or not np.isfinite(pre_state).all()
                or float(np.max(np.abs(pre_actions))) > 10.0):
            logging.error("Invalid action/state input before step %d", step)
            raise FloatingPointError(f"Invalid action/state input before step {step}")
        bounds = jax.device_get(image_bounds(batch[0].images))
        bad_images = {
            key: values for key, values in bounds.items()
            if not bool(values[2]) or float(values[0]) < -1.0001 or float(values[1]) > 1.0001
        }
        if bad_images:
            failed_batch = {
                jax.tree_util.keystr(path): np.asarray(jax.device_get(value))
                for path, value in jax.tree_util.tree_flatten_with_path(batch)[0]
            }
            host_batch = getattr(data_loader, "last_host_batch", lambda: None)()
            if host_batch is not None:
                failed_batch.update({
                    "host" + jax.tree_util.keystr(path): np.asarray(value)
                    for path, value in jax.tree_util.tree_flatten_with_path(host_batch)[0]
                })
            np.savez_compressed(config.checkpoint_dir / f"invalid_input_{step}_{time.time_ns()}.npz", **failed_batch)
            if step not in checkpoint_manager.all_steps():
                _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            checkpoint_manager.wait_until_finished()
            raise FloatingPointError(f"Image outside [-1, 1] before training step {step}: {bad_images}")
        compute_start = time.perf_counter()
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        host_info = jax.device_get(info)
        compute_seconds = time.perf_counter() - compute_start
        if not all(np.isfinite(value).all() for value in host_info.values()):
            failed_batch = {
                jax.tree_util.keystr(path): np.asarray(jax.device_get(value))
                for path, value in jax.tree_util.tree_flatten_with_path(batch)[0]
            }
            host_batch = getattr(data_loader, "last_host_batch", lambda: None)()
            if host_batch is not None:
                failed_batch.update({
                    "host" + jax.tree_util.keystr(path): np.asarray(value)
                    for path, value in jax.tree_util.tree_flatten_with_path(host_batch)[0]
                })
            np.savez_compressed(config.checkpoint_dir / f"failed_batch_{step}_{time.time_ns()}.npz", **failed_batch)
            if step not in checkpoint_manager.all_steps():
                _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            checkpoint_manager.wait_until_finished()
            raise FloatingPointError(f"Non-finite training metrics at step {step}: {host_info}")
        with open(os.environ["SIM_RUN"]+".jsonl","a") as fd:
            print(json.dumps(dict(step=step,compute=compute_seconds,data=data_seconds,**{k:float(v) for k,v in host_info.items()})),file=fd)
        if os.environ["SIM_RUN"] in ("gradA","gradB","pilotB"):
            return
        if step >= 10 and float(host_info["action_loss"]) > 0.20:
            logging.error("Abnormal finite loss %.8f at step %d; stopping without saving the updated state", float(host_info["loss"]), step)
            raise FloatingPointError(f"Abnormal finite loss at step {step}: {host_info['loss']}")
        infos.append({
            **info,
            "compute_seconds": np.asarray(compute_seconds, dtype=np.float32),
            "data_seconds": np.asarray(data_seconds, dtype=np.float32),
        })
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            logging.info("Step %d: %s", step, info_str)
            wandb.log(reduced_info, step=step)
            infos = []
        if os.environ["SIM_RUN"].startswith("smoke") and step==4:
            requested_save = requested_stop = True
        if requested_save or (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)
            requested_save = False
        if requested_stop:
            logging.info("Graceful stop requested; saved state after step %d", step)
            break

        data_start = time.perf_counter()
        batch = next(data_iter)
        data_seconds = time.perf_counter() - data_start

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
