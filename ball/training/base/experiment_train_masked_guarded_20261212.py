#!/usr/bin/env python3
"""Prepare group-specific stats and train using all quality-checked starts with same-episode tail padding."""
import argparse, sampling
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from openpi.shared import normalize

HORIZON = 20
BATCH = int(os.environ.get("PI05_BATCH_SIZE", "32"))
EPOCHS = 8


def episodes(root):
    info = json.loads((root / 'meta/info.json').read_text())
    records = [json.loads(line) for line in (root / 'meta/episodes.jsonl').read_text().splitlines()]
    return info, sorted(records, key=lambda r: r['episode_index'])


def collect(root, stats=False):
    info, records = episodes(root)
    selected = []
    offset = 0
    running = {key: normalize.RunningStats() for key in ('state', 'actions')} if stats else None
    for record in records:
        number = record['episode_index']
        path = root / info['data_path'].format(episode_chunk=number // info['chunks_size'], episode_index=number)
        columns = list(sampling.FIELDS)
        if stats:
            columns += ['observation.state', 'action']
        table = pq.read_table(path, columns=columns)
        starts = sampling.starts(table,HORIZON)
        selected.extend((offset + starts).tolist())
        if stats and len(starts):
            state = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
            action = np.asarray(table['action'].to_pylist(), dtype=np.float32)
            running['state'].update(state[starts])
            running['actions'].update(action[np.minimum(starts[:, None] + np.arange(HORIZON)[None, :],len(table)-1)])
        offset += len(table)
    if offset != info['total_frames']:
        raise ValueError(f'Frame count mismatch: {offset} vs {info["total_frames"]}')
    return np.asarray(selected, dtype=np.int64), running


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'train'])
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--assets-base-dir', type=Path, required=True)
    args, train_args = parser.parse_known_args()
    root = args.dataset_root.resolve()
    indices, running = collect(root, stats=args.mode == 'prepare')
    if not len(indices):
        raise ValueError('No valid full action windows')
    assert np.array_equal(indices,np.arange(35122)) and BATCH==256 and EPOCHS==8
    np.save('used.npy',indices)
    print('RTC_ONLY', dict(horizon=20,delay_uniform_inclusive=[0,10],smooth=False,subtask=False,done=False,seed=20261216,
          stats=os.environ['SIM_STATS'],batch=BATCH,steps=1096,include_idle=True,valid_sample_filter=False,tail="loss_mask_only"),flush=True)
    steps_per_epoch = len(indices) // BATCH
    if not steps_per_epoch:
        raise ValueError('Too few valid starts for global batch')
    print(json.dumps({'dataset': str(root), 'frames': json.loads((root / 'meta/info.json').read_text())['total_frames'],
                      'valid_start_windows': len(indices), 'batch_size': BATCH,
                      'steps_per_epoch': steps_per_epoch, 'epochs': EPOCHS,
                      'total_steps': steps_per_epoch * EPOCHS}), flush=True)
    if args.mode == 'prepare':
        destination = args.assets_base_dir / 'pi05_piper_plate_stacking' / args.repo_id
        normalize.save(destination, {key: value.get_statistics() for key, value in running.items()})
        print(f'Wrote {destination}', flush=True)
        return
    import openpi.training.data_loader as loader
    original = loader.create_torch_dataset
    def masked_dataset(data_config, action_horizon, model_config):
        if action_horizon != HORIZON or Path(data_config.dataset_root).resolve() != root:
            raise ValueError('Dataset root or action horizon differs from prepared mask')
        dataset = original(data_config, action_horizon, model_config)
        if int(indices[-1]) >= len(dataset):
            raise ValueError('Mask index exceeds LeRobot dataset length')
        return torch.utils.data.Subset(dataset, indices.tolist())
    loader.create_torch_dataset = masked_dataset
    train_script = Path(__file__).resolve().parent / 'train_pi05_guarded_20261212.py'
    sys.argv = [str(train_script), 'pi05_piper_plate_stacking',
                '--data.repo-id', args.repo_id, '--data.dataset-root', str(root),
                '--assets-base-dir', str(args.assets_base_dir),
                '--batch-size', str(BATCH), '--num-train-steps', str(steps_per_epoch * EPOCHS),
                *train_args]
    runpy.run_path(str(train_script), run_name='__main__')


if __name__ == '__main__':
    main()
