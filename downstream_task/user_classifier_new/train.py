#!/usr/bin/env python3
"""Run one percentage/condition from YAML, one independent fold per GPU."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import yaml

from data_utils import (discover_folds, load_config, metrics, prepare_fold,
                        write_excel, write_json)


def seed_everything(seed, deterministic):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True)


def autocast_context(device, precision):
    import torch
    dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=precision != 'fp32')


def resolve_precision(device, requested):
    import torch
    if device.type == 'cpu':
        if requested not in ('auto', 'fp32'):
            raise ValueError('CPU execution supports precision=auto or fp32.')
        return 'fp32'
    if requested == 'auto':
        return 'bf16' if torch.cuda.is_bf16_supported() else 'fp16'
    if requested == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('Requested bf16 is not supported on this GPU.')
    return requested


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if hasattr(v, 'to') else v for k, v in batch.items()}


def evaluate(model, loader, device, precision):
    import torch
    import torch.nn.functional as F
    model.eval()
    ids, labels, probabilities, loss_sum = [], [], [], 0.0
    with torch.inference_mode():
        for inputs, target, accounts in loader:
            target = target.to(device)
            with autocast_context(device, precision):
                logits = model(**move_batch(inputs, device))
            loss_sum += F.cross_entropy(logits.float(), target, reduction='sum').item()
            probabilities.extend(torch.softmax(logits.float(), dim=-1).cpu().tolist())
            labels.extend(target.cpu().tolist())
            ids.extend(accounts)
    probabilities = np.asarray(probabilities)
    predicted = probabilities.argmax(axis=1).tolist()
    result = metrics(labels, predicted)
    result['loss'] = loss_sum / len(labels)  # unweighted, real-only validation loss
    return result, ids, labels, predicted, probabilities


def optimizer_groups(model, cfg):
    groups = {}
    t = cfg['training']
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        encoder = name.startswith('encoder.')
        decay = parameter.ndim > 1 and not name.endswith('bias')
        key = (encoder, decay)
        groups.setdefault(key, []).append(parameter)
    return [{'params': parameters,
             'lr': t['encoder_lr'] if encoder else t['head_lr'],
             'weight_decay': t['weight_decay'] if decay else 0.0}
            for (encoder, decay), parameters in groups.items()]


def train_fold(config_path, fold_index, device_name):
    # Must be set before importing torch/creating a CUDA context.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    cfg = load_config(config_path)
    os.environ['OMP_NUM_THREADS'] = str(cfg['runtime']['cpu_threads_per_worker'])
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from model import UserClassifier, UserCollator, UserDataset

    torch.set_num_threads(cfg['runtime']['cpu_threads_per_worker'])
    device = torch.device(device_name)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    d, t, p = (cfg[x] for x in ('data', 'training', 'paths'))
    fold = discover_folds(cfg)[fold_index]
    out = Path(p['output_dir']) / fold.name
    out.mkdir(exist_ok=True)
    seed = t['seed'] + fold_index
    seed_everything(seed, t['deterministic'])
    train, validation, test, weights, metadata = prepare_fold(fold, cfg, seed)
    precision = resolve_precision(device, t['precision'])
    metadata.update({'seed': seed, 'precision': precision, 'device': device_name})
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        metadata.update({'gpu_name': properties.name, 'gpu_memory_gib': properties.total_memory / 2**30})
    write_json(out / 'data_metadata.json', metadata)
    pd.DataFrame([{'account_id': u.account_id, 'label': u.label} for u in validation]).to_csv(
        out / 'validation_users.tsv', sep='\t', index=False)
    pd.DataFrame([{'account_id': u.account_id, 'label': u.label} for u in train]).to_csv(
        out / 'training_users.tsv', sep='\t', index=False)
    print(f'{fold.name}: {metadata}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(p['tokenizer_name_or_path'],
                                              revision=cfg['model']['revision'], cache_dir=p['cache_dir'])
    tokenizer.save_pretrained(out / 'tokenizer')
    collator = UserCollator(tokenizer, d['max_length'])
    train_data = UserDataset(train, d, seed, training=True)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=t['batch_size'], shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0,
                              pin_memory=device.type == 'cuda')
    validation_loader = DataLoader(UserDataset(validation, d, seed), batch_size=t['eval_batch_size'],
                                   collate_fn=collator, num_workers=0, pin_memory=device.type == 'cuda')
    model = UserClassifier(cfg).to(device)
    model.encoder.config.save_pretrained(out / 'encoder_config')
    optimizer = torch.optim.AdamW(optimizer_groups(model, cfg))
    accumulation = t['gradient_accumulation_steps']
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = updates_per_epoch * t['epochs']
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * t['warmup_ratio']), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
    class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
    best, best_epoch, bad_epochs = None, 0, 0
    history = []
    minimize = t['selection_metric'] in ('mae', 'loss')
    for epoch in range(1, t['epochs'] + 1):
        started = time.monotonic()
        train_data.epoch = epoch
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total, examples_seen = 0.0, 0
        for step, (inputs, target, _) in enumerate(train_loader):
            target = target.to(device)
            # Normalize by users in this accumulation window, including the final
            # partial batch/window. Do not normalize weights per microbatch: that
            # would cancel the class weight when batch_size=1.
            window_start = (step // accumulation) * accumulation
            users_in_window = min(accumulation * t['batch_size'],
                                  len(train_data) - window_start * t['batch_size'])
            with autocast_context(device, precision):
                logits = model(**move_batch(inputs, device))
            losses = F.cross_entropy(logits.float(), target, reduction='none') * class_weight[target]
            if not torch.isfinite(losses).all():
                raise RuntimeError('Non-finite training loss; try precision=fp32 or a lower learning rate.')
            scaler.scale(losses.sum() / users_in_window).backward()
            loss_total += losses.detach().sum().item()
            examples_seen += len(target)
            if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t['max_grad_norm'])
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        val_result, *_ = evaluate(model, validation_loader, device, precision)
        score = val_result[t['selection_metric']]
        improved = (best is None or (score < best - t['min_delta'] if minimize
                                     else score > best + t['min_delta']))
        if improved:
            best, best_epoch, bad_epochs = score, epoch, 0
            # A single best checkpoint is retained per fold. Not a resume checkpoint.
            temporary = out / 'best.pt.tmp'
            torch.save({'state_dict': model.state_dict(), 'config': cfg,
                        'best_epoch': best_epoch, 'selection_score': best}, temporary)
            temporary.replace(out / 'best.pt')
        else:
            bad_epochs += 1
        row = {'epoch': epoch, 'train_loss': loss_total / examples_seen,
               'validation_loss': val_result['loss'], 'validation_macro_f1': val_result['macro_f1'],
               'validation_mae': val_result['mae'], 'validation_rmse': val_result['rmse'],
               'seconds': time.monotonic() - started, 'improved': improved}
        history.append(row)
        pd.DataFrame(history).to_csv(out / 'history.tsv', sep='\t', index=False)
        print(json.dumps(row), flush=True)
        if bad_epochs >= t['patience']:
            print(f'Early stopping at epoch {epoch}; best epoch {best_epoch}.', flush=True)
            break
    # Test evaluation occurs once, after model selection on real-only validation.
    checkpoint = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    del checkpoint
    test_loader = DataLoader(UserDataset(test, d, seed), batch_size=t['eval_batch_size'],
                             collate_fn=collator, num_workers=0, pin_memory=device.type == 'cuda')
    result, ids, actual, predicted, probabilities = evaluate(model, test_loader, device, precision)
    predictions = pd.DataFrame({'account_id': ids, 'label': actual, 'prediction': predicted})
    for label in range(6):
        predictions[f'probability_{label}'] = probabilities[:, label]
    predictions.to_csv(out / 'predictions.tsv', sep='\t', index=False)
    from sklearn.metrics import classification_report, confusion_matrix
    report = classification_report(actual, predicted, labels=list(range(6)), zero_division=0, digits=4)
    (out / 'classification_report.txt').write_text(report, encoding='utf-8')
    pd.DataFrame(confusion_matrix(actual, predicted, labels=list(range(6))),
                 index=range(6), columns=range(6)).to_csv(out / 'confusion_matrix.tsv', sep='\t')
    result.update({'fold': fold.name, 'best_epoch': best_epoch, 'selection_score': best,
                   'metadata': metadata})
    write_json(out / 'result.json', result)
    print(report, flush=True)
    print(f'MAE={result["mae"]:.6f}; RMSE={result["rmse"]:.6f}', flush=True)


def launch(config_path, check_only=False):
    cfg = load_config(config_path)
    folds = discover_folds(cfg)
    # Fail data checks before starting any expensive training job.
    metadata = []
    for index, fold in enumerate(folds):
        _, _, _, _, info = prepare_fold(fold, cfg, cfg['training']['seed'] + index)
        metadata.append(info)
        print(f'Checked {fold.name}: train={info["n_train"]}, validation={info["n_validation"]}, '
              f'test={info["n_test"]}', flush=True)
    if check_only:
        print('All data/configuration checks passed. No model was loaded.', flush=True)
        return
    import torch
    devices = cfg['runtime']['devices']
    for name in devices:
        if name.startswith('cuda:') and (not torch.cuda.is_available()
                                         or int(name.split(':')[1]) >= torch.cuda.device_count()):
            raise ValueError(f'{name} is unavailable. Check the Slurm allocation and CUDA_VISIBLE_DEVICES.')
    out = Path(cfg['paths']['output_dir'])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {out}. Choose a new paths.output_dir.')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    write_json(out / 'preflight.json', dict(zip([p.name for p in folds], metadata)))
    versions = {}
    for package in ('torch', 'transformers', 'numpy', 'pandas', 'scikit-learn', 'openpyxl', 'PyYAML'):
        versions[package] = importlib.metadata.version(package)
    versions['python'] = sys.version
    versions['cuda_visible_devices'] = os.environ.get('CUDA_VISIBLE_DEVICES')
    versions['slurm_job_id'] = os.environ.get('SLURM_JOB_ID')
    write_json(out / 'versions.json', versions)
    # Retain the exact implementation with each experiment.
    import shutil
    source = out / 'source'
    source.mkdir()
    for name in ('train.py', 'model.py', 'data_utils.py'):
        shutil.copy2(Path(__file__).parent / name, source / name)
    pending = list(range(len(folds)))
    active = {}
    try:
        while pending or active:
            for slot, device in enumerate(devices):
                if slot in active or not pending:
                    continue
                index = pending.pop(0)
                fold_out = out / folds[index].name
                fold_out.mkdir()
                log = (fold_out / 'training.log').open('w', encoding='utf-8')
                env = os.environ.copy()
                env['PYTHONHASHSEED'] = str(cfg['training']['seed'] + index)
                env['TOKENIZERS_PARALLELISM'] = 'false'
                env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
                env['OMP_NUM_THREADS'] = str(cfg['runtime']['cpu_threads_per_worker'])
                process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                            '--config', str(Path(config_path).resolve()),
                                            '--worker-fold', str(index), '--worker-device', device],
                                           stdout=log, stderr=subprocess.STDOUT, env=env)
                active[slot] = (process, log, index)
                print(f'Started {folds[index].name} on {device}; log: {fold_out / "training.log"}', flush=True)
            for slot in list(active):
                process, log, index = active[slot]
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[slot]
                if code:
                    raise RuntimeError(f'{folds[index].name} failed (exit {code}); see '
                                       f'{out / folds[index].name / "training.log"}')
                print(f'Finished {folds[index].name}', flush=True)
            if active:
                time.sleep(1)
    finally:
        for process, log, _ in active.values():
            if process.poll() is None:
                process.terminate()
        for process, log, _ in active.values():
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
    summary = write_excel(out, [p.name for p in folds])
    print(summary.to_string(), flush=True)
    print(f'Saved {out / "results.xlsx"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='YAML file containing all paths/settings.')
    parser.add_argument('--check-data', action='store_true', help='Validate data/config only; no model loading.')
    parser.add_argument('--worker-fold', type=int, help=argparse.SUPPRESS)
    parser.add_argument('--worker-device', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.worker_fold is not None:
            if args.worker_device is None:
                parser.error('Internal worker requires a device.')
            train_fold(args.config, args.worker_fold, args.worker_device)
        else:
            launch(args.config, args.check_data)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
