"""Configuration, user-level splitting, weights and reports; no GPU imports."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, mean_squared_error

LABELS = list(range(6))
DEFAULTS = {
    'paths': {'dataset_root': None, 'output_dir': None,
              'model_name_or_path': 'cardiffnlp/twitter-xlm-roberta-base',
              'tokenizer_name_or_path': None, 'cache_dir': None},
    'data': {'folds_subdir': 'cross_validation', 'fold_pattern': 'fold_*',
             'train_filename': 'train.tsv', 'test_filename': 'test.tsv',
             'expected_folds': 10, 'validation_fraction': 0.15,
             'max_length': 128, 'max_posts': 0, 'post_selection': 'random',
             'normalize_twitter': True},
    'model': {'revision': 'main', 'attention_hidden': 128, 'dropout': 0.1,
              'gradient_checkpointing': True, 'post_chunk_size': 16},
    'training': {'seed': 42, 'epochs': 15, 'patience': 3, 'min_delta': 0.0001,
                 'selection_metric': 'macro_f1', 'batch_size': 2,
                 'eval_batch_size': 2, 'gradient_accumulation_steps': 8,
                 'encoder_lr': 0.00002, 'head_lr': 0.0001,
                 'weight_decay': 0.01, 'warmup_ratio': 0.1,
                 'max_grad_norm': 1.0, 'class_weight_source': 'all',
                 'precision': 'auto', 'deterministic': True},
    'runtime': {'devices': ['cuda:0', 'cuda:1'], 'cpu_threads_per_worker': 4},
}

@dataclass(frozen=True)
class User:
    account_id: str
    label: int
    posts: tuple[str, ...]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_config(path):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('YAML must contain a mapping.')
    if set(raw) - set(DEFAULTS):
        raise ValueError(f'Unknown configuration sections: {set(raw) - set(DEFAULTS)}')
    cfg = {}
    for section, defaults in DEFAULTS.items():
        supplied = raw.get(section, {})
        if not isinstance(supplied, dict) or set(supplied) - set(defaults):
            raise ValueError(f'Unknown keys or invalid mapping in section {section}: {supplied}')
        cfg[section] = {**defaults, **supplied}
    for name in ('dataset_root', 'output_dir'):
        if not cfg['paths'][name]:
            raise ValueError(f'paths.{name} is required.')
    for name in ('dataset_root', 'output_dir', 'cache_dir'):
        value = cfg['paths'][name]
        if value is not None:
            p = Path(value).expanduser()
            cfg['paths'][name] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    for name in ('model_name_or_path', 'tokenizer_name_or_path'):
        value = cfg['paths'][name]
        if value and (value.startswith(('.', '/', '~')) or (path.parent / value).exists()):
            p = Path(value).expanduser()
            cfg['paths'][name] = str((path.parent / p).resolve())
    cfg['paths']['tokenizer_name_or_path'] = (cfg['paths']['tokenizer_name_or_path']
                                             or cfg['paths']['model_name_or_path'])
    d, m, t, r = (cfg[x] for x in ('data', 'model', 'training', 'runtime'))
    for name in ('folds_subdir', 'fold_pattern', 'train_filename', 'test_filename'):
        if Path(d[name]).is_absolute() or '..' in Path(d[name]).parts:
            raise ValueError(f'data.{name} must be relative and cannot contain "..".')
    if not 0 < d['validation_fraction'] < 1:
        raise ValueError('validation_fraction must be between 0 and 1.')
    if not 4 <= d['max_length'] <= 512 or d['max_posts'] < 0:
        raise ValueError('max_length must be 4..512 and max_posts must be >= 0 (0 = all).')
    if d['post_selection'] not in ('random', 'first', 'last'):
        raise ValueError('post_selection must be random, first or last.')
    if t['class_weight_source'] not in ('all', 'real', 'none'):
        raise ValueError('class_weight_source must be all, real or none.')
    if t['selection_metric'] not in ('macro_f1', 'mae', 'loss'):
        raise ValueError('selection_metric must be macro_f1, mae or loss.')
    if t['precision'] not in ('auto', 'bf16', 'fp16', 'fp32'):
        raise ValueError('precision must be auto, bf16, fp16 or fp32.')
    for name in ('epochs', 'patience', 'batch_size', 'eval_batch_size', 'gradient_accumulation_steps'):
        if not isinstance(t[name], int) or t[name] < 1:
            raise ValueError(f'training.{name} must be a positive integer.')
    if m['post_chunk_size'] < 1 or m['attention_hidden'] < 1 or not 0 <= m['dropout'] < 1:
        raise ValueError('Invalid model chunk size, attention size or dropout.')
    if not 0 <= t['warmup_ratio'] < 1 or t['min_delta'] < 0:
        raise ValueError('Invalid warmup_ratio or min_delta.')
    if min(t['encoder_lr'], t['head_lr'], t['max_grad_norm']) <= 0 or t['weight_decay'] < 0:
        raise ValueError('Invalid learning rate, gradient norm or weight decay.')
    if r['cpu_threads_per_worker'] < 1 or not isinstance(r['devices'], list) or not r['devices']:
        raise ValueError('Provide at least one runtime device and a positive CPU thread count.')
    if any(not re.fullmatch(r'cpu|cuda:\d+', str(x)) for x in r['devices']):
        raise ValueError('Devices must look like cpu or cuda:0.')
    gpu_devices = [x for x in r['devices'] if x != 'cpu']
    if len(gpu_devices) != len(set(gpu_devices)):
        raise ValueError('Each concurrent GPU worker needs a different device.')
    return cfg


def discover_folds(cfg):
    d = cfg['data']
    root = Path(cfg['paths']['dataset_root']) / d['folds_subdir']
    folds = sorted((p for p in root.glob(d['fold_pattern']) if p.is_dir()),
                   key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', p.name)])
    if not folds or (d['expected_folds'] is not None and len(folds) != d['expected_folds']):
        raise ValueError(f'Found {len(folds)} folds in {root}; expected {d["expected_folds"]}.')
    for fold in folds:
        for name in (d['train_filename'], d['test_filename']):
            if not (fold / name).is_file():
                raise FileNotFoundError(fold / name)
    return folds


def read_users(path):
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    required = {'account_id', 'label', 'posts'}
    if not required <= set(df.columns):
        raise ValueError(f'{path}: missing columns {required - set(df.columns)}')
    if df.empty or df['account_id'].duplicated().any():
        raise ValueError(f'{path}: empty data or duplicate account_id; require one row per user.')
    users = []
    bad_users = []
    for account, label, posts in df[['account_id', 'label', 'posts']].itertuples(index=False, name=None):
        if not account.startswith(('r', 's')) or len(account) < 2:
            raise ValueError(f'{path}: invalid account ID {account!r}; expected r... or s...')
        if label not in {str(x) for x in LABELS}:
            raise ValueError(f'{path}: invalid label {label!r} for {account}.')
        try:
            parsed = ast.literal_eval(posts)
        except (ValueError, SyntaxError) as exc:
            bad_users.append(account)
        if not isinstance(parsed, list) or not all(isinstance(p, str) for p in parsed):
            raise ValueError(f'{path}: posts must be a list of strings for {account}.')
        users.append(User(account, int(label), tuple(parsed)))
        print(f"BAD USERS COUNT: {len(bad_users)}")
    return users


def split_real_validation(users, fraction, seed):
    """Per-class deterministic hash ranking, independent of synthetic rows/order."""
    held_out = set()
    for label in LABELS:
        candidates = [u for u in users if u.account_id.startswith('r') and u.label == label]
        candidates.sort(key=lambda u: hashlib.sha256(f'{seed}:{u.account_id}'.encode()).digest())
        if len(candidates) < 2:
            if candidates:
                warnings.warn(f'Class {label}: only one real user; retained for training, absent from validation.')
            continue
        count = min(len(candidates) - 1, max(1, int(math.floor(len(candidates) * fraction + 0.5))))
        held_out.update(u.account_id for u in candidates[:count])
    train = sorted((u for u in users if u.account_id not in held_out), key=lambda u: u.account_id)
    validation = sorted((u for u in users if u.account_id in held_out), key=lambda u: u.account_id)
    if not validation:
        raise ValueError('Cannot form real-only validation: need at least one class with >=2 real training users.')
    return train, validation


def class_weights(users, source):
    reference = [u for u in users if source != 'real' or u.account_id.startswith('r')]
    counts = np.bincount([u.label for u in reference], minlength=6)
    active_counts = np.bincount([u.label for u in users], minlength=6)
    if source == 'none':
        return np.ones(6, dtype=np.float32), counts
    if not len(reference):
        raise ValueError('No users available for class weights.')
    # An absent reference class cannot receive a meaningful inverse frequency.
    if np.any((counts == 0) & (active_counts > 0)):
        raise ValueError('A class occurs in training but not in the weight reference. Use source=all or none.')
    weights = np.zeros(6, dtype=np.float64)
    present = counts > 0
    weights[present] = len(reference) / (int(present.sum()) * counts[present])
    # Normalize so E_training[w_y] = 1, including with real-reference weights.
    weights /= float(np.dot(weights, active_counts) / len(users))
    return weights.astype(np.float32), counts


def fingerprint(users):
    payload = [(u.account_id, u.label, u.posts) for u in sorted(users, key=lambda x: x.account_id)]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def prepare_fold(fold, cfg, seed):
    d = cfg['data']
    all_train, test = read_users(fold / d['train_filename']), read_users(fold / d['test_filename'])
    if any(u.account_id.startswith('s') for u in test):
        raise ValueError(f'{fold}: test must contain only real users.')
    if {u.account_id for u in all_train} & {u.account_id for u in test}:
        raise ValueError(f'{fold}: training/test account overlap.')
    train, validation = split_real_validation(all_train, d['validation_fraction'], seed)
    weights, counts = class_weights(train, cfg['training']['class_weight_source'])
    metadata = {
        'n_train': len(train), 'n_train_real': sum(u.account_id.startswith('r') for u in train),
        'n_train_synthetic': sum(u.account_id.startswith('s') for u in train),
        'n_validation': len(validation), 'n_test': len(test),
        'train_class_counts': np.bincount([u.label for u in train], minlength=6).tolist(),
        'validation_class_counts': np.bincount([u.label for u in validation], minlength=6).tolist(),
        'test_class_counts': np.bincount([u.label for u in test], minlength=6).tolist(),
        'weight_reference_counts': counts.tolist(), 'class_weights': weights.tolist(),
        'empty_post_users': sum(not u.posts for u in all_train + test),
        'train_fingerprint': fingerprint(all_train), 'test_fingerprint': fingerprint(test),
        'real_train_fingerprint': fingerprint([u for u in all_train if u.account_id.startswith('r')]),
        'validation_fingerprint': fingerprint(validation),
    }
    return train, validation, test, weights, metadata


def metrics(y_true, y_pred, labels=None):
    labels = LABELS if labels is None else labels
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    # sklearn can emit micro avg instead of accuracy when some fixed labels are absent.
    report['accuracy'] = float(accuracy_score(y_true, y_pred))
    return {'classification_report': report, 'accuracy': report['accuracy'],
            'macro_f1': report['macro avg']['f1-score'],
            'weighted_f1': report['weighted avg']['f1-score'],
            'mae': float(mean_absolute_error(y_true, y_pred)),
            'rmse': float(math.sqrt(mean_squared_error(y_true, y_pred)))}


def report_frame(result):
    report = result['classification_report']
    rows = []
    for label in [str(x) for x in LABELS] + ['macro avg', 'weighted avg']:
        rows.append({'label': label, **report[label]})
    return pd.DataFrame(rows).set_index('label')


def binary_metrics(y_true, y_pred):
    """Map the saved discrete six-class decisions; do not rethreshold probabilities."""
    actual = (np.asarray(y_true, dtype=int) >= 3).astype(int)
    predicted = (np.asarray(y_pred, dtype=int) >= 3).astype(int)
    return metrics(actual, predicted, labels=[0, 1])


def _mean_std(values):
    values = np.asarray(values, dtype=float)
    return {'mean': float(values.mean()),
            'std': float(values.std(ddof=1)) if len(values) > 1 else 0.0}


def _summarize_reports(results, labels):
    summary = {}
    for label in [str(x) for x in labels] + ['macro avg', 'weighted avg']:
        summary[label] = {
            name: _mean_std([r['classification_report'][label][name] for r in results])
            for name in ('precision', 'recall', 'f1-score')
        }
    summary['accuracy'] = _mean_std([r['accuracy'] for r in results])
    errors = {name.upper(): _mean_std([r[name] for r in results]) for name in ('mae', 'rmse')}
    return summary, errors


def _save_classification_report_summaries(reports: dict, output_path: str, title: str,
                                          error_metrics: dict = None) -> None:
    """User-supplied layout: mean ± sample std, with merged accuracy and error rows."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, Side

    workbook = Workbook()
    workbook.remove(workbook.active)
    side = Side(style='thin', color='000000')
    thin_border = Border(left=side, right=side, top=side, bottom=side)

    def format_metric(stats):
        return f"{stats['mean']:.2f} ± {stats['std']:.2f}"

    for sheet_name, summary in reports.items():
        sheet = workbook.create_sheet(sheet_name)
        sheet.append([title])
        sheet.merge_cells('A1:E1')
        sheet.append(['Class', 'Precision', 'Recall', 'F1', 'accuracy'])
        for label, label_metrics in summary.items():
            if label == 'accuracy':
                continue
            sheet.append([label] + [format_metric(label_metrics[metric])
                                    for metric in ('precision', 'recall', 'f1-score')])
        last_report_row = sheet.max_row
        if 'accuracy' in summary:
            sheet.cell(3, 5, format_metric(summary['accuracy']))
            if last_report_row > 3:
                sheet.merge_cells(start_row=3, start_column=5,
                                  end_row=last_report_row, end_column=5)
        for metric, stats in (error_metrics or {}).get(sheet_name, {}).items():
            sheet.append([metric, format_metric(stats)])
            sheet.merge_cells(start_row=sheet.max_row, start_column=2,
                              end_row=sheet.max_row, end_column=5)
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = Alignment(horizontal='center', vertical='center')
                cell.border = thin_border
                if cell.row <= 2 or cell.column == 1:
                    cell.font = Font(bold=True)
            sheet.row_dimensions[row[0].row].height = 22
        for column in 'ABCDE':
            sheet.column_dimensions[column].width = 20
        sheet.freeze_panes = 'B3'
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


def _append_per_fold_metrics(sheet, frame):
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    start = sheet.max_row + 3
    sheet.cell(start, 1, 'Per-fold metrics')
    sheet.merge_cells(start_row=start, start_column=1, end_row=start, end_column=len(frame.columns))
    sheet.append(frame.columns.tolist())
    for record in frame.itertuples(index=False, name=None):
        sheet.append(list(record))
    side = Side(style='thin', color='000000')
    for row in sheet.iter_rows(min_row=start, max_row=sheet.max_row, max_col=len(frame.columns)):
        sheet.row_dimensions[row[0].row].height = 22
        for cell in row:
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.border = Border(left=side, right=side, top=side, bottom=side)
            cell.font = Font(bold=cell.row <= start + 1 or cell.column == 1)
            if isinstance(cell.value, float):
                cell.number_format = '0.0000'
    for index in range(1, len(frame.columns) + 1):
        sheet.column_dimensions[get_column_letter(index)].width = 20


def write_excel(output, fold_names):
    """Export multiclass and mapped-binary reports without loading or fitting a model."""
    output = Path(output)
    if not fold_names or len(fold_names) != len(set(fold_names)):
        raise ValueError('Provide at least one fold, with no duplicate fold names.')
    results = [json.loads((output / f / 'result.json').read_text()) for f in fold_names]
    binary_results = []
    for fold in fold_names:
        path = output / fold / 'predictions.tsv'
        predictions = pd.read_csv(path, sep='\t')
        if predictions.empty or not {'label', 'prediction'} <= set(predictions.columns):
            raise ValueError(f'{path}: require nonempty label and prediction columns.')
        for column in ('label', 'prediction'):
            if not predictions[column].isin(LABELS).all():
                raise ValueError(f'{path}: {column} must contain integer labels 0..5.')
        binary_results.append(binary_metrics(predictions['label'], predictions['prediction']))
    multiclass_summary, multiclass_errors = _summarize_reports(results, LABELS)
    binary_summary, binary_errors = _summarize_reports(binary_results, [0, 1])
    scalar_names = ['accuracy', 'macro_f1', 'weighted_f1', 'mae', 'rmse']
    per_fold = pd.DataFrame([{'fold': f, **{k: r[k] for k in scalar_names},
                              'best_epoch': r['best_epoch'], 'n_test': r['metadata']['n_test']}
                             for f, r in zip(fold_names, results)])
    binary_per_fold = pd.DataFrame([
        {'fold': f, **{k: r[k] for k in scalar_names},
         'best_epoch': original['best_epoch'], 'n_test': original['metadata']['n_test']}
        for f, r, original in zip(fold_names, binary_results, results)])
    summary = per_fold[scalar_names].agg(['mean', 'std']).T.fillna(0).rename_axis('metric')
    counts = pd.DataFrame([{'fold': f, **{k: r['metadata'][k] for k in
                           ['n_train', 'n_train_real', 'n_train_synthetic', 'n_validation', 'n_test']}}
                          for f, r in zip(fold_names, results)])
    # Replace the old workbook only after the complete export succeeds.
    temporary = output / 'results.tmp.xlsx'
    try:
        _save_classification_report_summaries(
            {'multiclass': multiclass_summary, 'binary': binary_summary}, str(temporary),
            'Cross-validation summary',
            {'multiclass': multiclass_errors, 'binary': binary_errors})
        with pd.ExcelWriter(temporary, engine='openpyxl', mode='a') as writer:
            writer.sheets['multiclass']['A1'] = 'Six-class evaluation (0–5)'
            writer.sheets['binary']['A1'] = 'Binary evaluation (0–2 → 0; 3–5 → 1)'
            _append_per_fold_metrics(writer.sheets['multiclass'], per_fold)
            _append_per_fold_metrics(writer.sheets['binary'], binary_per_fold)
            counts.to_excel(writer, sheet_name='dataset_sizes', index=False)
            pd.DataFrame({'note': [
                'Unweighted arithmetic mean across folds; sample standard deviation uses ddof=1.',
                'Summary cells display mean ± std rounded to two decimals; calculations use full precision.',
                'Per-fold scalar metrics are below the averaged table in each summary tab.',
                'Binary evaluation maps BOTH true and discrete predicted labels: 0..2 → 0, 3..5 → 1.',
                'Binary predictions are mapped argmax decisions; class probabilities are not regrouped/rethresholded.',
                'Binary MAE/RMSE are calculated again on the mapped labels; all checkpoint choices stay unchanged.',
                'MAE/RMSE use discrete predictions; mean RMSE is the mean of per-fold RMSE.',
                'Multiclass macro averages include six labels; binary averages include two; zero_division=0.',
                'Predictions and per-fold reports remain six-class; full predictions are also saved as TSV.',
            ]}).to_excel(writer, sheet_name='notes', index=False)
            for i, (f, r) in enumerate(zip(fold_names, results), 1):
                report_frame(r).to_excel(writer, sheet_name=f'fold_{i}_report')
                predictions = pd.read_csv(output / f / 'predictions.tsv', sep='\t')
                if len(predictions) <= 1_048_575:
                    predictions.to_excel(writer, sheet_name=f'fold_{i}_predictions', index=False)
        temporary.replace(output / 'results.xlsx')
    finally:
        temporary.unlink(missing_ok=True)
    return summary


def regenerate_excel(cfg):
    """Discover completed output folds; input TSVs, encoder files and GPUs are unnecessary."""
    output = Path(cfg['paths']['output_dir'])
    preflight = output / 'preflight.json'
    if preflight.is_file():
        # Original manifest preserves fold order, including custom directory names.
        fold_names = list(json.loads(preflight.read_text(encoding='utf-8')))
    else:
        fold_names = [p.name for p in sorted(output.glob(cfg['data']['fold_pattern']),
                      key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', p.name)])
                      if p.is_dir()]
    expected = cfg['data']['expected_folds']
    if not fold_names or (expected is not None and len(fold_names) != expected):
        raise ValueError(f'Found {len(fold_names)} output folds in {output}; expected {expected}.')
    for fold in fold_names:
        if Path(fold).name != fold or fold in ('.', '..'):
            raise ValueError(f'Invalid fold name in output manifest: {fold!r}')
        for name in ('result.json', 'predictions.tsv'):
            if not (output / fold / name).is_file():
                raise FileNotFoundError(f'Incomplete fold: {output / fold / name}')
    return write_excel(output, fold_names)
