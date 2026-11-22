import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_utils import (User, class_weights, load_config, metrics, prepare_fold,
                        read_users, split_real_validation, write_excel, write_json)


class DataAndMetricsTests(unittest.TestCase):
    def users(self):
        return [User(f'r{label}_{i}', label, (f'post {i}',)) for label in range(6) for i in range(5)]

    def test_validation_paired_conditions_and_row_order(self):
        real = self.users()
        synthetic = [User(f's{i}', i % 6, ('synthetic',)) for i in range(40)]
        fitting_real, validation_real = split_real_validation(real, 0.2, 42)
        fitting_mixed, validation_mixed = split_real_validation(list(reversed(synthetic + real)), 0.2, 42)
        self.assertEqual(validation_real, validation_mixed)
        self.assertEqual(len(validation_real), 6)
        self.assertTrue(set(synthetic) <= set(fitting_mixed))
        self.assertFalse(set(fitting_real) & set(validation_real))

    def test_rare_and_missing_classes(self):
        users = [User('r0', 0, ()), User('r1', 1, ()), User('r2', 1, ())]
        with self.assertWarns(UserWarning):
            train, val = split_real_validation(users, 0.15, 1)
        self.assertIn(users[0], train)
        self.assertEqual(len(val), 1)
        weights, counts = class_weights(train, 'all')
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue(np.all(weights[2:] == 0))
        with self.assertRaises(ValueError):
            split_real_validation([User('r1', 0, ())], 0.15, 1)

    def test_inverse_weights_and_real_reference(self):
        users = [User(f'r{i}', 0 if i < 8 else 1, ()) for i in range(10)]
        users += [User(f's{i}', 1, ()) for i in range(10)]
        weights, counts = class_weights(users, 'all')
        self.assertAlmostEqual(float(weights[0] / weights[1]), 12 / 8, places=6)
        self.assertAlmostEqual(float(sum(weights[u.label] for u in users) / len(users)), 1, places=6)
        real_weights, _ = class_weights(users, 'real')
        self.assertAlmostEqual(float(real_weights[1] / real_weights[0]), 4, places=6)
        with self.assertRaises(ValueError):
            class_weights([User('r0', 0, ()), User('s1', 1, ())], 'real')

    def test_python_lists_quotes_empty_and_reject_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'users.tsv'
            posts = ['This phrase "build back better" is used by', 'hello world', "it's fine"]
            pd.DataFrame({'account_id': ['r1', 'r2'], 'label': [2, 0],
                          'posts': [repr(posts), '[]']}).to_csv(path, sep='\t', index=False)
            users = read_users(path)
            self.assertEqual(users[0].posts, tuple(posts))
            self.assertEqual(users[1].posts, ())
            pd.DataFrame({'account_id': ['r1'], 'label': [0],
                          'posts': ["__import__('os').system('false')"]}).to_csv(path, sep='\t', index=False)
            with self.assertRaises(ValueError):
                read_users(path)

    def test_paths_and_reject_unknown_yaml_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.yaml'
            path.write_text('paths:\n  dataset_root: data\n  output_dir: results\n')
            cfg = load_config(path)
            self.assertEqual(cfg['paths']['dataset_root'], str(Path(tmp) / 'data'))
            path.write_text('paths:\n  dataset_root: data\n  output_dir: results\ntraining:\n  typo: 1\n')
            with self.assertRaises(ValueError):
                load_config(path)

    def test_test_overlap_and_synthetic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfgpath = folder / 'config.yaml'
            cfgpath.write_text('paths:\n  dataset_root: .\n  output_dir: out\n')
            cfg = load_config(cfgpath)
            train = pd.DataFrame({'account_id': ['r0', 'r1'], 'label': [0, 0], 'posts': ['[]', '[]']})
            train.to_csv(folder / 'train.tsv', sep='\t', index=False)
            for account in ('r0', 's0'):
                pd.DataFrame({'account_id': [account], 'label': [0], 'posts': ['[]']}).to_csv(
                    folder / 'test.tsv', sep='\t', index=False)
                with self.assertRaises(ValueError):
                    prepare_fold(folder, cfg, 42)

    def test_discrete_metrics_and_excel_fold_mean(self):
        a = metrics([0, 1, 5], [0, 2, 3])
        b = metrics([0, 5], [0, 5])
        self.assertAlmostEqual(a['mae'], 1)
        self.assertAlmostEqual(a['rmse'], np.sqrt(5 / 3))
        self.assertIn('accuracy', b['classification_report'])
        self.assertEqual(len([x for x in b['classification_report'] if x.isdigit()]), 6)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, result in [('fold_1', a), ('fold_2', b)]:
                (out / name).mkdir()
                result.update({'best_epoch': 1, 'metadata': dict(n_train=10, n_train_real=5,
                              n_train_synthetic=5, n_validation=2, n_test=3)})
                write_json(out / name / 'result.json', result)
                pd.DataFrame({'account_id': ['r0'], 'label': [0], 'prediction': [0]}).to_csv(
                    out / name / 'predictions.tsv', sep='\t', index=False)
            summary = write_excel(out, ['fold_1', 'fold_2'])
            self.assertAlmostEqual(summary.loc['mae', 'mean'], 0.5)
            self.assertAlmostEqual(summary.loc['rmse', 'mean'], a['rmse'] / 2)
            with pd.ExcelFile(out / 'results.xlsx') as excel:
                self.assertIn('report_mean', excel.sheet_names)
                self.assertIn('fold_2_predictions', excel.sheet_names)


if __name__ == '__main__':
    unittest.main()
