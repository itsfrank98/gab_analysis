"""Small offline tests: no Twitter model download and no GPU required."""
import copy
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_utils import DEFAULTS, User

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('transformers') is not None


@unittest.skipUnless(HAS_TORCH, 'Install torch and transformers to run model tests.')
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def config_and_model(self):
        from transformers import XLMRobertaConfig
        from model import UserClassifier
        cfg = copy.deepcopy(DEFAULTS)
        cfg['model'].update(attention_hidden=8, dropout=0.0, post_chunk_size=2)
        config = XLMRobertaConfig(vocab_size=24, hidden_size=16, intermediate_size=32,
                                  num_hidden_layers=1, num_attention_heads=2,
                                  max_position_embeddings=66, hidden_dropout_prob=0.0,
                                  attention_probs_dropout_prob=0.0, pad_token_id=1)
        return cfg, config, UserClassifier(cfg, encoder_config=config)

    def test_encoder_attention_and_classifier_receive_gradients(self):
        import torch
        import torch.nn.functional as F
        _, _, model = self.config_and_model()
        model.train()
        ids = torch.tensor([[0, 4, 2, 1], [0, 5, 6, 2], [0, 7, 2, 1]])
        logits = model(ids, ids.ne(1).long(), [2, 1])
        self.assertEqual(tuple(logits.shape), (2, 6))
        loss = F.cross_entropy(logits, torch.tensor([0, 5]))
        loss.backward()
        self.assertGreater(model.encoder.embeddings.word_embeddings.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.attention[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.classifier.weight.grad.abs().sum().item(), 0)

    def test_post_and_token_padding_and_chunk_invariance(self):
        import torch
        _, _, model = self.config_and_model()
        model.eval()
        alone = torch.tensor([[0, 4, 2]])
        together = torch.tensor([[0, 4, 2, 1, 1], [0, 6, 7, 8, 2], [0, 9, 2, 1, 1]])
        with torch.no_grad():
            a = model(alone, alone.ne(1).long(), [1])[0]
            b = model(together, together.ne(1).long(), [1, 2])[0]
            model.post_chunk_size = 1
            c = model(together, together.ne(1).long(), [1, 2])[0]
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(b, c, atol=1e-6, rtol=1e-5)

    def test_empty_posts_and_deterministic_cap(self):
        from model import UserDataset
        cfg = copy.deepcopy(DEFAULTS['data'])
        cfg.update(max_posts=2, normalize_twitter=True)
        users = [User('r0', 0, ()), User('r1', 1, tuple(f'@name http://x post{i}' for i in range(30)))]
        data = UserDataset(users, cfg, 42, training=True)
        self.assertEqual(data[0][2], [''])
        self.assertEqual(data[1], data[1])
        self.assertTrue(all(p.startswith('@user http ') for p in data[1][2]))
        first = data[1]
        data.epoch = 1
        self.assertNotEqual(first, data[1])
        evaluation = UserDataset(users, cfg, 42)
        first = evaluation[1]
        evaluation.epoch = 9
        self.assertEqual(first, evaluation[1])

    def test_weighted_loss_accumulation_matches_full_batch(self):
        import torch
        import torch.nn.functional as F
        torch.manual_seed(3)
        initial = torch.randn(5, 6)
        target = torch.tensor([0, 1, 0, 5, 5])
        weights = torch.tensor([0.3, 1.5, 0., 0., 0., 2.0])
        full = initial.clone().requires_grad_()
        (F.cross_entropy(full, target, reduction='none') * weights[target]).mean().backward()
        micro = initial.clone().requires_grad_()
        for start, end in [(0, 2), (2, 4), (4, 5)]:
            ((F.cross_entropy(micro[start:end], target[start:end], reduction='none')
              * weights[target[start:end]]).sum() / 5).backward()
        torch.testing.assert_close(full.grad, micro.grad)
        self.assertGreater(micro.grad[-1].abs().sum().item(), 0)

    def test_two_workers_early_stopping_reload_and_excel(self):
        import json
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import PreTrainedTokenizerFast, XLMRobertaModel
        from model import UserDataset, UserCollator, load_user_model
        from train import evaluate
        from torch.utils.data import DataLoader
        from data_utils import read_users
        cfg, model_config, _ = self.config_and_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pretrained = root / 'tiny_encoder'
            XLMRobertaModel(model_config, add_pooling_layer=False).save_pretrained(pretrained)
            words = ['<s>', '<pad>', '</s>', '<unk>', 'hello', 'world', 'post', 'normal', 'other']
            tokenizer = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token='<unk>'))
            tokenizer.pre_tokenizer = Whitespace()
            tokenizer.post_processor = TemplateProcessing(single='<s> $A </s>',
                                                           special_tokens=[('<s>', 0), ('</s>', 2)])
            fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token='<s>', eos_token='</s>',
                                           unk_token='<unk>', pad_token='<pad>')
            fast.save_pretrained(pretrained)
            for fold_number in (1, 2):
                fold = root / 'dataset' / 'cross_validation' / f'fold_{fold_number}'
                fold.mkdir(parents=True)
                train = [{'account_id': f'r{label}_{i}', 'label': label,
                          'posts': repr([] if i == 0 else ['hello world', 'post other'])}
                         for label in range(6) for i in range(4)]
                train += [{'account_id': f's{i}', 'label': i % 6, 'posts': repr(['hello post'])}
                          for i in range(7)]
                test = [{'account_id': f'rtest{label}_{i}', 'label': label,
                         'posts': repr(['world', 'hello post', 'normal'])}
                        for label in range(6) for i in range(6)]
                pd.DataFrame(train).to_csv(fold / 'train.tsv', sep='\t', index=False)
                pd.DataFrame(test).to_csv(fold / 'test.tsv', sep='\t', index=False)
            cfg['paths'].update(dataset_root=str(root / 'dataset'), output_dir=str(root / 'output'),
                                 model_name_or_path=str(pretrained), tokenizer_name_or_path=str(pretrained))
            cfg['data'].update(expected_folds=2, max_length=16)
            cfg['training'].update(epochs=4, patience=1, min_delta=2.0, batch_size=4,
                                    eval_batch_size=5, gradient_accumulation_steps=3,
                                    precision='fp32')
            cfg['runtime'].update(devices=['cpu', 'cpu'], cpu_threads_per_worker=1)
            config_path = root / 'config.yaml'
            config_path.write_text(yaml.safe_dump(cfg))
            script = Path(__file__).resolve().parents[1] / 'train.py'
            execution = subprocess.run([sys.executable, str(script), '--config', str(config_path)],
                                        capture_output=True, text=True, timeout=180)
            if execution.returncode:
                logs = '\n'.join(p.read_text() for p in (root / 'output').glob('*/training.log'))
                self.fail(execution.stdout + execution.stderr + logs)
            with pd.ExcelFile(root / 'output' / 'results.xlsx') as workbook:
                self.assertIn('report_mean', workbook.sheet_names)
            for number in (1, 2):
                fold_dir = root / 'output' / f'fold_{number}'
                result = json.loads((fold_dir / 'result.json').read_text())
                self.assertEqual(result['best_epoch'], 1)
                self.assertEqual(len(pd.read_csv(fold_dir / 'history.tsv', sep='\t')), 2)
                self.assertGreater(result['metadata']['n_test'], result['metadata']['n_train'])
                self.assertTrue((fold_dir / 'best.pt').exists())
                restored, tok, restored_cfg = load_user_model(fold_dir)
                users = read_users(root / 'dataset' / 'cross_validation' / f'fold_{number}' / 'test.tsv')
                loader = DataLoader(UserDataset(users, restored_cfg['data'], result['metadata']['seed']),
                                     batch_size=5, collate_fn=UserCollator(tok, 16))
                scores, _, _, _, probability = evaluate(restored, loader, torch.device('cpu'), 'fp32')
                saved = pd.read_csv(fold_dir / 'predictions.tsv', sep='\t')
                np.testing.assert_allclose(probability, saved[[f'probability_{i}' for i in range(6)]], atol=1e-6)
                self.assertAlmostEqual(scores['mae'], result['mae'])
            rerun = subprocess.run([sys.executable, str(script), '--config', str(config_path)],
                                   capture_output=True, text=True, timeout=60)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertIn('not empty', rerun.stderr)


if __name__ == '__main__':
    unittest.main()
