"""Trainable post encoder -> attention over posts -> six-class user classifier."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer


class UserDataset(Dataset):
    def __init__(self, users, data_cfg, seed, training=False):
        self.users, self.cfg, self.seed = users, data_cfg, seed
        self.training, self.epoch = training, 0

    def __len__(self):
        return len(self.users)

    def __getitem__(self, index):
        user = self.users[index]
        posts = list(user.posts)
        maximum, selection = self.cfg['max_posts'], self.cfg['post_selection']
        if maximum and len(posts) > maximum:
            if selection == 'first':
                posts = posts[:maximum]
            elif selection == 'last':
                posts = posts[-maximum:]
            else:
                epoch = self.epoch if self.training else 0
                seed = int.from_bytes(hashlib.sha256(
                    f'{self.seed}:{epoch}:{user.account_id}'.encode()).digest()[:8], 'big')
                rng = random.Random(seed)
                posts = [posts[i] for i in sorted(rng.sample(range(len(posts)), maximum))]
        # Empty users still have one valid post representation and a defined attention.
        posts = posts or ['']
        if self.cfg['normalize_twitter']:
            posts = [' '.join('@user' if word.startswith('@') and len(word) > 1
                              else 'http' if word.startswith('http') else word
                              for word in post.split(' ')) for post in posts]
        return user.account_id, user.label, posts


class UserCollator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer, self.max_length = tokenizer, max_length

    def __call__(self, examples):
        counts = [len(x[2]) for x in examples]
        flat_posts = [p for x in examples for p in x[2]]
        encoded = self.tokenizer(flat_posts, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors='pt',
                                 return_token_type_ids=False)
        batch = {k: encoded[k] for k in ('input_ids', 'attention_mask')}
        batch['post_counts'] = counts
        return batch, torch.tensor([x[1] for x in examples], dtype=torch.long), [x[0] for x in examples]


class UserClassifier(nn.Module):
    def __init__(self, cfg, encoder_config=None):
        super().__init__()
        p, m = cfg['paths'], cfg['model']
        if encoder_config is None:
            self.encoder = AutoModel.from_pretrained(
                p['model_name_or_path'], revision=m['revision'], cache_dir=p['cache_dir'],
                add_pooling_layer=False, attn_implementation='eager')
        else:
            self.encoder = AutoModel.from_config(encoder_config, add_pooling_layer=False,
                                                  attn_implementation='eager')
        if m['gradient_checkpointing']:
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        hidden = self.encoder.config.hidden_size
        self.attention = nn.Sequential(nn.Linear(hidden, m['attention_hidden']), nn.Tanh(),
                                        nn.Linear(m['attention_hidden'], 1, bias=False))
        self.dropout = nn.Dropout(m['dropout'])
        self.classifier = nn.Linear(hidden, 6)
        self.post_chunk_size = m['post_chunk_size']

    def forward(self, input_ids, attention_mask, post_counts):
        representations = []
        # Chunking limits the size of each encoder call. Checkpointing also reduces
        # saved activations; chunking alone does not discard training graphs.
        for start in range(0, len(input_ids), self.post_chunk_size):
            ids = input_ids[start:start + self.post_chunk_size]
            mask = attention_mask[start:start + self.post_chunk_size]
            hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            mask_float = mask.unsqueeze(-1).float()
            pooled = (hidden.float() * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp_min(1)
            representations.append(pooled)
        post_vectors = torch.cat(representations)
        users = pad_sequence(post_vectors.split(post_counts), batch_first=True)
        lengths = torch.tensor(post_counts, device=users.device)
        valid = torch.arange(users.shape[1], device=users.device)[None, :] < lengths[:, None]
        scores = self.attention(users).squeeze(-1).float().masked_fill(~valid, float('-inf'))
        weights = torch.softmax(scores, dim=1)
        user_vectors = (users.float() * weights.unsqueeze(-1)).sum(dim=1)
        return self.classifier(self.dropout(user_vectors))


def load_user_model(fold_directory, device='cpu'):
    """Restore a completed fold without downloading the original pretrained model."""
    fold_directory = Path(fold_directory)
    checkpoint = torch.load(fold_directory / 'best.pt', map_location='cpu', weights_only=True)
    config = AutoConfig.from_pretrained(fold_directory / 'encoder_config')
    model = UserClassifier(checkpoint['config'], encoder_config=config)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(fold_directory / 'tokenizer')
    return model, tokenizer, checkpoint['config']
