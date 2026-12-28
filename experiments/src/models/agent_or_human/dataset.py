from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.features.agent_or_human import extract

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/processed/agent_or_human_rq2.parquet'
RESULTS = ROOT / 'results'
METRICS = RESULTS / 'metrics'
FIGURES = RESULTS / 'figures'
MODELS = RESULTS / 'models'
PREDICTIONS = RESULTS / 'predictions'
BASELINE = list(extract(''))
FEATURES = {'baseline': BASELINE, 'extended': BASELINE + ['commit_interval_seconds']}
LABELS = ['Human_v1', 'Claude_Code', 'Copilot', 'Cursor', 'Devin', 'Google_Jules']


@dataclass
class Samples:
    x: np.ndarray
    label: np.ndarray
    repo: np.ndarray
    fold: np.ndarray
    sha: np.ndarray

    @property
    def y(self):
        return (self.label != 0).astype(np.int8)


def load_samples():
    audit = json.loads((METRICS / 'agent_or_human/audit.json').read_text(encoding='utf8'))
    if audit['features'] != FEATURES:
        raise ValueError('Rebuild RQ2 data to match the current feature definitions')
    names = FEATURES['extended']
    if names != FEATURES['baseline'] + ['commit_interval_seconds'] or len(set(names)) != 40:
        raise ValueError('Unexpected model inputs')
    table = pq.ParquetFile(DATA)
    if table.metadata.num_rows != 2704768:
        raise ValueError('Wrong RQ2 population')
    n = table.metadata.num_rows
    x = np.empty((n, len(names)), np.float32, order='F')
    label = np.empty(n, np.int8)
    repo = np.empty(n, np.int64)
    fold = np.empty(n, np.int8)
    sha = np.empty(n, 'S40')
    start = 0
    for batch in table.iter_batches(100000, columns=names+['source_label','repo_id','outer_fold','sha']):
        rows = slice(start, start + len(batch))
        for j, name in enumerate(names):
            x[rows,j] = batch.column(name).to_numpy(zero_copy_only=False)
        label[rows] = batch.column('source_label').to_pandas().map(
            {k:i for i,k in enumerate(LABELS)}).to_numpy(dtype='int8')
        repo[rows] = batch.column('repo_id').to_numpy()
        fold[rows] = batch.column('outer_fold').to_numpy()
        sha[rows] = batch.column('sha').to_numpy(zero_copy_only=False)
        start += len(batch)
    if np.count_nonzero(label) != 160086 or set(np.unique(fold)) != set(range(5)):
        raise ValueError('Invalid class or fold assignment')
    if sum(len(np.unique(repo[fold == i])) for i in range(5)) != len(np.unique(repo)):
        raise ValueError('Repository leakage')
    return Samples(x, label, repo, fold, sha)
