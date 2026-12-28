import json
import numpy as np
import pandas as pd

from .dataset import FEATURES, METRICS, MODELS, PREDICTIONS
from .metrics import summarize


def paired_intervals(df, iterations=1000):
    repo, index = np.unique(df.repo_id,return_inverse=True)
    counts = []
    for name in FEATURES:
        cells = 2*df.y.to_numpy() + df[name+'_positive'].to_numpy()
        counts.append(np.bincount(index*4 + cells,minlength=len(repo)*4).reshape(-1,4))
    rng = np.random.default_rng(42)
    draws = rng.integers(0,len(repo),size=(iterations,len(repo)))

    def scores(matrix):
        _, fp, fn, tp = matrix[draws].sum(axis=1).T
        return np.array([tp / (tp+fp),tp / (tp+fn),2*tp / (2*tp+fp+fn)])

    delta = scores(counts[1]) - scores(counts[0])
    limits = np.quantile(delta, [0.025,0.975],axis=1)
    return pd.DataFrame(dict(metric=['precision','recall','f1'],low=limits[0],high=limits[1]))


def evaluate(engine):
    folder = METRICS / engine
    folder.mkdir(parents=True, exist_ok=True)
    frames, rows = [], []
    for fold in range(5):
        frame = pd.read_parquet(PREDICTIONS / engine / f'fold_{fold}.parquet')
        settings = json.loads((MODELS / engine / f'fold_{fold}.json').read_text())
        if not (frame.fold == fold).all():
            raise ValueError('Wrong test fold')
        frames.append(frame)
        for name in FEATURES:
            spec = settings[name]
            selected = spec['selector']['names']
            if not np.array_equal(frame[name] >= spec['threshold'], frame[name+'_positive']):
                raise ValueError('Decision threshold mismatch')
            rows.append(dict(fold=fold, model=name, threshold=spec['threshold'],
                             n_features=len(selected),interval_used='commit_interval_seconds' in selected,
                             **spec['metrics']))
    df = pd.concat(frames,ignore_index=True)
    if not np.array_equal(np.sort(df.row_id), np.arange(2704768)):
        raise ValueError('Unexpected test coverage')
    if df.groupby('repo_id').fold.nunique().max()!=1:
        raise ValueError('Overlapping repositories')
    summary = []
    for name in FEATURES:
        summary.append(dict(model=name,**summarize(df.y.to_numpy(),df[name].to_numpy(),
                                                df[name+'_positive'].to_numpy())))
    metrics = pd.DataFrame(summary).set_index('model')
    metrics.loc['delta'] = metrics.loc['extended']-metrics.loc['baseline']
    ci = paired_intervals(df)
    ci['delta'] = ci.metric.map(metrics.loc['delta'])
    pd.DataFrame(rows).to_csv(folder/'folds.csv',index=False)
    metrics.to_csv(folder/'summary.csv')
    ci.to_csv(folder/'paired_intervals.csv',index=False)
    return metrics, ci
