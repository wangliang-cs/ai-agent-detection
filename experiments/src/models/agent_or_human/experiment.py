import argparse
from dataclasses import asdict
import json
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .dataset import FEATURES, MODELS, PREDICTIONS, load_samples
from .estimators import LOCAL, fit_predict
from .metrics import best_threshold, summarize
from .selection import fit_selectors


def model_info(selector):
    return dict(**asdict(selector), names=[FEATURES['extended'][i] for i in selector.columns])


def run_fold(data, fold, engine, folder):
    validation = (fold + 1) % 5
    test = np.flatnonzero(data.fold == fold)
    valid = np.flatnonzero(data.fold == validation)
    train = np.flatnonzero((data.fold != fold) & (data.fold != validation))
    selectors = fit_selectors(data.x, train)
    result = pd.DataFrame(dict(row_id=test, repo_id=data.repo[test], fold=fold,
                               y=data.y[test], label=data.label[test]))
    settings = {}
    start = monotonic()
    for name, selector in selectors.items():
        scores = fit_predict(selector.transform(data.x, train), data.label[train],
                             selector.transform(data.x, np.r_[valid, test]))
        threshold = best_threshold(data.y[valid], scores[:len(valid)])
        scores = scores[len(valid):]
        result[name] = scores
        result[name+'_positive'] = scores >= threshold
        metrics = summarize(data.y[test], scores, scores >= threshold)
        settings[name] = dict(params=LOCAL, validation=validation, selector=model_info(selector),
                              threshold=threshold, metrics=metrics)
        print(fold, name, round(monotonic()-start), metrics, flush=True)
    dest = folder / f'fold_{fold}.parquet'
    temp = dest.with_suffix('.partial')
    result.to_parquet(temp,index=False,compression='zstd')
    (MODELS / engine / f'fold_{fold}.json').write_text(json.dumps(settings,indent=2),encoding='utf8')
    temp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine',choices=['hist'],default='hist')
    parser.add_argument('--folds',type=int,nargs='+',choices=range(5),default=list(range(5)))
    args = parser.parse_args()
    folder = PREDICTIONS / args.engine
    (MODELS / args.engine).mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True,exist_ok=True)
    data = load_samples()
    with threadpool_limits(limits=8):
        for fold in args.folds:
            if (folder / f'fold_{fold}.parquet').exists():
                continue
            print('Test fold',fold,flush=True)
            run_fold(data,fold,args.engine,folder)


if __name__ == '__main__':
    main()
