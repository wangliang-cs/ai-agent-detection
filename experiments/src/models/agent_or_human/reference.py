"""Only the evaluation stage may read the authors' out-of-fold scores."""
import duckdb
import numpy as np
import pandas as pd

from .dataset import DATA, METRICS, ROOT
from .metrics import summarize

SOURCE = ROOT/'data/raw/agent_or_human/rq2_predictions_xgb_hv1_reduced.parquet'


def reference_predictions():
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='2GB'")
        db.read_parquet(str(DATA), file_row_number=True).create_view('sample')
        db.read_parquet(str(SOURCE)).create_view('author_oof')
        return db.sql("""
            SELECT s.file_row_number AS row_id, s.y::TINYINT AS y, s.repo_id,
                   s.outer_fold::TINYINT AS fold, s.commit_interval_seconds,
                   p.score, p.score >= p.decision_threshold AS predicted
            FROM sample s JOIN author_oof p ON s.sha=p.sha
              AND s.outer_fold=p.outer_fold AND s.source_label=p.label
              AND s.repository_full_name=p.repository_full_name
            WHERE p.input_variant='masked' AND p.human_label='Human_v1'
              AND p.model='xgboost' AND p.feature_variant='reduced'
              AND p.ablation='none' AND p.feature_scope='patch_augmented_eligible'
            ORDER BY row_id
        """).df()


def evaluate(frame):
    return summarize(frame.y.to_numpy(), frame.score.to_numpy(), frame.predicted.to_numpy())


def run():
    folder = METRICS / 'reference'
    folder.mkdir(parents=True,exist_ok=True)
    df = reference_predictions()
    if not np.array_equal(df.row_id, np.arange(2704768)):
        raise ValueError('Incomplete or duplicated author predictions')
    rows = [dict(fold='all', **evaluate(df))]
    for fold, data in df.groupby('fold'):
        rows.append(dict(fold=fold, **evaluate(data)))
    pd.DataFrame(rows).to_csv(folder/'author_metrics.csv',index=False)
    print(rows[0])
    cuts = [-1,0,60,600,3600,86400,np.inf]
    groups = pd.cut(df.commit_interval_seconds.astype(float), cuts,
                    labels=['0s','1-60s','61-600s','601-3600s','3601-86400s','>86400s'])
    groups = groups.cat.add_categories('unknown').fillna('unknown')
    stats = []
    for bucket, data in df.groupby(groups, observed=True):
        stats.append(dict(interval=bucket, agents=int(data.y.sum()),
                          agent_rate=data.y.mean(), **evaluate(data)))
    pd.DataFrame(stats).to_csv(folder/'interval_groups.csv',index=False)


if __name__ == '__main__':
    run()
