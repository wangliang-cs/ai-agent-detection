"""Build the paper's masked RQ2 inputs, plus one optional interval. Python 3.13."""
import json
from pathlib import Path
import sys
import duckdb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from collection.download_agent_or_human import MEMBERS, RAW, check
from features.agent_or_human import extract

DATA = ROOT / 'data'
DB = DATA / 'agent_or_human.duckdb'
OUT = DATA / 'processed' / 'agent_or_human_rq2.parquet'
REPORT = ROOT / 'results/metrics/agent_or_human'
BASE = list(extract(''))
EXT = BASE + ['commit_interval_seconds']
EXPECTED = {'Human_v1':2654096, 'Copilot':27179, 'Claude_Code':141034,
            'Cursor':1160, 'Devin':75, 'Google_Jules':313}
WINDOW = Path(__file__).with_name('commit_intervals.sql').read_text(encoding='utf8')


def require(value, expected, name):
    if value != expected:
        raise ValueError(f'{name}: {value} != {expected}')


def prepare(db):
    db.execute("SET threads=4")
    db.execute("SET memory_limit='3GB'")
    db.execute("SET preserve_insertion_order=false")
    db.execute("SET TimeZone='UTC'")


def materialize(db):
    """Keep the long history for later time studies. Preserve NULLs before CV."""
    db.execute(WINDOW)
    db.execute(f"""
        CREATE TABLE commit_features AS
        SELECT f.repo_id, f.repository_full_name, f.sha, f.committer_date,
               t.era, t.previous_commit_utc, f.label AS source_label,
               f.in_agent_analysis_window::INTEGER AS y, f.patch_feature_eligible,
               f.file_feature_eligible, f.eligible_diff_features, f.dominant_language,
               {','.join(BASE)}, t.commit_interval_seconds
        FROM input_features f JOIN intervals t ON f.file_row_number=t.row_id
    """)
    db.execute("DROP TABLE intervals")


def validate(db):
    def scalar(q):
        return db.sql(q).fetchall()[0][0]
    require(len(BASE),39,'feature count')
    require(scalar("SELECT count(*) FROM input_features"),7838013,'source rows')
    require(scalar("SELECT count(*) FROM commit_features"),7837946,'analysis rows')
    require(scalar("SELECT count(DISTINCT repo_id) FROM commit_features"),1226,'repositories')
    require(scalar("""SELECT count(*) FROM commit_features
        WHERE repo_id IS NULL OR committer_date IS NULL OR sha IS NULL OR y IS NULL
        OR y<>(NOT starts_with(source_label,'Human'))::int
        OR commit_interval_seconds<0 OR previous_commit_utc>committer_date
        OR (previous_commit_utc IS NULL)<>(commit_interval_seconds IS NULL)
        OR epoch(committer_date)<>floor(epoch(committer_date))
        OR (era='agent' AND NOT (committer_date >= '2025-06-01' AND committer_date < '2026-09-01'))
        OR (era='llm' AND NOT (committer_date >= '2023-09-24' AND committer_date < '2024-12-24'))
        OR (era='pre_llm' AND NOT (committer_date >= '2020-03-29' AND committer_date < '2021-06-29'))"""),0,'timestamps/labels')
    require(dict(db.sql("""SELECT source_label,count(*) FROM commit_features
        WHERE era='agent' GROUP BY 1""").fetchall()),EXPECTED,'Table 2')
    require(dict(db.sql("""SELECT era,count(*) FROM commit_features GROUP BY 1""").fetchall()),
            {'pre_llm':2504139,'llm':2509950,'agent':2823857},'windows')
    require(scalar("""SELECT count(*) FROM (
        SELECT repo_id,era FROM commit_features GROUP BY ALL
        HAVING countif(commit_interval_seconds IS NULL)<>1
        OR sum(commit_interval_seconds)<>date_diff('second',min(committer_date),max(committer_date))
        OR countif(commit_interval_seconds=0)<>count(*)-count(DISTINCT committer_date)
        )"""),0,'interval totals, ties and boundaries')
    require(scalar("SELECT count(*) FROM eligible"),2704768,'Table 6')
    require(scalar("SELECT count(DISTINCT sha) FROM eligible"),2704768,'unique sha')


def add_folds(db):
    # Never select scores or thresholds from OOF predictions.
    scopes = db.sql("""SELECT feature_scope,count(*) FROM oof
        WHERE input_variant='masked' AND human_label='Human_v1' AND model='xgboost'
        AND feature_variant='reduced' AND ablation='none' GROUP BY 1""").fetchall()
    full = [s for s,n in scopes if n==2704768]
    require(len(full),1,'unique masked RQ2 full scope')
    db.execute("""CREATE TEMP TABLE fold_rows AS
        SELECT repository_full_name,sha,label,outer_fold FROM oof WHERE input_variant='masked'
        AND human_label='Human_v1' AND model='xgboost' AND feature_variant='reduced'
        AND ablation='none' AND feature_scope=?""",[full[0]])
    require(db.sql("SELECT count(DISTINCT sha),count(outer_fold) FROM fold_rows").fetchall()[0],
            (2704768,2704768),'prediction coverage')
    require(db.sql("""SELECT count(*) FROM eligible e ANTI JOIN fold_rows p
        ON e.sha=p.sha AND e.source_label=p.label AND e.repository_full_name=p.repository_full_name
        """).fetchall()[0][0],0,'OOF sample mismatch')
    db.execute("""CREATE TABLE repository_folds AS
        SELECT DISTINCT repository_full_name,outer_fold FROM fold_rows""")
    db.execute("ALTER TABLE repository_folds ADD PRIMARY KEY (repository_full_name)")
    db.execute("""CREATE VIEW rq2_samples AS
        SELECT e.*, f.outer_fold FROM eligible e JOIN repository_folds f USING(repository_full_name)""")
    require(db.sql("SELECT count(*),count(DISTINCT outer_fold) FROM rq2_samples").fetchall()[0],
            (2704768,5),'fold coverage')
    require(db.sql("""SELECT count(*) FROM (SELECT repo_id FROM rq2_samples
        GROUP BY 1 HAVING count(DISTINCT outer_fold)>1)""").fetchall()[0][0],0,'repository isolation')
    return full[0]


def export(db, scope):
    for name, fields in [('rq2_39', BASE), ('rq2_40', EXT)]:
        db.execute(f"CREATE VIEW {name} AS SELECT sha,outer_fold,y,{','.join(fields)} FROM rq2_samples")
    fields = {'baseline':BASE, 'extended':EXT}
    db.sql("FROM rq2_samples ORDER BY outer_fold,repo_id,committer_date,sha").write_parquet(
        str(OUT.with_suffix('.building.parquet')), compression='zstd')
    exported = db.read_parquet(str(OUT.with_suffix('.building.parquet')))
    exported.create_view('exported_data')
    require(exported.columns, db.sql('FROM rq2_samples').columns, 'export columns')
    require(db.sql("""SELECT count(*) FROM exported_data""").fetchall()[0][0],2704768,'export rows')
    require(db.sql("""SELECT count(*) FROM
         (SELECT sha,hash(a) AS h FROM rq2_samples a) s FULL JOIN
         (SELECT sha,hash(b) AS h FROM exported_data b) e USING(sha)
         WHERE s.h IS DISTINCT FROM e.h""").fetchall()[0][0],0,'export content')
    queries = {
        'by_label': "SELECT source_label,count(*) AS n FROM rq2_samples GROUP BY 1 ORDER BY n DESC",
        'by_fold': """SELECT outer_fold,count(DISTINCT repo_id) AS repos,
            countif(y=1) AS agent,countif(y=0) AS human,count(*) AS n
            FROM rq2_samples GROUP BY 1 ORDER BY 1""",
        'by_window': """SELECT era,count(*) AS n,count(DISTINCT repo_id) AS repos,
            countif(commit_interval_seconds IS NULL) AS first_in_window,
            countif(commit_interval_seconds=0) AS tied FROM commit_features GROUP BY 1""",
        'intervals': """SELECT y,count(*) AS n,countif(commit_interval_seconds IS NULL) AS missing,
            countif(commit_interval_seconds=0) AS tied, median(commit_interval_seconds) AS median_seconds,
            max(commit_interval_seconds) AS maximum FROM rq2_samples GROUP BY 1 ORDER BY 1""",
    }
    audit = dict(doi='10.5281/zenodo.23069843',scope=scope,source_rows=7838013,
                 checksums={k:v[2] for k,v in MEMBERS.items()}, features=fields)
    for name,q in queries.items():
        data = db.sql(q)
        audit[name] = [dict(zip(data.columns,r)) for r in data.fetchall()]
        print(name,audit[name],flush=True)
    audit['missing'] = dict(zip(EXT,db.sql('SELECT '+','.join(
        f'count(*)-count({k})' for k in EXT)+' FROM rq2_samples').fetchall()[0]))
    return audit


def run():
    for name in MEMBERS:
        check(RAW / name)
    REPORT.mkdir(parents=True,exist_ok=True)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=DATA) as tmp:
        dest = Path(tmp) / DB.name
        with duckdb.connect(str(dest)) as db:
            prepare(db)
            features, folds = MEMBERS.keys()
            db.read_parquet(str(RAW/features),file_row_number=True).create_view('input_features')
            db.read_parquet(str(RAW/folds)).create_view('oof')
            print('Building timeline and 39 + 1 columns', flush=True)
            materialize(db)
            db.execute("CREATE VIEW eligible AS FROM commit_features WHERE era='agent' AND patch_feature_eligible")
            print('Validating time windows and labels', flush=True)
            validate(db)
            print('Checking paper folds', flush=True)
            scope=add_folds(db)
            audit=export(db,scope)
            # Keep the final database self-contained, without external prediction views.
            for view in ('exported_data', 'oof', 'input_features'):
                db.execute(f"DROP VIEW {view}")
        dest.replace(DB)
    OUT.with_suffix('.building.parquet').replace(OUT)
    (REPORT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print('Verified',DB,OUT,flush=True)


if __name__ == '__main__':
    run()
