"""Offline DuckDB build. Run with the project Python from any working directory."""
from pathlib import Path
import sys
import json
from tempfile import TemporaryDirectory

import duckdb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "collection"))
from download_v3 import FILES, RAW, REV, ROOT, verify

OUT = ROOT / "data/processed"
RESULTS = ROOT / "results/metrics/aidev_v3"
DB = ROOT / "data/aidev_v3.duckdb"
ROWS = dict(repository=2807, pull_request=33596, human_pull_request=6618,
            pr_commits=88576, pr_commit_details=711923)
PAPER = dict(OpenAI_Codex=21793, Copilot=4967, Devin=4822, Cursor=1540,
             Claude_Code=458, Human=6618)


def run(staging):
    OUT.mkdir(exist_ok=True, parents=True)
    RESULTS.mkdir(exist_ok=True, parents=True)
    for name, (size, sha) in FILES.items():
        verify(RAW / (name + ".parquet"), size, sha)
    tmp = staging / DB.name
    checks = {}
    def check(label, actual, expected):
        if actual != expected:
            raise ValueError(f"{label}: {actual} != {expected}")
        checks[label] = actual

    with duckdb.connect(str(tmp)) as db:
        def scalar(sql):
            return db.execute(sql).fetchall()[0][0]

        db.execute("SET threads=4")
        db.execute("SET memory_limit='2GB'")
        db.execute("CREATE SCHEMA raw")
        for name, n in ROWS.items():
            cols = "* EXCLUDE(file_row_number), file_row_number AS source_row" if name == "pr_commits" else "*"
            db.execute(f"CREATE TABLE raw.{name} AS SELECT {cols} FROM read_parquet(?, file_row_number=true)"
                       if name == "pr_commits" else f"CREATE TABLE raw.{name} AS FROM read_parquet(?)",
                       [str(RAW / (name + ".parquet"))])
            check(name, scalar(f"SELECT count(*) FROM raw.{name}"), n)
            print("Imported", name, n, flush=True)
        check("unique_repo_urls", scalar("SELECT count(DISTINCT url) FROM raw.repository"), 2807)
        check("unique_input_ids", scalar("""SELECT count(DISTINCT id) FROM
            (SELECT id FROM raw.pull_request UNION ALL SELECT id FROM raw.human_pull_request)"""), 40214)
        check("conflicting_commit_keys", scalar("""SELECT count(*) FROM
            (SELECT pr_id,sha FROM raw.pr_commits GROUP BY ALL
             HAVING count(DISTINCT (message,author,committer))>1)"""), 0)
        db.execute("BEGIN")
        db.execute((HERE / "phase1.sql").read_text(encoding="utf-8"))
        queries = {
            "excluded": ("FROM excluded_pr", 16),
            "samples": ("FROM pr_samples", 40198),
            "no_repo_url": ("FROM pr_samples WHERE repo_url IS NULL", 0),
            "agent": ("FROM pr_samples WHERE y=1", 33580),
            "unknown_agent_repo": ("FROM pr_samples WHERE y=1 AND repo_id IS NULL", 0),
            "unknown_human_repo": ("FROM pr_samples WHERE y=0 AND repo_id IS NULL", 49),
            "human_has_commits": ("FROM pr_samples WHERE y=0 AND n_commits IS NOT NULL", 0),
            "shared_repos": ("FROM shared_repositories", 810),
            "shared_agent": ("FROM shared_pr_samples WHERE y=1", 9739),
            "shared_human": ("FROM shared_pr_samples WHERE y=0", 6569),
            "distinct_commits_within_pr": ("FROM commit_links", 88564),
            "missing_message": ("FROM raw.pr_commits WHERE message IS NULL", 1),
            "at_limit": ("FROM pr_samples WHERE at_v3_limit", 227),
            "unmatched_commits": ("FROM commit_links WHERE detail_rows IS NULL", 0),
            "orphan_commits": ("FROM commit_links ANTI JOIN pr_samples USING(pr_id)", 0),
            "orphan_details": ("FROM raw.pr_commit_details ANTI JOIN commit_links USING(pr_id,sha)", 0),
            "detail_join_rows": ("FROM sample_details", 711923),
            "repeated_file_keys": ("FROM repeated_file_keys", 62),
            "different_file_records": ("FROM repeated_file_keys WHERE variants>1", 39),
            "null_filename": ("FROM raw.pr_commit_details WHERE filename IS NULL", 5132),
            "missing_file_patch": ("FROM raw.pr_commit_details WHERE filename IS NOT NULL AND patch IS NULL", 65070),
        }
        for label, (clause, n) in queries.items():
            check(label, scalar("SELECT count(*) " + clause), n)
        check("source_counts", dict(db.sql("SELECT source_label,count(*) FROM pr_samples GROUP BY 1").fetchall()), PAPER)
        db.execute("CREATE TABLE paper_check(source_label VARCHAR, expected BIGINT, observed BIGINT)")
        db.executemany("INSERT INTO paper_check VALUES (?,?,?)",
                       [(key, n, checks["source_counts"][key]) for key, n in PAPER.items()])
        db.execute("CREATE TABLE provenance AS SELECT ? AS hf_revision, ? AS duckdb_version", [REV,duckdb.__version__])
        db.execute("COMMIT")
        db.execute("CHECKPOINT")

    # Re-open the materialized database and compare every exported PR with its source.
    with duckdb.connect(str(tmp), read_only=True) as db:
        for table in ("pr_samples", "shared_pr_samples"):
            target = staging / (table + ".parquet")
            db.sql(f"SELECT * FROM {table} ORDER BY pr_id").write_parquet(str(target), compression="zstd")
            check(table + "_export_diff", db.execute(f"""
              WITH output AS (FROM read_parquet(?))
              SELECT count(*) FROM ((FROM {table} EXCEPT ALL FROM output)
              UNION ALL (FROM output EXCEPT ALL FROM {table}))""", [str(target)]).fetchall()[0][0], 0)
        db.sql("FROM excluded_pr ORDER BY pr_id").write_csv(str(OUT/"excluded_pr.csv"), header=True)
        db.sql("FROM paper_check ORDER BY expected DESC").write_csv(str(RESULTS/"paper_check.csv"), header=True)
        db.execute((HERE / "lookup_github.sql").read_text(encoding="utf-8"))
        check("conflicting_pr_urls", scalar("SELECT count(DISTINCT pr_url) FROM conflicting_pr"), 56)
        check("non_conflicting_rows", scalar("SELECT count(*) FROM pr_without_url_conflicts"), 40086)
        db.sql("FROM conflicting_pr ORDER BY pr_url").write_csv(str(OUT/"conflicting_pr.csv"), header=True)
        for label, expected, actual in db.sql("FROM paper_check ORDER BY expected DESC").fetchall():
            print(f"{label}: expected={expected}, observed={actual}")
    tmp.replace(DB)
    for target in staging.glob("*.parquet"):
        target.replace(OUT / target.name)
    audit = {"revision": REV, "duckdb": duckdb.__version__, "files": {
        name: {"bytes": n, "sha256": sha} for name, (n, sha) in FILES.items()}, "checks": checks}
    (RESULTS/"phase1_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"PASS: {len(checks)} checks. {DB}")


if __name__ == "__main__":
    DB.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=DB.parent) as folder:
        run(Path(folder))
