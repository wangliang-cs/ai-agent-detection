-- 仅在作者的三个连续观测窗口内计算。不以标签或 patch 质量切分历史。
-- input_features 是作者的遮蔽特征表，包含 Parquet file_row_number。
CREATE TEMP TABLE intervals AS
WITH windows AS (
    SELECT file_row_number AS row_id, repo_id, sha, committer_date,
           CASE WHEN in_human_gen1 THEN 'pre_llm'
                WHEN in_human_gen2 THEN 'llm'
                WHEN in_human_gen3 OR in_agent_analysis_window THEN 'agent'
           END AS era
    FROM input_features
), timeline AS (
    SELECT row_id, era, committer_date,
           lag(committer_date) OVER (
               PARTITION BY repo_id, era ORDER BY committer_date, sha
           ) AS previous_commit_utc
    FROM windows
    WHERE era IS NOT NULL
)
SELECT row_id, era, previous_commit_utc,
       date_diff('second',previous_commit_utc,committer_date) AS commit_interval_seconds
FROM timeline;
