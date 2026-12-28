-- 本文件由 build_v3.py 在五张原表导入 raw 后运行。每个样本键只出现一次。
CREATE TABLE excluded_pr AS
SELECT p.id AS pr_id, p.agent, p.repo_url, p.number, 'no_commit_record' AS reason
FROM raw.pull_request p ANTI JOIN raw.pr_commits c ON p.id = c.pr_id;

-- 保留重复文件键供审计。同一提交可能包含同路径的不同变更，不能按文件名强制去重。
CREATE TABLE repeated_file_keys AS
WITH repeated AS (
    SELECT pr_id, sha, filename, count(*) AS row_count
    FROM raw.pr_commit_details GROUP BY ALL HAVING count(*) > 1
)
SELECT r.*, count(DISTINCT (d.status,d.additions,d.deletions,d.changes,d.patch)) AS variants
FROM repeated r JOIN raw.pr_commit_details d
  ON r.pr_id=d.pr_id AND r.sha=d.sha AND r.filename IS NOT DISTINCT FROM d.filename
GROUP BY ALL;

-- 文件表先聚合，提交表的重复键在 Python 中检查内容一致后合并。
CREATE TABLE commit_links AS
WITH c AS (
    SELECT pr_id, sha, min(source_row) AS source_row, count(*) AS source_rows,
           first(message ORDER BY source_row) AS message
    FROM raw.pr_commits GROUP BY pr_id, sha
), d AS (
    SELECT pr_id, sha, count(*) AS detail_rows, count(filename) AS file_rows,
           count(patch) FILTER (WHERE filename IS NOT NULL) AS patch_rows
    FROM raw.pr_commit_details GROUP BY pr_id, sha
), r AS (
    SELECT DISTINCT pr_id, sha FROM repeated_file_keys
)
SELECT c.*, d.detail_rows, d.file_rows, d.patch_rows, r.sha IS NOT NULL AS repeated_file_key
FROM c LEFT JOIN d USING(pr_id,sha) LEFT JOIN r USING(pr_id,sha);
ALTER TABLE commit_links ADD PRIMARY KEY (pr_id, sha);

CREATE TABLE pr_samples AS
WITH summary AS (
    SELECT pr_id, count(*) AS n_commits, sum(source_rows)::BIGINT AS raw_commit_rows,
           count(message) AS n_messages, sum(file_rows)::BIGINT AS file_rows,
           sum(patch_rows)::BIGINT AS patch_rows, bool_or(repeated_file_key) AS repeated_file_key
    FROM commit_links GROUP BY pr_id
), pr AS (
    SELECT p.id AS pr_id, p.number, p.repo_url, p.title, p.body, p.created_at,
           p.agent AS source_label, 1 AS y
    FROM raw.pull_request p SEMI JOIN summary s ON p.id=s.pr_id
    UNION ALL
    SELECT id, number, repo_url, title, body, created_at, 'Human', 0
    FROM raw.human_pull_request
)
SELECT p.*, r.id AS repo_id, r.full_name, r.language, r.stars,
       min(y) OVER w <> max(y) OVER w AS shared_repo,
       s.n_commits, s.raw_commit_rows, s.n_messages, s.file_rows, s.patch_rows,
       s.repeated_file_key, s.raw_commit_rows >= 30 AS at_v3_limit
FROM pr p LEFT JOIN raw.repository r ON p.repo_url=r.url
LEFT JOIN summary s ON p.pr_id=s.pr_id
WINDOW w AS (PARTITION BY p.repo_url);
ALTER TABLE pr_samples ADD PRIMARY KEY (pr_id);

CREATE VIEW shared_pr_samples AS SELECT * FROM pr_samples WHERE shared_repo;
CREATE VIEW shared_repositories AS
SELECT repo_url, countif(y=1) AS agent_pr, countif(y=0) AS human_pr
FROM shared_pr_samples GROUP BY repo_url;

-- 完整关系保留原始明细行，避免原始提交多对多膨胀。
CREATE VIEW sample_details AS
SELECT p.repo_url,p.source_label,p.y,c.source_row,c.repeated_file_key,d.*
FROM pr_samples p JOIN commit_links c USING(pr_id)
JOIN raw.pr_commit_details d USING(pr_id,sha);
