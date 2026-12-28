-- 在已连接到 aidev_v3.duckdb 的会话中执行。仅创建临时视图。
CREATE OR REPLACE TEMP VIEW pr_github AS
WITH links AS (
    SELECT id, html_url FROM raw.pull_request
    UNION ALL
    SELECT id, html_url FROM raw.human_pull_request
)
SELECT p.pr_id, p.source_label, p.y, p.number, p.repo_url,
       replace(p.repo_url, 'https://api.github.com/repos/', 'https://github.com/') AS repository_url,
       l.html_url AS pr_url, p.repo_url || '/pulls/' || p.number AS pr_api_url,
       count(*) OVER (PARTITION BY l.html_url) AS url_rows
FROM pr_samples p JOIN links l ON p.pr_id=l.id;

CREATE OR REPLACE TEMP VIEW commit_github AS
SELECT g.*, c.sha, g.repository_url || '/commit/' || c.sha AS commit_url
FROM pr_github g JOIN commit_links c USING (pr_id);

CREATE OR REPLACE TEMP VIEW conflicting_pr AS
SELECT a.pr_url, a.source_label AS agent_label, a.pr_id AS agent_row_id,
       h.pr_id AS human_row_id
FROM pr_github a JOIN pr_github h USING (pr_url)
WHERE a.y=1 AND h.y=0;

-- 按网页链接同时剔除两侧冲突，只用于敏感性分析。
CREATE OR REPLACE TEMP VIEW pr_without_url_conflicts AS
SELECT p.* FROM pr_samples p JOIN pr_github g USING (pr_id) WHERE g.url_rows=1;

-- SELECT * FROM commit_github WHERE pr_id=3070687390;
-- SELECT * FROM commit_github WHERE sha='c15a4a36f683d4afd146fe17dd7b2f042b9c4f0a';
-- SELECT * FROM pr_github WHERE repository_url='https://github.com/crewAIInc/crewAI' AND number=3075;
