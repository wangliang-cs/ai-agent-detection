"""核对 AgenTag 的 AIDev v3 样本。默认只读，--export 可导出未清洗的 PR 文本。"""
import argparse
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests


REVISION = "68ed5f4b80d27a9e057fc57567f38bd322ac73ec"
BASE = f"https://huggingface.co/datasets/hao-li/AIDev/resolve/{REVISION}/"
EXPECTED = {"Claude_Code": 458, "Copilot": 4967, "Cursor": 1540,
            "Devin": 4822, "OpenAI_Codex": 21793}


def read_table(folder, name, columns):
    filename = name + ".parquet"
    if folder is None:
        response = requests.get(BASE + filename, timeout=(15, 90))
        response.raise_for_status()
        source = BytesIO(response.content)
    else:
        source = folder / filename
    return pd.read_parquet(source, engine="pyarrow", columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="从本地 v3 表目录读取，省略时联网读取")
    parser.add_argument("--export", type=Path, help="新建原始 PR 文本 Parquet 文件，不覆盖已有文件")
    args = parser.parse_args()
    cols = ["id", "number", "repo_url", "title", "body", "created_at"]
    ai = read_table(args.local, "pull_request", cols + ["agent"])
    human = read_table(args.local, "human_pull_request", cols)
    commits = read_table(args.local, "pr_commits", ["pr_id", "sha", "message"])
    ids = pd.concat([ai.id, human.id])
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("PR id 缺失、重复或跨类别重叠，请检查版本")
    # 半连接只判断是否存在记录，避免一条 PR 因多次提交而重复。
    matched = ai.loc[ai.id.isin(commits.pr_id)].copy()
    coverage = human.id.isin(commits.pr_id).sum()
    shared = set(matched.repo_url.dropna()) & set(human.repo_url.dropna())
    counts = matched.agent.value_counts().to_dict()
    print(f"Agent PR: {len(ai)} -> {len(matched)}  {counts}")
    print(f"Human PR: {len(human)}, with commits: {coverage}, shared repos: {len(shared)}")
    print(f"Commit rows: {len(commits)}, duplicate (pr_id,sha) beyond first: "
          f"{commits.duplicated(['pr_id', 'sha']).sum()}, missing messages: "
          f"{commits.message.isna().sum()}, max rows per PR: {commits.groupby('pr_id').size().max()}")
    if (len(ai), counts, len(human), coverage, len(shared)) != (33596, EXPECTED, 6618, 0, 810):
        raise ValueError("与论文及 v3 核验结果不一致，请检查来源和过滤规则")
    pr = pd.concat([matched.assign(y=1), human.assign(y=0, agent="Human")],
                   ignore_index=True).rename(columns={"id": "pr_id", "agent": "source_label"})
    pr["shared_repo"] = pr.repo_url.isin(shared)
    print(pr.groupby(["shared_repo", "y"]).size())
    if args.export:
        # 保留原始文本供审计。建模前另行去除署名，严禁将标签、URL 等输入编码器。
        with args.export.open("xb") as out:
            pr.to_parquet(out, index=False, engine="pyarrow")
        print(f"Exported {len(pr)} raw PRs to {args.export}")


if __name__ == "__main__":
    main()
