# 论文实验

`experiments/` 独立于仓库中的 `detector/`。以下命令均在 `experiments/` 内执行，使用 Python 3.13。

## 目录结构

```text
experiments/
├── src/                         实验代码
│   ├── collection/              下载 AIDev v3 和论文公开数据，校验文件摘要
│   ├── preprocessing/           构建 DuckDB，关联 PR、提交和文件差异，计算提交间隔
│   └── features/                定义 39 项隐式特征，提供单条提交的提取示例
├── tests/                       验证特征列、时间窗口和同秒提交的处理
├── benchmarks/                  保存 AIDev 样本统计和论文数据核验基准
│   └── agent_or_human/          记录特征清单、各折样本数和缺失情况
├── data/                        本地 DuckDB 数据库
│   ├── raw/                     按来源存放原始 Parquet 文件
│   └── processed/               筛选后的 PR 样本和提交级训练数据
└── results/                     本地构建生成的核验记录和冲突 PR 清单
```

## 数据准备

```sh
python -m pip install -r requirements-phase1.txt
python src/collection/download_v3.py
python src/preprocessing/build_v3.py
python src/collection/download_agent_or_human.py
python src/preprocessing/build_agent_or_human.py
```

已有原始文件时可跳过下载。两个构建脚本都会校验输入文件摘要，并替换各自的本地数据库和导出文件。

- [AIDev v3](https://huggingface.co/datasets/hao-li/AIDev) 的五张表生成 `data/aidev_v3.duckdb`。用 `pr_samples`、`commit_links` 和 `sample_details` 查询 PR、提交和文件差异。在同一连接执行 `src/preprocessing/lookup_github.sql` 可定位原仓库，并查看 `conflicting_pr` 和排除冲突后的 `pr_without_url_conflicts`。论文样本计数保留两侧冲突行。
- [Agent or Human? 公开数据](https://doi.org/10.5281/zenodo.23069843) 生成 `data/agent_or_human.duckdb` 和 `data/processed/agent_or_human_rq2.parquet`。使用作者的提交级标签与遮蔽特征。视图 `rq2_39` 和 `rq2_40` 共用五折划分，后者增加同仓库、同研究时段内相邻提交的秒差。
- 本地运行输出写入 `results/`，核验基准保存在 `benchmarks/`。原始数据、数据库和运行输出均不纳入 Git。
