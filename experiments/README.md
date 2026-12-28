# 论文实验

`experiments/` 独立于仓库中的 `detector/`。以下命令均在 `experiments/` 内执行，使用 Python 3.13。

## 目录结构

```text
experiments/
├── src/                         实验代码
│   ├── collection/              下载数据并校验文件摘要
│   ├── preprocessing/           构建 DuckDB，关联 PR、提交和文件差异，计算提交间隔
│   ├── features/                定义 39 项隐式特征，演示单条提交的提取过程
│   └── models/agent_or_human/   复算作者指标，筛选特征，训练和评估模型
├── tests/                       提交间隔、特征筛选和分类指标测试
├── data/                        本地数据库
│   ├── raw/                     按来源存放原始 Parquet 文件
│   └── processed/               PR 和提交样本、排除及冲突 PR 清单
└── results/
    ├── figures/                 结果图
    ├── metrics/                 数据核验记录、汇总和逐折指标
    ├── environment.json         运行环境与各折保存时间
    ├── models/                  本地模型参数和特征筛选记录
    └── predictions/             本地逐条预测
```

## 实验结果

作者公开的 XGBoost 预测覆盖 2,704,768 条提交。按原阈值复算，查准率为 18.41%，召回率为 47.30%。[查看作者指标](results/metrics/reference/author_metrics.csv)

![作者预测复算](results/figures/author_check.png)

scikit-learn 五折对照中，加入同仓库相邻提交间隔后，查准率提高 0.80 个百分点，召回率下降 0.97 个百分点。Agent F1 变化的 95% 区间包含零。[查看对照指标](results/metrics/hist/summary.csv)

![直方图梯度提升树对照](results/figures/hist_interval_effect.png)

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
- [样本核验](results/metrics/aidev_v3/paper_check.csv) 和 [特征清单](results/metrics/agent_or_human/audit.json) 随代码保存。数据、模型和逐条预测只保留在本地。

## Agent or Human? 提交检测

完成上面的提交级数据准备后，执行以下命令。单元测试可在没有数据的环境中运行。

```sh
python -m pip install -r requirements-training.txt
python -m unittest discover -s tests
python -m src.models.agent_or_human.reference
python -m src.models.agent_or_human.figure --engine reference
python -m src.models.agent_or_human.experiment --engine hist
python -m src.models.agent_or_human.figure --engine hist
```


- `reference` 复算[论文表 6](https://arxiv.org/html/2610.36229v1#S4.SS2) 的作者预测。`hist` 用 scikit-learn 固定参数做对照，每轮按仓库分为三折训练、一折验证、一折测试。
- `experiment` 自动跳过已有预测的折。修改参数或样本后，先将 `results/models/<engine>/` 和 `results/predictions/<engine>/` 移至其他位置再重训。`figure` 汇总五折并制图，需安装微软雅黑或 Noto Sans CJK SC 等中文字体。
- [实验指标](results/metrics/) 中的 `baseline` 和 `extended` 分别对应筛选前的 39 项和 40 项候选特征。`delta` 为后者减前者，`paired_intervals.csv` 为按仓库配对抽样的 95% 区间。
