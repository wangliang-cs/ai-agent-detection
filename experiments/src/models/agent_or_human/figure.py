import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
import pandas as pd
import numpy as np

from .dataset import FIGURES, METRICS
from .evaluation import evaluate

INK = '#142e48'
TEAL = '#007970'
GREY = '#506781'


def chart_font(weight):
    available = {font.name for font in fontManager.ttflist}
    for family in ('Microsoft YaHei', 'Noto Sans CJK SC', 'PingFang SC', 'SimHei'):
        if family in available:
            return FontProperties(family=family, weight=weight)
    raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC to render figures')


def draw_reference():
    folder = METRICS / 'reference'
    row = pd.read_csv(folder / 'author_metrics.csv').iloc[0]
    fig = plt.figure(figsize=(10,5),facecolor='white')
    font = chart_font('normal')
    bold = chart_font('bold')
    fig.text(.06,.86,'XGBoost 标出的提交中，有多少属于 Agent？',
             fontproperties=bold,fontsize=20,color=INK)
    fig.text(.06,.77,f'作者公开预测复核   /   {row.n:,.0f} 次提交   /   Agent 占 {(row.tp+row.fn)/row.n:.2%}',
             fontproperties=font,fontsize=11,color=GREY)
    for y, title, rate, other, name in [
            (.53,'查准率',row.precision,row.fp,'误报'),
            (.26,'召回率',row.recall,row.fn,'漏检')]:
        fig.text(.06,y+.04,title,fontproperties=font,fontsize=12,color=INK)
        fig.text(.06,y-.045,f'{rate:.2%}',fontproperties=bold,fontsize=18,color=TEAL)
        ax=fig.add_axes([.24,y,.69,.072])
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.axvspan(0,rate,color=TEAL)
        ax.axvspan(rate,1,color='#dce6ec')
        ax.set_axis_off()
        fig.text(.24,y-.065,f'检出 {row.tp:,.0f}',fontproperties=font,fontsize=11,color=TEAL)
        fig.text(.93,y-.065,f'{name} {other:,.0f}',fontproperties=font,fontsize=11,color=GREY,ha='right')
    fig.text(.06,.06,'按作者各折阈值判定，汇总五折计数。来源   Agent or Human?  RQ2  ·  Zenodo 23069843',
             color=GREY,fontproperties=font,fontsize=10)
    fig.savefig(FIGURES/'author_check.png',dpi=180)
    plt.close(fig)


def draw(engine, metrics, ci):
    title = '直方图梯度提升树（scikit-learn）'
    fig = plt.figure(figsize=(11.2,6.4),facecolor='white')
    font = chart_font('normal')
    bold = chart_font('bold')

    def label(x,y,s,size=12,color=INK,strong=False,align='left'):
        fig.text(x,y,s,fontproperties=bold if strong else font,fontsize=size,
                 color=color,ha=align,va='center')

    label(.06,.92,'加入提交间隔后，检测效果如何变化？',22,strong=True)
    label(.06,.848,f'{title}    /    2,704,768 次提交    /    1,226 个仓库    /    五折测试',11,GREY)
    label(.06,.735,'指标',11,GREY)
    label(.235,.735,'原 39 项',11,GREY,align='right')
    label(.355,.735,'加间隔',11,GREY,align='right')
    label(.59,.735,'变化与 95% 置信区间（百分点）',11,GREY,align='center')
    label(.94,.735,'变化（百分点）',11,GREY,align='right')
    ax=fig.add_axes([.42,.29,.34,.39])
    ax.set_ylim(-.5,2.5)
    limit = max(1, np.ceil(np.abs(ci[['low','high']]).max().max()*110))
    ax.set_xlim(-limit,limit)
    ax.axvline(0,color=GREY,lw=1,ls='--')
    ax.set_xticks([-limit,0,limit], [f'−{limit:g}', '0', f'+{limit:g}'])
    ax.tick_params(axis='x',labelcolor=GREY,length=0,pad=5)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    for i,(cn,row) in enumerate(zip(['查准率','召回率','Agent F1'],ci.itertuples())):
        y=.29+.13*(2.5-i)
        label(.06,y,cn,strong=True)
        for x,name in zip([.235,.355],['baseline','extended']):
            label(x,y,f'{metrics.at[name,row.metric]:.2%}',12,align='right')
        ax.plot([row.low*100,row.high*100],[2-i,2-i],color=TEAL,lw=2.5)
        ax.scatter(row.delta*100,2-i,color=TEAL,s=75,zorder=4)
        label(.94,y+.017,f'{row.delta*100:+.2f}',14,TEAL,True,'right')
        label(.94,y-.026,f'[{row.low*100:+.2f}, {row.high*100:+.2f}]',10,GREY,align='right')
    label(.06,.16,'点为加入间隔后的指标减去原指标，横线为按仓库配对重采样 1,000 次得到的区间。',10,GREY)
    label(.06,.108,'间隔按同一仓库内相邻样本提交的 UTC 时间计算。各模型独立在验证集上选择 F1 最大的阈值。',10,GREY)
    label(.06,.055,'数据来源   Agent or Human?   ·   Zenodo 23069843     /     本地重训',9,GREY)
    fig.savefig(FIGURES/f'{engine}_interval_effect.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine',choices=['hist','reference'],required=True)
    engine = parser.parse_args().engine
    FIGURES.mkdir(parents=True, exist_ok=True)
    if engine == 'reference':
        draw_reference()
        raise SystemExit
    metrics,ci = evaluate(engine)
    draw(engine,metrics,ci)
    print(metrics.to_string())
    print(ci.to_string())
