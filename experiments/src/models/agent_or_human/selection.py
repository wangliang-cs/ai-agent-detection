from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits


def remove_correlated(corr, indices, cutoff=0.70):
    while len(indices) > 1:
        sub = np.abs(corr[np.ix_(indices, indices)])
        np.fill_diagonal(sub, 0)
        i, j = np.unravel_index(np.argmax(sub), sub.shape)
        if sub[i,j] < cutoff:
            break
        indices.pop(i if sub[i].sum() > sub[j].sum() else j)
    return indices


def remove_collinear(corr, indices, cutoff=5.0):
    while len(indices) > 1:
        matrix = corr[np.ix_(indices, indices)]
        try:
            vif = np.diag(np.linalg.inv(matrix))
        except np.linalg.LinAlgError:
            vif = np.full(len(indices), np.inf)
        vif = np.where(vif < 0, np.inf, vif)
        if np.max(vif) < cutoff:
            break
        indices.pop(int(np.argmax(vif)))
    return indices


@dataclass
class Selector:
    columns: list
    medians: list

    def transform(self, x, rows):
        out = np.empty((len(rows), len(self.columns)), dtype=np.float32)
        for j, (column, fill) in enumerate(zip(self.columns, self.medians)):
            values = x[rows, column]
            values[np.isnan(values)] = fill
            out[:,j] = values
        return out


def correlation_matrix(x):
    gram = x.T @ x
    scale = np.sqrt(gram.diagonal())
    return gram / np.outer(scale, scale)


@threadpool_limits.wrap(limits=4, user_api='blas')
def fit_selectors(x, rows):
    active, medians = [], {}
    values = np.empty((len(rows), x.shape[1]), dtype=np.float64, order='F')
    for j in range(x.shape[1]):
        column = x[rows, j]
        valid = column[~np.isnan(column)]
        if not valid.size or np.min(valid) == np.max(valid):
            continue
        median = float(np.median(valid))
        column[np.isnan(column)] = median
        medians[j] = median
        values[:,len(active)] = column
        active.append(j)
    values = values[:, :len(active)]
    values -= values.mean(axis=0)
    pearson = correlation_matrix(values)
    for j in range(len(active)):
        values[:,j] = rankdata(values[:,j]) - (len(rows)+1)/2
    spearman = correlation_matrix(values)
    selectors = {}
    for name, width in [('baseline',39), ('extended',40)]:
        subset = [i for i,c in enumerate(active) if c < width]
        keep = remove_collinear(pearson, remove_correlated(spearman, subset))
        columns = [active[i] for i in keep]
        selectors[name] = Selector(columns, [medians[j] for j in columns])
    return selectors
