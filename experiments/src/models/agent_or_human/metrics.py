import numpy as np
from math import sqrt
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_threshold(y, score):
    precision, recall, cut = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    return float(cut[np.argmax(f1[:-1])])


def summarize(y, score, predicted):
    tn, fp, fn, tp = np.bincount(2 * y.astype(np.int8) + predicted.astype(np.int8),
                                 minlength=4).tolist()
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / max(2 * tn + fp + fn, 1)
    return dict(n=len(y), roc_auc=roc_auc_score(y, score),
                average_precision=average_precision_score(y, score),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                f1=f1, weighted_f1=((tn + fp)*f1_neg + (tp + fn)*f1)/len(y),
                mcc=(tp*tn-fp*fn) / max(1, sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))),
                tp=tp, fp=fp, fn=fn, tn=tn)
