import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

LOCAL = dict(max_iter=150, max_depth=4, learning_rate=0.08, l2_regularization=1.0,
             max_features=0.8, early_stopping=False)


def agent_weights(labels):
    counts = np.bincount(labels)
    agents = np.count_nonzero(counts[1:])
    if not agents or not counts[0]:
        raise ValueError('Both classes required')
    weights = len(labels) / (2.0 * counts[labels])
    weights[labels > 0] /= agents
    return weights.astype(np.float32)


def fit_predict(x_train, labels, x_eval):
    estimator = HistGradientBoostingClassifier(random_state=42, **LOCAL)
    estimator.fit(x_train, (labels > 0).astype(np.int8), sample_weight=agent_weights(labels))
    return estimator.predict_proba(x_eval)[:, 1]
