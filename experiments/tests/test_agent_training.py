import unittest

import numpy as np
import pandas as pd

from src.models.agent_or_human.estimators import agent_weights, fit_predict
from src.models.agent_or_human.evaluation import paired_intervals
from src.models.agent_or_human.metrics import best_threshold, summarize
from src.models.agent_or_human.selection import fit_selectors


class TrainingTests(unittest.TestCase):
    def test_weights(self):
        labels = np.array([0,0,0,1,1,2])
        totals = np.bincount(labels,weights=agent_weights(labels))
        np.testing.assert_allclose(totals,[3,1.5,1.5])

    def test_impute_train_only(self):
        x = np.zeros((10,40),np.float32)
        x[:,0] = [1,2,3,4,5,6,7,np.nan,np.nan,999]
        x[:,39] = [3,1,4,5,7,6,2,9,10,12]
        x[:,5] = np.nan
        selectors = fit_selectors(x,np.arange(8))
        self.assertEqual(selectors['baseline'].columns,[0])
        self.assertIn(39,selectors['extended'].columns)
        self.assertEqual(selectors['baseline'].transform(x,np.array([8]))[0,0],4)

    def test_metrics(self):
        y = np.array([0,1,0,1])
        score = np.array([.1,.9,.4,.6])
        self.assertEqual(best_threshold(y,score),.6)
        self.assertEqual(summarize(y,score,score>=.6)['f1'],1.)
        frame = pd.DataFrame(dict(repo_id=[1,1,2,2],y=y,
                                  baseline_positive=score>=.6,extended_positive=score>=.6))
        ci = paired_intervals(frame,100)
        self.assertTrue((ci[['low','high']]==0).all().all())
