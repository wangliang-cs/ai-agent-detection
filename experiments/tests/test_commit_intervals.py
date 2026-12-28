"""Offline checks for the one feature added to the paper."""
import unittest
import duckdb
from src.preprocessing.build_agent_or_human import WINDOW, BASE, EXT


class IntervalTest(unittest.TestCase):
    def test_window(self):
        with duckdb.connect() as db:
            db.execute("""
                CREATE TEMP TABLE input_features AS SELECT i AS file_row_number, repo_id, sha,
                  stamp::TIMESTAMPTZ AS committer_date, false AS in_human_gen1,
                  period='old' AS in_human_gen2, period='human' AS in_human_gen3,
                  period='agent' AS in_agent_analysis_window, eligible AS patch_feature_eligible
                FROM (VALUES
                  (0,1,'a','2024-12-20 12:00:00+00','old',true),
                  (1,1,'b','2025-06-03 12:00:00+00','human',true),
                  (2,1,'c','2025-06-03 12:00:00+00','agent',true),
                  (3,2,'d','2025-06-03 12:00:01+00','agent',true),
                  (4,1,'e','2025-06-03 12:00:25+00','agent',true),
                  (5,1,'f','2025-06-03 12:00:21+00','human',false),
                  (6,1,'g','2025-06-03 12:00:23+00','excluded',true)
                ) AS t(i,repo_id,sha,stamp,period,eligible)
            """)
            db.execute(WINDOW)
            actual = db.sql("SELECT row_id,commit_interval_seconds FROM intervals ORDER BY row_id").fetchall()
            self.assertEqual(actual, [(0,None),(1,None),(2,0),(3,None),(4,4),(5,21)])

    def test_feature_lists(self):
        self.assertEqual(len(set(BASE)),39)
        self.assertEqual(EXT, BASE+['commit_interval_seconds'])
        self.assertTrue(all(k.startswith(('msg_', 'diff_', 'files_', 'style_', 'lex_')) for k in BASE))
        self.assertFalse(set(EXT) & {'y','source_label','outer_fold','sha','score','msg_post_strip_leak'})


if __name__ == "__main__":
    unittest.main()
