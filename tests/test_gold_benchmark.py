import unittest

import numpy as np
import pandas as pd

from hyperxiv.gold.benchmark import (
    apply_ordinal_thresholds,
    contradiction_summary,
    error_breakdown_by_method,
    evaluate_predictions,
    mcnemar_pairwise,
    predict_exact_keyword,
    tune_ordinal_thresholds,
)


class TestGoldBenchmark(unittest.TestCase):
    def test_predict_exact_keyword_title_abstract_and_boundaries(self):
        df = pd.DataFrame(
            {
                "title": [
                    "Advances in Edge AI for Drones",
                    "Neural Scheduling",
                    "Knowledge Base",
                    "Prompt Engineering Systems",
                ],
                "abstract": [
                    "We deploy models.",
                    "Discusses Edge AI briefly in passing.",
                    "Discusses knowledge-aid tools only.",
                    "Unrelated body.",
                ],
                "technology": ["Edge AI", "Edge AI", "Edge AI", "Prompt Engineering"],
            }
        )
        preds = predict_exact_keyword(df)
        self.assertEqual(preds.tolist(), [2, 1, 0, 2])

    def test_tune_ordinal_thresholds_separates_ordered_classes(self):
        scores = np.array([0.1, 0.15, 0.2, 0.25, 0.5, 0.55, 0.6, 0.85, 0.9, 0.95])
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
        tuned = tune_ordinal_thresholds(scores, labels, n_grid=40)
        self.assertLessEqual(tuned["t1"], tuned["t2"])
        preds = apply_ordinal_thresholds(scores, tuned["t1"], tuned["t2"])
        self.assertEqual(preds.tolist(), labels.tolist())
        self.assertAlmostEqual(tuned["val_kappa_linear"], 1.0, places=6)

    def test_mcnemar_pairwise_exact_and_identical(self):
        y = np.array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2])
        a = np.array([0, 0, 1, 1, 2, 2, 2, 2, 2, 2])
        b = np.array([0, 0, 1, 1, 0, 0, 0, 0, 0, 0])
        identical = mcnemar_pairwise(y, a, a)
        self.assertEqual(identical["discordant"], 0)
        self.assertEqual(identical["p_value"], 1.0)

        diff = mcnemar_pairwise(y, a, b, core_only=True)
        self.assertEqual(diff["a_only_correct"], 6)
        self.assertEqual(diff["b_only_correct"], 0)
        self.assertAlmostEqual(diff["p_value"], 2 * (0.5 ** 6), places=6)

    def test_evaluate_predictions_perfect_and_auc(self):
        y = np.array([0, 0, 0, 1, 1, 2, 2])
        scores = np.array([0.1, 0.2, 0.3, 0.5, 0.6, 0.8, 0.9])
        res = evaluate_predictions(y, y, scores=scores)
        self.assertAlmostEqual(res["raw_agreement"], 1.0)
        self.assertAlmostEqual(res["kappa_linear"], 1.0)
        self.assertAlmostEqual(res["core_f1"], 1.0)
        self.assertAlmostEqual(res["roc_auc_core"], 1.0)
        self.assertAlmostEqual(res["roc_auc_any"], 1.0)


    def test_error_breakdown_and_contradiction_summary(self):
        df = pd.DataFrame(
            {
                "label": [0, 1, 2, 2],
                "label_darian": [0, 2, 2, 2],
                "label_finn": [0, 1, 2, 1],
                "llm_unanimous": [True, False, True, True],
                "pred_exact": [0, 0, 2, 0],
                "pred_tfidf": [1, 0, 2, 0],
                "pred_emb_raw": [0, 2, 2, 0],
                "pred_emb_z": [2, 0, 2, 0],
                "label_llm": [0, 2, 2, 2],
            }
        )
        eb = error_breakdown_by_method(df).set_index("method")
        self.assertEqual(int(eb.loc["Exact Keyword", "core_fn"]), 1)
        self.assertEqual(int(eb.loc["LLM Judge", "core_fp_from_1"]), 1)
        self.assertEqual(int(eb.loc["Embedding (z-norm)", "core_fp_from_0"]), 1)

        cs = contradiction_summary(df).set_index("subset")
        self.assertAlmostEqual(float(cs.loc["Humans agreed (pre-consensus)", "llm_exact_acc"]), 1.0)
        self.assertAlmostEqual(float(cs.loc["Humans disagreed (pre-consensus)", "llm_exact_acc"]), 0.5)
        self.assertAlmostEqual(float(cs.loc["LLM 3 runs split", "llm_core_fp_rate"]), 1.0)


if __name__ == "__main__":
    unittest.main()
