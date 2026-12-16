import unittest

import numpy as np
import pandas as pd

from hyperxiv.analysis.lead_lag import (
    compute_entry_event_study,
    compute_event_study,
    compute_peak_lags,
    extract_gartner_first_entries,
    extract_gartner_peaks,
    prepare_yearly_series,
)


def _synthetic_data():
    years = list(range(2010, 2022))
    rows = []
    # 5 technologies peaking on Gartner in 2015; arXiv peaks 2 years earlier (2013) for 4 of them and at 2015 for 1
    peak_map = {"TechA": 2013, "TechB": 2013, "TechC": 2013, "TechD": 2013, "TechE": 2015}
    for yr in years:
        drift = 0.01 * (yr - 2010)
        for tech, arxiv_pk in peak_map.items():
            bump = 0.05 * np.exp(-0.5 * ((yr - arxiv_pk) / 1.0) ** 2)
            rows.append(
                {
                    "scope": "all_cs",
                    "year": yr,
                    "n_papers_year": 1000,
                    "canonical_technology": tech,
                    "mean_cosine": 0.65 + drift + bump,
                    "n_ge_74": int(50 + 200 * bump),
                    "n_ge_76": int(20 + 200 * bump),
                    "n_ge_78": int(10 + 200 * bump),
                }
            )
    gartner = pd.DataFrame(
        [
            {"canonical_technology": tech, "year": 2015, "phase_code": "PK", "phase_order": 2}
            for tech in peak_map
        ]
        + [{"canonical_technology": "TooLate", "year": 2020, "phase_code": "PK", "phase_order": 2}]
    )
    return pd.DataFrame(rows), gartner


class TestLeadLagAnalysis(unittest.TestCase):
    def test_extract_gartner_peaks_respects_symmetric_window(self):
        _, gartner = _synthetic_data()
        peaks = extract_gartner_peaks(gartner, peak_year_min=2013, peak_year_max=2018)
        self.assertEqual(len(peaks), 5)
        self.assertNotIn("TooLate", set(peaks["canonical_technology"]))

    def test_detrending_recovers_true_lead_despite_secular_drift(self):
        yearly_raw, gartner = _synthetic_data()
        yearly = prepare_yearly_series(yearly_raw, scope="all_cs", year_min=2010, year_max=2021)
        peaks = extract_gartner_peaks(gartner, peak_year_min=2013, peak_year_max=2018)

        # Raw mean_cosine is pulled right by the +0.01/yr secular drift, whereas cross-sectional year z removes it.
        lags_det, summ_det = compute_peak_lags(yearly, peaks, "mean_cosine_xs_z", window_radius=3)
        self.assertEqual(summ_det["n_technologies"], 5)
        self.assertLess(summ_det["mean_lag_years"], 0.0)
        self.assertEqual(int(lags_det.loc[lags_det["canonical_technology"] == "TechA", "lag_years"].iloc[0]), -2)

    def test_event_study_has_complete_symmetric_axis(self):
        yearly_raw, gartner = _synthetic_data()
        yearly = prepare_yearly_series(yearly_raw, scope="all_cs", year_min=2010, year_max=2021)
        peaks = extract_gartner_peaks(gartner, peak_year_min=2013, peak_year_max=2018)
        es = compute_event_study(yearly, peaks, window_radius=3)
        self.assertEqual(es["rel_year"].tolist(), [-3, -2, -1, 0, 1, 2, 3])
        self.assertTrue((es["n_technologies"] == 5).all())


    def test_entry_event_study_tracks_pre_entry_activity(self):
        yearly_raw, gartner = _synthetic_data()
        yearly = prepare_yearly_series(yearly_raw, scope="all_cs", year_min=2010, year_max=2021)
        entries = extract_gartner_first_entries(gartner, entry_year_min=2013, entry_year_max=2018)
        es, stats = compute_entry_event_study(yearly, entries, window_radius=3, pre_hit_threshold=10)
        self.assertEqual(es["rel_year"].tolist(), [-3, -2, -1, 0, 1, 2, 3])
        self.assertEqual(stats["n_technologies"], 5)
        self.assertEqual(stats["pct_active_before_entry"], 100.0)


if __name__ == "__main__":
    unittest.main()
