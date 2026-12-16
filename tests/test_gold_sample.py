"""Tests for random gold-set sampling and CLI integration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from typer.testing import CliRunner

from hyperxiv import config
from hyperxiv.cli import app
from hyperxiv.gartner.preprocess import load_hype_cycles
from hyperxiv.gold.sample import (
    ANCHOR_CYCLE,
    ANCHOR_YEAR,
    TARGET_TECHNOLOGIES,
    build_gold_sample,
    filter_corpus,
    save_gold_sample,
    to_labeling_sheet,
    validate_target_technologies,
)


def _synthetic_papers() -> pd.DataFrame:
    """Create a deterministic multi-year corpus spanning primary and cross-listed cs.AI papers."""
    rows: list[dict] = []
    idx = 0
    for year in (2022, 2023, 2024, 2025, 2026):
        for rep in range(50):
            idx += 1
            primary = "cs.AI" if rep < 40 else "cs.CL"
            cats = ["cs.AI"] if rep < 40 else ["cs.CL", "cs.AI"]
            rows.append(
                {
                    "id": f"{year % 100:02d}01.{idx:05d}",
                    "date": pd.Timestamp(f"{year}-06-{(rep % 28) + 1:02d}"),
                    "primary_category": primary,
                    "categories": cats,
                    "title": f"Paper title {idx}",
                    "abstract": f"Abstract text for paper {idx}.",
                }
            )
    return pd.DataFrame(rows)


class TestGoldSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gartner = load_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES)
        cls.papers = _synthetic_papers()

    def test_target_technologies_exist_in_ai_2024(self) -> None:
        ordered = validate_target_technologies(self.gartner)
        self.assertEqual(len(ordered), 10)
        self.assertEqual(set(ordered), set(TARGET_TECHNOLOGIES))

    def test_filter_corpus_primary_vs_cross_listed(self) -> None:
        primary = filter_corpus(self.papers, category="cs.AI", start_year=2023, end_year=2025, primary_only=True)
        cross = filter_corpus(self.papers, category="cs.AI", start_year=2023, end_year=2025, primary_only=False)
        self.assertEqual(len(primary), 120)
        self.assertEqual(len(cross), 150)
        self.assertTrue((primary["primary_category"] == "cs.AI").all())
        self.assertTrue(primary["year"].between(2023, 2025).all())
        self.assertTrue(cross["year"].between(2023, 2025).all())

    def test_build_gold_sample_random_and_deterministic(self) -> None:
        s1 = build_gold_sample(self.papers, self.gartner, n=100, seed=42)
        s2 = build_gold_sample(self.papers, self.gartner, n=100, seed=42)
        s3 = build_gold_sample(self.papers, self.gartner, n=100, seed=7)
        pd.testing.assert_frame_equal(s1, s2)
        self.assertNotEqual(s1["paper_id"].tolist(), s3["paper_id"].tolist())

        self.assertEqual(len(s1), 100)
        self.assertEqual(s1["paper_id"].nunique(), 100)
        self.assertEqual(list(s1["item_id"]), list(range(1, 101)))
        self.assertTrue(s1["year"].between(2023, 2025).all())
        self.assertTrue((s1["primary_category"] == "cs.AI").all())

        ordered = validate_target_technologies(self.gartner)
        sheet = to_labeling_sheet(s1, technologies=ordered)
        self.assertEqual(list(sheet.columns), ["item_id", "title", "abstract", *ordered])
        for tech in ordered:
            self.assertTrue((sheet[tech] == "").all())

    def test_fail_closed_validation(self) -> None:
        with self.assertRaises(ValueError):
            validate_target_technologies(self.gartner, technologies=("Nonexistent Tech",))
        with self.assertRaises(ValueError):
            validate_target_technologies(self.gartner, cycle="missing_cycle", year=ANCHOR_YEAR)
        with self.assertRaises(ValueError):
            filter_corpus(self.papers, start_year=2025, end_year=2023)
        with self.assertRaises(ValueError):
            build_gold_sample(self.papers, self.gartner, n=0, cycle=ANCHOR_CYCLE, anchor_year=ANCHOR_YEAR)
        with self.assertRaises(ValueError):
            build_gold_sample(self.papers.head(5), self.gartner, n=100)

    def test_save_and_cli_skip_overwrite(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            papers_path = tmp_path / "arxiv_papers.parquet"
            gartner_path = tmp_path / "gartner_hype_cycles.parquet"
            sample_out = tmp_path / "gold_sample.parquet"
            sheet_out = tmp_path / "gold_labeling_sheet.csv"

            self.papers.to_parquet(papers_path, index=False)
            self.gartner.to_parquet(gartner_path, index=False)

            n = save_gold_sample(papers_path, gartner_path, sample_out, sheet_out)
            self.assertEqual(n, 100)
            self.assertEqual(len(pd.read_parquet(sample_out)), 100)
            self.assertEqual(len(pd.read_csv(sheet_out)), 100)

            cli_sample = tmp_path / "cli_gold_sample.parquet"
            cli_sheet = tmp_path / "cli_gold_sheet.csv"
            with (
                patch.object(config, "ARXIV_PAPERS", papers_path),
                patch.object(config, "GARTNER_HYPE_CYCLES", gartner_path),
                patch.object(config, "GOLD_SAMPLE", cli_sample),
                patch.object(config, "GOLD_LABELING_SHEET", cli_sheet),
            ):
                r1 = runner.invoke(app, ["gold-sample"])
                self.assertEqual(r1.exit_code, 0, r1.output)
                self.assertIn("saved 100 gold-set papers", r1.output)

                r2 = runner.invoke(app, ["gold-sample"])
                self.assertEqual(r2.exit_code, 0, r2.output)
                self.assertIn("skip:", r2.output)

                r3 = runner.invoke(app, ["gold-sample", "--overwrite", "--include-cross-listed"])
                self.assertEqual(r3.exit_code, 0, r3.output)
                self.assertIn("saved 100 gold-set papers", r3.output)


if __name__ == "__main__":
    unittest.main()
