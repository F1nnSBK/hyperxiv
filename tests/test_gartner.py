"""Tests for Gartner Hype Cycle preprocessing, aliasing, and CLI integration."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from typer.testing import CliRunner

from hyperxiv import config
from hyperxiv.cli import app
from hyperxiv.gartner.preprocess import (
    PHASES,
    TIME_TO_PLATEAU_VALUES,
    load_aliases,
    load_hype_cycles,
    parse_as_of_month,
    save_hype_cycles,
)


class TestGartnerPreprocess(unittest.TestCase):
    def test_parse_as_of_month(self) -> None:
        self.assertEqual(parse_as_of_month("July 2024"), 7)
        self.assertEqual(parse_as_of_month("As of August 2018"), 8)
        self.assertEqual(parse_as_of_month("  september 2023 "), 9)
        with self.assertRaises(ValueError):
            parse_as_of_month("2024")
        with self.assertRaises(ValueError):
            parse_as_of_month("Smarch 2024")

    def test_golden_set_schema_and_invariants(self) -> None:
        df = load_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES)
        expected_cols = [
            "cycle",
            "cycle_group",
            "cycle_title",
            "year",
            "as_of_month",
            "as_of",
            "position_rank",
            "technology",
            "canonical_technology",
            "phase_code",
            "phase",
            "phase_order",
            "time_to_plateau",
            "source_file",
            "source_url",
        ]
        self.assertEqual(list(df.columns), expected_cols)
        self.assertEqual(len(df), 1400)
        self.assertEqual(df[["cycle", "year"]].drop_duplicates().shape[0], 44)
        self.assertFalse(df.isna().any().any())
        self.assertTrue(set(df["phase_code"]).issubset(PHASES))
        self.assertTrue(set(df["time_to_plateau"]).issubset(TIME_TO_PLATEAU_VALUES))
        self.assertTrue(df["as_of_month"].between(1, 12).all())
        self.assertEqual(
            df[["cycle", "year", "technology"]].drop_duplicates().shape[0],
            len(df),
        )
        self.assertEqual(
            df[["cycle", "year", "canonical_technology"]].drop_duplicates().shape[0],
            len(df),
        )

        # Deterministic ordering across repeated loads
        df_again = load_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES)
        pd.testing.assert_frame_equal(df, df_again)

    def test_curated_core_series_and_fixes(self) -> None:
        df = load_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES)

        ai_years = sorted(df.loc[df["cycle"] == "artificial_intelligence", "year"].unique())
        self.assertEqual(ai_years, list(range(2018, 2026)))

        et_years = sorted(df.loc[df["cycle"] == "emerging_technologies", "year"].unique())
        self.assertEqual(et_years, list(range(2010, 2026)))

        genai_years = sorted(df.loc[df["cycle"] == "generative_ai", "year"].unique())
        self.assertEqual(genai_years, [2023, 2024, 2025, 2026])

        # ET 2018 uses official Gartner Research report phase boundaries
        et_2018 = df[(df["cycle"] == "emerging_technologies") & (df["year"] == 2018)]
        et_2018_phases = dict(zip(et_2018["technology"], et_2018["phase_code"]))
        self.assertEqual(et_2018_phases["AI PaaS"], "PK")
        self.assertEqual(et_2018_phases["Smart Robots"], "PK")
        self.assertEqual(et_2018_phases["Quantum Computing"], "IT")
        self.assertEqual(
            et_2018["source_file"].iloc[0],
            "emerging-technologies/2018_gartner_hype_cycle_emerging_technologies.jpg",
        )

        # AI 2019 normalizes 'Knowledge Graphics' -> 'Knowledge Graphs'
        ai_2019_techs = set(df.loc[(df["cycle"] == "artificial_intelligence") & (df["year"] == 2019), "technology"])
        self.assertIn("Knowledge Graphs", ai_2019_techs)
        self.assertNotIn("Knowledge Graphics", ai_2019_techs)

        # Re-titled 2024 Finance AI chart
        fin_2024 = df[df["cycle"] == "finance_ai_and_advanced_analytics"]
        self.assertEqual(len(fin_2024), 35)
        self.assertEqual(fin_2024["year"].iloc[0], 2024)

    def test_canonical_aliases_preserve_verbatim_and_repair_trajectories(self) -> None:
        aliases = load_aliases(config.GARTNER_ALIASES)
        self.assertEqual(len(aliases), 29)

        df = load_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES)
        self.assertEqual(df["technology"].nunique(), 559)
        self.assertEqual(df["canonical_technology"].nunique(), 530)

        # RAG trajectory across GenAI 2023-2026 preserves raw 2023 spelling while unifying canonical name
        rag_genai = df[(df["cycle"] == "generative_ai") & (df["canonical_technology"] == "Retrieval-Augmented Generation")]
        self.assertEqual(list(rag_genai["year"]), [2023, 2024, 2025, 2026])
        self.assertEqual(rag_genai.loc[rag_genai["year"] == 2023, "technology"].iloc[0], "Retrieval Augmented Generation")

        # NLP spans 2018-2022 continuously in AI cycle
        nlp_ai = df[(df["cycle"] == "artificial_intelligence") & (df["canonical_technology"] == "Natural Language Processing")]
        self.assertEqual(list(nlp_ai["year"]), [2018, 2019, 2020, 2021, 2022])

        # Deep Learning spans 2018-2022 in AI cycle and 2020-2024 in DSML
        dl_ai = df[(df["cycle"] == "artificial_intelligence") & (df["canonical_technology"] == "Deep Learning")]
        self.assertEqual(list(dl_ai["year"]), [2018, 2019, 2020, 2021, 2022])

        # Cloud AI Services spans 2019-2025 continuously in AI cycle
        cloud_ai = df[(df["cycle"] == "artificial_intelligence") & (df["canonical_technology"] == "Cloud AI Services")]
        self.assertEqual(list(cloud_ai["year"]), list(range(2019, 2026)))

        # Conceptual reframings stay distinct
        canon_set = set(df["canonical_technology"])
        self.assertIn("Autonomous Agents", canon_set)
        self.assertIn("Agentic AI", canon_set)
        self.assertIn("AI Agents", canon_set)

    def test_fail_closed_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_aliases = tmp_path / "empty_aliases.json"
            empty_aliases.write_text(json.dumps({"schema_version": 1, "aliases": {}}), encoding="utf-8")

            with self.assertRaises(FileNotFoundError):
                load_hype_cycles(tmp_path / "missing.json", empty_aliases)

            base_cycle = {
                "cycle": "test_cycle",
                "cycle_group": "test_group",
                "cycle_title": "Hype Cycle for Test, 2024",
                "year": 2024,
                "as_of": "July 2024",
                "source_file": "test/2024.jpg",
                "source_url": "https://example.com/2024.jpg",
                "technologies": [
                    {"technology": "Alpha", "phase_code": "IT", "time_to_plateau": "2-5y"}
                ],
            }

            bad_phase = tmp_path / "bad_phase.json"
            c1 = json.loads(json.dumps(base_cycle))
            c1["technologies"][0]["phase_code"] = "INVALID"
            bad_phase.write_text(json.dumps({"schema_version": 1, "cycles": [c1]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hype_cycles(bad_phase, empty_aliases)

            bad_ttp = tmp_path / "bad_ttp.json"
            c2 = json.loads(json.dumps(base_cycle))
            c2["technologies"][0]["time_to_plateau"] = "unknown"
            bad_ttp.write_text(json.dumps({"schema_version": 1, "cycles": [c2]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hype_cycles(bad_ttp, empty_aliases)

            dup_tech = tmp_path / "dup_tech.json"
            c3 = json.loads(json.dumps(base_cycle))
            c3["technologies"].append({"technology": "alpha", "phase_code": "PK", "time_to_plateau": "5-10y"})
            dup_tech.write_text(json.dumps({"schema_version": 1, "cycles": [c3]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hype_cycles(dup_tech, empty_aliases)

            # Chained aliases rejected
            chained = tmp_path / "chained.json"
            chained.write_text(json.dumps({"schema_version": 1, "aliases": {"A": "B", "B": "C"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_aliases(chained)

            # Same-chart canonical collision rejected
            two_tech = tmp_path / "two_tech.json"
            c4 = json.loads(json.dumps(base_cycle))
            c4["technologies"].append({"technology": "Beta", "phase_code": "PK", "time_to_plateau": "5-10y"})
            two_tech.write_text(json.dumps({"schema_version": 1, "cycles": [c4]}), encoding="utf-8")
            colliding = tmp_path / "colliding.json"
            colliding.write_text(json.dumps({"schema_version": 1, "aliases": {"Beta": "Alpha"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hype_cycles(two_tech, colliding)

            # Stale alias key rejected
            stale = tmp_path / "stale.json"
            stale.write_text(json.dumps({"schema_version": 1, "aliases": {"Ghost": "Alpha"}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_hype_cycles(two_tech, stale)

    def test_save_parquet_and_cli_skip_overwrite(self) -> None:
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            out_parquet = Path(tmp) / "gartner_hype_cycles.parquet"
            n = save_hype_cycles(config.GARTNER_RAW, config.GARTNER_ALIASES, out_parquet)
            self.assertEqual(n, 1400)
            loaded = pd.read_parquet(out_parquet)
            self.assertEqual(len(loaded), 1400)
            self.assertIn("canonical_technology", loaded.columns)

            cli_out = Path(tmp) / "cli_gartner.parquet"
            with patch.object(config, "GARTNER_HYPE_CYCLES", cli_out):
                res1 = runner.invoke(app, ["gartner"])
                self.assertEqual(res1.exit_code, 0, res1.output)
                self.assertIn("saved 1400 Gartner entries", res1.output)
                self.assertTrue(cli_out.exists())

                res2 = runner.invoke(app, ["gartner"])
                self.assertEqual(res2.exit_code, 0, res2.output)
                self.assertIn("skip:", res2.output)

                res3 = runner.invoke(app, ["gartner", "--overwrite"])
                self.assertEqual(res3.exit_code, 0, res3.output)
                self.assertIn("saved 1400 Gartner entries", res3.output)


if __name__ == "__main__":
    unittest.main()
