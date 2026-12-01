"""Run with python -m unittest discover -s tests -v. Fixtures never enter the app."""

import codecs
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.loading import (
    ENCODINGS, MAX_FILE_BYTES, DatasetValidationError, load_csv, unique_headers,
)
from src.datasets.profiling import classify_feature, preview_rows, profile_columns
from src.datasets.state import ACTIVE_KEY, clear_dataset, initialize_state, replace_dataset
from src.ui.dataset_explorer import receive_upload

ROOT = Path(__file__).resolve().parents[1]


class LoadingTests(unittest.TestCase):
    def test_valid_csv_and_missing_values(self):
        data = load_csv("sample.CSV", b"age,city,score\n21,Delhi,3.5\n,London,\n")
        self.assertEqual(data.frame.shape, (2, 3))
        self.assertEqual(data.frame.isna().sum().to_dict(), {"age": 1, "city": 0, "score": 1})

    def test_empty_files_and_header_only(self):
        for data in (b"", b" \n\t", codecs.BOM_UTF8, b"a,b\n", b"\n\n"):
            with self.subTest(data=data), self.assertRaises(DatasetValidationError):
                load_csv("empty.csv", data)

    def test_invalid_extension(self):
        for name in ("file.xlsx", "file.csv.exe", "file.txt", "csv"):
            with self.subTest(name=name), self.assertRaises(DatasetValidationError):
                load_csv(name, b"a,b\n1,2\n")

    def test_renamed_binary_document(self):
        with self.assertRaises(DatasetValidationError):
            load_csv("disguised.csv", b"%PDF-1.7\nnot a CSV\n")

    def test_malformed_files(self):
        for data in (b'a,b\n1,2,3\n', b'a,b\n1\n', b'a,b\n"unterminated,2',
                     b'a,b\n"closed"junk,2\n', b'a;b\n1;2\n', b'a,b\n1,\x00\n'):
            with self.subTest(data=data), self.assertRaises(DatasetValidationError):
                load_csv("bad.csv", data)

    def test_quoted_commas_newlines_and_blank_lines(self):
        frame = load_csv("good.csv", b'\na,b\n"hello, world","two\nlines"\n\n').frame
        self.assertEqual(frame.iloc[0].tolist(), ["hello, world", "two\nlines"])

    def test_duplicate_and_blank_headers_no_data_loss(self):
        loaded = load_csv("names.csv", b"a,a,a__2,,column_4, a \n1,2,3,4,5,6\n")
        self.assertEqual(len(set(loaded.frame.columns)), 6)
        self.assertEqual(loaded.frame.iloc[0].tolist(), [1, 2, 3, 4, 5, 6])
        self.assertEqual(loaded.frame.columns[2], "a__2")
        self.assertEqual(len(loaded.renamed_columns), 3)

    def test_header_collision_combinations(self):
        names, _ = unique_headers(["", "column_1", "column_1__2", "x", "x", "x__2"])
        self.assertEqual(len(set(names)), 6)
        self.assertEqual(names[1:3], ["column_1", "column_1__2"])

    def test_encodings(self):
        text = "name,city\nChloé,Paris\n"
        for codec in ("utf-8-sig", "utf-16"):
            self.assertEqual(load_csv("text.csv", text.encode(codec)).frame.iloc[0, 0], "Chloé")
        with self.assertRaises(DatasetValidationError):
            load_csv("legacy.csv", text.encode("cp1252"))
        self.assertEqual(load_csv("legacy.csv", text.encode("cp1252"), ENCODINGS[1]).frame.iloc[0, 0], "Chloé")

    def test_file_and_shape_limits(self):
        with self.assertRaises(DatasetValidationError):
            load_csv("large.csv", b"x" * (MAX_FILE_BYTES + 1))
        for limit, data in (("MAX_COLUMNS", b"a,b\n1,2\n"),
                            ("MAX_ROWS", b"a\n1\n2\n"),
                            ("MAX_CELLS", b"a,b\n1,2\n")):
            with patch("src.datasets.loading." + limit, 1), self.assertRaises(DatasetValidationError):
                load_csv("large.csv", data)

    def test_literal_na_labels_are_preserved(self):
        frame = load_csv("values.csv", b"x,y\nNA,\nNULL,N/A\n").frame
        self.assertEqual(frame.x.tolist(), ["NA", "NULL"])
        self.assertTrue(pd.isna(frame.y.iloc[0]))

    def test_one_column_and_all_missing_data(self):
        self.assertEqual(load_csv("single.csv", b"value\n10\n20\n").frame.shape, (2, 1))
        frame = load_csv("missing.csv", b"a,b\n,\n,\n").frame
        self.assertTrue(frame.isna().all().all())


class ProfilingTests(unittest.TestCase):
    def test_feature_types_and_counts(self):
        data = b"customer_id,score,city,active,date,empty\n1,2.5,Delhi,yes,2026-01-01,\n2,3.5,,no,2026-01-02,\n"
        frame = load_csv("mixed.csv", data).frame
        before = frame.copy(deep=True)
        columns = profile_columns(frame).set_index("Column")
        self.assertEqual(columns["Feature type"].to_dict(), {
            "customer_id": "categorical", "score": "numerical", "city": "categorical",
            "active": "boolean", "date": "datetime", "empty": "other",
        })
        self.assertEqual(columns.loc["city", ["Non-null", "Missing", "Unique"]].tolist(), [1, 1, 1])
        pd.testing.assert_frame_equal(frame, before)

    def test_integer_heuristic_and_small_numeric_samples(self):
        self.assertEqual(classify_feature(pd.Series([1, 2] * 100), "group")[0], "categorical")
        self.assertEqual(classify_feature(pd.Series([10, 20, 30]), "age")[0], "numerical")
        self.assertEqual(classify_feature(pd.Series([True, False]), "flag")[0], "boolean")

    def test_ambiguous_and_invalid_dates_remain_text(self):
        for values in (["01/02/03", "02/03/04"], ["2026-01-01", "2026-02-30"], ["2026-01-01", "unknown"]):
            self.assertEqual(classify_feature(pd.Series(values), "date")[0], "categorical")

    def test_large_preview_is_bounded_and_source_untouched(self):
        frame = pd.DataFrame({f"c{i}": range(10_000) for i in range(80)})
        result = preview_rows(frame, 100_000, list(frame.columns))
        self.assertEqual(result.shape, (500, 50))
        self.assertEqual(frame.shape, (10_000, 80))

    def test_large_csv_load_then_preview(self):
        frame = load_csv("large.csv", ("value,category\n" + "2.5,A\n" * 20_000).encode()).frame
        self.assertEqual(len(frame), 20_000)
        self.assertEqual(preview_rows(frame, 500, list(frame.columns)).shape, (500, 2))


class StateTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        initialize_state(self.state)

    def test_replacement_and_invalid_replacement(self):
        first = replace_dataset(self.state, "one.csv", b"x\n1\n")
        with self.assertRaises(DatasetValidationError):
            replace_dataset(self.state, "bad.csv", b"x,y\n1\n")
        self.assertIs(self.state[ACTIVE_KEY], first)
        second = replace_dataset(self.state, "two.csv", b"y,z\n2,3\n")
        self.assertIs(self.state[ACTIVE_KEY], second)
        self.assertEqual(list(second.frame.columns), ["y", "z"])

    def test_identical_upload_not_reprocessed(self):
        first = replace_dataset(self.state, "one.csv", b"x\n1\n")
        with patch("src.datasets.state.load_csv", side_effect=AssertionError("Unexpected parse")):
            self.assertIs(replace_dataset(self.state, "one.csv", b"x\n1\n"), first)

    def test_clear_and_session_isolation(self):
        replace_dataset(self.state, "one.csv", b"x\n1\n")
        other = {}
        initialize_state(other)
        self.assertIsNone(other[ACTIVE_KEY])
        self.state["dataset_preview_columns"] = ["x"]
        clear_dataset(self.state)
        self.assertIsNone(self.state[ACTIVE_KEY])
        self.assertNotIn("dataset_preview_columns", self.state)
        self.assertEqual(self.state["dataset_upload_generation"], 1)


class PageTests(unittest.TestCase):
    def test_empty_page(self):
        app = AppTest.from_file(str(ROOT / "src/views/dataset_explorer.py")).run(timeout=20)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.dataframe), 0)

    def test_active_page_preview_controls_and_clear(self):
        state = {}
        active = replace_dataset(state, "test.csv", ("x,y\n" + "1,A\n" * 600).encode())
        app = AppTest.from_file(str(ROOT / "src/views/dataset_explorer.py"))
        app.session_state[ACTIVE_KEY] = active
        app.run(timeout=20)
        self.assertFalse(app.exception)
        self.assertEqual(app.dataframe[0].value.shape, (25, 2))
        app.selectbox(key="dataset_preview_rows").set_value(500).run()
        self.assertEqual(app.dataframe[0].value.shape, (500, 2))
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state[ACTIVE_KEY])
        self.assertEqual(len(app.dataframe), 0)

    def test_navigation_preserves_dataset_without_reprocessing(self):
        state = {}
        active = replace_dataset(state, "test.csv", b"x,y\n1,A\n")
        app = AppTest.from_file(str(ROOT / "main.py"))
        app.session_state[ACTIVE_KEY] = active
        with patch("src.datasets.state.load_csv", side_effect=AssertionError("Unexpected parse")):
            app.run(timeout=20)
            from streamlit.util import calc_hash
            from src.config import VIEWS
            for title in ('Dataset Explorer', 'Experiments', 'Dataset Explorer'):
                slug = next(slug for name,slug,_ in VIEWS if name==title)
                # AppTest.switch_page ignores custom URL slugs; use the registered route.
                app._page_hash = calc_hash(slug)
                app.run(timeout=20).run(timeout=20)
                self.assertFalse(app.exception)
                self.assertEqual(app.title[0].value, title)
                if title == 'Dataset Explorer':
                    self.assertTrue(app.get('file_uploader'))
                    self.assertTrue(app.dataframe)
                else:
                    self.assertIsNotNone(app.selectbox(key=f'prep_target_{active.fingerprint}'))
                self.assertEqual(app.session_state[ACTIVE_KEY].name, "test.csv")
                pd.testing.assert_frame_equal(app.session_state[ACTIVE_KEY].frame, active.frame)


class UploadCallbackTests(unittest.TestCase):
    def test_upload_replace_reject_clear_and_reupload(self):
        state = {}
        initialize_state(state)

        def upload(name, content):
            key = f"dataset_upload_{state['dataset_upload_generation']}"
            state[key] = SimpleNamespace(name=name, size=len(content), getvalue=lambda: content)
            with patch("src.ui.dataset_explorer.st", SimpleNamespace(session_state=state)):
                receive_upload(key)

        upload("one.csv", b"x\n1\n")
        self.assertEqual(state[ACTIVE_KEY].name, "one.csv")
        upload("bad.csv", b"x,y\n1\n")
        self.assertIsNotNone(state["dataset_upload_error"])
        self.assertEqual(state[ACTIVE_KEY].name, "one.csv")
        upload("two.csv", b"y,z\n2,3\n")
        self.assertEqual(state[ACTIVE_KEY].name, "two.csv")
        self.assertIsNone(state["dataset_upload_error"])
        clear_dataset(state)
        self.assertIsNone(state[ACTIVE_KEY])
        upload("two.csv", b"y,z\n2,3\n")
        self.assertEqual(state[ACTIVE_KEY].name, "two.csv")


if __name__ == "__main__":
    unittest.main()
