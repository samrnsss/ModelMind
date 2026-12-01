"""Quality calculations, edge cases, cache lifetime and UI integration."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.quality import DEFAULT_THRESHOLDS, analyze_quality
from src.datasets.state import ACTIVE_KEY, replace_dataset, get_quality_report, clear_dataset


class QualityTests(unittest.TestCase):
    def test_complete_numeric_statistics(self):
        report = analyze_quality(pd.DataFrame({'value': [1., 2., 3., 4.]}))
        row = report.numerical.iloc[0]
        self.assertEqual(report.missing_total, 0)
        for key, expected in {'Mean':2.5, 'Median':2.5, 'Minimum':1, 'Maximum':4,
                              '25%':1.75, '50%':2.5, '75%':3.25, 'Skewness':0}.items():
            self.assertAlmostEqual(row[key], expected)
        self.assertAlmostEqual(row['Std deviation'], 1.2909944487)
        self.assertTrue(report.warnings.empty)

    def test_missing_duplicates_and_constants(self):
        report = analyze_quality(pd.DataFrame({'a':[1.,1.,None,None], 'b':['x']*4}))
        self.assertEqual(report.missing_total, 2)
        self.assertEqual(report.missing_pct, 25)
        self.assertEqual(report.duplicate_rows, 2)
        self.assertEqual(report.duplicate_pct, 50)
        self.assertEqual(report.columns['Missing %'].tolist(), [50,0])
        self.assertTrue(report.columns['Constant'].all())
        self.assertIn('High missingness', report.warnings['Check'].tolist())

    def test_category_distribution_is_bounded_and_conserves_counts(self):
        report = analyze_quality(pd.DataFrame({'label':[f'category-{i}' for i in range(100)]}))
        self.assertTrue(report.columns.iloc[0]['High cardinality'])
        self.assertTrue(report.columns.iloc[0]['Potential identifier'])
        distribution = report.distributions['label']
        self.assertEqual(len(distribution), 11)
        self.assertEqual(distribution['Count'].sum(), 100)
        self.assertAlmostEqual(distribution['% of non-null'].sum(), 100)
        self.assertEqual(report.categorical.iloc[0]['Tied modes'], 100)

    def test_mode_and_null_denominator(self):
        report = analyze_quality(pd.DataFrame({'label':['A','A','B',None]}))
        summary = report.categorical.iloc[0]
        self.assertEqual(summary['Most frequent'], 'A')
        self.assertEqual(summary['Frequency'], 2)
        self.assertEqual(summary['Unique categories'], 2)
        self.assertAlmostEqual(report.distributions['label'].iloc[0]['% of non-null'], 200/3)

    def test_empty_and_insufficient_numeric(self):
        for frame in (pd.DataFrame(), pd.DataFrame({'empty':pd.Series([],dtype='Float64')}),
                      pd.DataFrame({'empty':pd.Series([pd.NA,pd.NA],dtype='Float64')})):
            report = analyze_quality(frame)
            self.assertEqual(report.duplicate_pct if len(frame)==0 else report.missing_pct,
                             0 if len(frame)==0 else 100)
            if not report.numerical.empty:
                self.assertIsNone(report.numerical.iloc[0]['Mean'])
        report = analyze_quality(pd.DataFrame({'one':[4.]}))
        self.assertIsNone(report.numerical.iloc[0]['Std deviation'])
        self.assertIsNone(report.numerical.iloc[0]['Skewness'])
        self.assertEqual(report.numerical.iloc[0]['Mean'],4)

    def test_infinite_and_constant_skew(self):
        report = analyze_quality(pd.DataFrame({'value':[2.,2.,float('inf'),float('-inf')]}))
        self.assertEqual(report.numerical.iloc[0]['Mean'], 2)
        self.assertEqual(report.numerical.iloc[0]['Finite values'], 2)
        self.assertIsNone(report.numerical.iloc[0]['Skewness'])
        self.assertIn('infinite', report.columns.iloc[0]['Type review'])

    def test_type_issues_and_identifier(self):
        frame = pd.DataFrame({'customer_id':range(10), 'number':[str(i) for i in range(9)]+['oops'],
                              'date':['2026-01-01']*9+['invalid'], 'flag':['yes']*9+['unknown']})
        report = analyze_quality(frame)
        self.assertTrue(report.columns.iloc[0]['Potential identifier'])
        self.assertEqual(len(report.warnings[report.warnings['Check']=='Potential type issue']),3)

    def test_thresholds_and_no_mutation(self):
        frame = pd.DataFrame({'x':[1,None,3,4]})
        original = frame.copy(deep=True)
        self.assertNotIn('High missingness',analyze_quality(frame).warnings['Check'].tolist())
        report = analyze_quality(frame, thresholds=replace(DEFAULT_THRESHOLDS,high_missing_pct=25))
        self.assertIn('High missingness',report.warnings['Check'].tolist())
        pd.testing.assert_frame_equal(frame,original)
        with self.assertRaises(ValueError):
            replace(DEFAULT_THRESHOLDS,top_categories=0)

    def test_cache_replace_clear(self):
        state = {}
        active = replace_dataset(state,'a.csv',b'x\n1\n2\n')
        report = get_quality_report(active)
        with patch('src.datasets.state.analyze_quality',side_effect=AssertionError('recomputed')):
            self.assertIs(get_quality_report(active),report)
        changed = get_quality_report(active,replace(DEFAULT_THRESHOLDS,top_categories=3))
        self.assertIsNot(changed,report)
        new = replace_dataset(state,'b.csv',b'y\n3\n4\n')
        self.assertIsNone(new.quality_report)
        clear_dataset(state)
        self.assertIsNone(state[ACTIVE_KEY])

    def test_quality_page(self):
        root = Path(__file__).resolve().parents[1]
        state = {}
        active = replace_dataset(state,'test.csv',b'value,category\n1,A\n2,A\n3,B\n')
        app = AppTest.from_file(str(root/'src/views/dataset_explorer.py'))
        app.session_state[ACTIVE_KEY] = active
        app.run(timeout=20)
        self.assertFalse(app.exception)
        self.assertIn('Dataset health',[x.value for x in app.header])
        cached = app.session_state[ACTIVE_KEY].quality_report
        app.selectbox(key='dataset_preview_rows').set_value(100).run()
        self.assertFalse(app.exception)
        self.assertIs(app.session_state[ACTIVE_KEY].quality_report,cached)


if __name__=='__main__':
    unittest.main()
