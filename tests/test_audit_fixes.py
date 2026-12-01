"""Regression coverage for confirmed final-audit findings."""
import gc
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.quality import numeric_statistics
from src.datasets.state import ACTIVE_KEY, replace_dataset
from src.ml.preprocessing import PreprocessingConfig, prepare_data
from src.ml.classification import run_classification
from src.ml.regression import RegressionResult, run_regression
from src.ml.insights import error_analysis, feature_influence, commit_experiment_run

ROOT=Path(__file__).resolve().parents[1]


class NumericalFixTests(unittest.TestCase):
    def test_constant_extreme_statistics(self):
        stats=numeric_statistics(pd.Series([1e308,1e308]))
        for key in ('Mean','Median','25%','50%','75%'):
            self.assertEqual(stats[key],1e308)
        self.assertEqual(stats['Std deviation'],0)

    def test_opposite_sign_extremes(self):
        stats=numeric_statistics(pd.Series([-1e308,1e308]))
        self.assertEqual(stats['Mean'],0)
        self.assertEqual(stats['Median'],0)
        self.assertEqual(stats['25%'],-5e307)
        self.assertEqual(stats['75%'],5e307)
        self.assertTrue(np.isfinite(stats['Std deviation']))

    def test_unrepresentable_statistic_is_explained(self):
        stats=numeric_statistics(pd.Series([-np.finfo(float).max,np.finfo(float).max]))
        self.assertIsNone(stats['Std deviation'])
        self.assertIn('Std deviation unavailable',stats['Statistic notes'])
        self.assertTrue(all(value is None or np.isfinite(value) for key,value in stats.items() if key!='Statistic notes'))

    def test_ordinary_statistics_match_pandas(self):
        values=pd.Series([.1,.8,2.3,4.1,10.])
        stats=numeric_statistics(values)
        for key,expected in {'Mean':values.mean(),'Median':values.median(),'Std deviation':values.std(),
                             'Skewness':values.skew(),'25%':values.quantile(.25),'75%':values.quantile(.75)}.items():
            self.assertAlmostEqual(stats[key],expected)

    def range_case(self):
        actual=np.r_[np.arange(-10,0),np.arange(1,11)]*1e307
        prepared=SimpleNamespace(config=SimpleNamespace(problem='regression'),test_positions=np.arange(20),insights_cache={})
        result=RegressionResult('test',actual=actual,predictions=actual,residuals=np.zeros(20))
        return prepared,result

    def test_extreme_target_ranges_are_finite_and_cover_rows(self):
        prepared,result=self.range_case()
        report=error_analysis(prepared,result)
        self.assertIsNone(report['ranges_reason'])
        self.assertEqual(report['ranges'].Rows.sum(),20)
        for interval in report['ranges']['Target range']:
            left,right=map(float,interval[1:-1].split(','))
            self.assertTrue(np.isfinite(left) and np.isfinite(right))
            self.assertLess(left,right)
        self.assertFalse(any('inf' in text for text in report['observations']))

    def test_invalid_boundaries_suppress_comparison(self):
        prepared,result=self.range_case()
        with patch('src.ml.insights.finite_quantiles',return_value=np.array([np.nan,np.inf])):
            report=error_analysis(prepared,result)
        self.assertTrue(report['ranges'].empty)
        self.assertIn('unavailable',report['ranges_reason'])
        self.assertFalse(any('largest observed MAE' in text for text in report['observations']))


class CacheAndOverviewTests(unittest.TestCase):
    def prepared(self,problem):
        frame=pd.DataFrame({'x':range(30),'target':[i%3 for i in range(30)]})
        return prepare_data(frame,PreprocessingConfig('target',('x',),('x',),problem=problem))

    def test_commit_releases_old_fitted_results_both_engines(self):
        for problem,runner,names in (('classification',run_classification,['Decision Tree']),
                                      ('regression',run_regression,['Decision Tree Regressor'])):
            with self.subTest(problem=problem):
                prepared=self.prepared(problem)
                commit_experiment_run(prepared,runner(prepared,names))
                old=getattr(prepared,f'{problem}_run').results[0]
                feature_influence(prepared,old)
                reference=weakref.ref(old)
                model_reference=weakref.ref(old.pipeline.steps[-1][1])
                del old
                commit_experiment_run(prepared,runner(prepared,names))
                gc.collect()
                self.assertIsNone(reference())
                self.assertIsNone(model_reference())
                current=getattr(prepared,f'{problem}_run').results[0]
                influence=feature_influence(prepared,current)
                self.assertIs(feature_influence(prepared,current),influence)

    def test_both_ui_training_actions_commit_and_clear_cache(self):
        from src.ui.classification import classification_workspace
        from src.ui.regression import regression_workspace
        for problem,runner,names,workspace,module in (
            ('classification',run_classification,['Decision Tree'],classification_workspace,'src.ui.classification'),
            ('regression',run_regression,['Decision Tree Regressor'],regression_workspace,'src.ui.regression')):
            prepared=self.prepared(problem)
            completed=runner(prepared,names)
            prepared.insights_cache['obsolete']={'result':object()}
            # Stop after committing; the real page-rendering path is covered by existing AppTests.
            with patch(f'{module}.st') as st, patch(f'{module}.run_{problem}',return_value=completed):
                st.multiselect.return_value=names
                st.button.return_value=True
                st.selectbox.return_value=names[0]
                workspace(prepared)
            self.assertIs(getattr(prepared,f'{problem}_run'),completed)
            self.assertFalse(prepared.insights_cache)

    def test_overview_empty_loaded_prepared_and_trained(self):
        app=AppTest.from_file(str(ROOT/'main.py')).run(timeout=30)
        def text():
            return ' '.join(str(item.value) for kind in ('caption','markdown') for item in app.get(kind))
        self.assertIn('No dataset connected',text())
        self.assertNotIn('future checkpoint',text())
        self.assertNotIn('features are not yet available',text())
        self.assertFalse(any('Foundation build' in str(item.proto) for item in app.get('html')))
        active=replace_dataset({},'test.csv',('x,target\n'+''.join(f'{i},{i%3}\n' for i in range(30))).encode())
        app.session_state[ACTIVE_KEY]=active
        app.run()
        self.assertIn('30 rows',text())
        self.assertNotIn('No dataset connected',text())
        active.prepared_experiment=self.prepared('classification')
        app.run()
        self.assertIn('Classification prepared',text())
        commit_experiment_run(active.prepared_experiment,run_classification(active.prepared_experiment,['Decision Tree']))
        app.run()
        self.assertIn('1 models completed',text())
        self.assertFalse(app.exception)

    def test_readme_has_portfolio_sections_and_honest_qa_status(self):
        readme=(ROOT/'README.md').read_text(encoding='utf-8')
        for section in ('Problem statement','Features','ML workflow','Architecture','Installation','Screenshots','Limitations'):
            self.assertIn(section,readme)
        self.assertIn('not been completed',readme)
        self.assertNotIn('both workspace panels must be explicitly empty',readme)


if __name__=='__main__':
    unittest.main()
