"""Explanation methods, holdout diagnostics and result-local caching."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.state import ACTIVE_KEY, replace_dataset
from src.ml.preprocessing import PreprocessingConfig, prepare_data
from src.ml.classification import run_classification, ModelResult
from src.ml.regression import run_regression, RegressionResult
from src.ml.insights import importance_method, feature_influence, error_analysis


def experiment(problem='classification', model=None, rows=60, classes=2):
    frame=pd.DataFrame({'x':np.arange(rows,dtype=float),'group':[f'g{i%classes}' for i in range(rows)],
                        'target':[i%classes for i in range(rows)] if problem=='classification' else np.arange(rows)*2.5})
    frame.loc[0,'x']=np.nan
    frame.loc[1,'group']=None
    prepared=prepare_data(frame,PreprocessingConfig('target',('x','group'),('x',),problem=problem))
    if problem=='classification':
        run=run_classification(prepared,[model or 'Decision Tree'])
    else:
        run=run_regression(prepared,[model or 'Linear Regression'])
    setattr(prepared,f'{problem}_run',run)
    return frame,prepared,run.results[0]


class InfluenceTests(unittest.TestCase):
    def test_native_names_and_no_refit(self):
        _,prepared,result=experiment()
        with patch.object(result.pipeline,'fit',side_effect=AssertionError('refit')):
            report=feature_influence(prepared,result)
        self.assertIsNone(report['error'])
        self.assertEqual(report['method'],'native')
        self.assertEqual(set(report['table'].Feature),set(prepared.feature_names))
        self.assertAlmostEqual(report['table'].Influence.sum(),1)
        self.assertTrue(report['observations'])

    def test_regression_coefficients(self):
        for name in ('Linear Regression','Ridge Regression'):
            _,prepared,result=experiment('regression',name)
            report=feature_influence(prepared,result)
            self.assertIsNone(report['error'])
            self.assertEqual(report['method'],'coefficients')
            values=dict(zip(prepared.feature_names,result.pipeline.steps[-1][1].coef_))
            for row in report['table'].itertuples():
                self.assertEqual(row.Influence,values[row.Feature])

    def test_binary_and_multiclass_coefficient_vectors(self):
        for classes in (2,3):
            _,prepared,result=experiment(model='Logistic Regression',classes=classes)
            index=0 if classes==2 else 2
            report=feature_influence(prepared,result,class_index=index)
            self.assertIsNone(report['error'])
            expected=dict(zip(prepared.feature_names,result.pipeline.steps[-1][1].coef_[index]))
            self.assertEqual(dict(zip(report['table'].Feature,report['table'].Influence)),expected)

    def test_permutation_reproducible_bounded_and_no_refit(self):
        _,prepared,result=experiment(model='Support Vector Classifier',rows=2600)
        before=prepared.X_test_raw.copy(deep=True)
        with patch.object(result.pipeline,'fit',side_effect=AssertionError('refit')):
            first=feature_influence(prepared,result,('group',))
        self.assertIsNone(first['error'])
        self.assertEqual(first['rows'],500)
        self.assertEqual(first['scoring'],'accuracy')
        self.assertGreater(first['table'].Influence.iloc[0],0)
        prepared.insights_cache.clear()
        second=feature_influence(prepared,result,('group',))
        pd.testing.assert_frame_equal(first['table'],second['table'])
        np.testing.assert_array_equal(first['positions'],second['positions'])
        pd.testing.assert_frame_equal(before,prepared.X_test_raw)

    def test_regression_permutation_units(self):
        _,prepared,result=experiment('regression','K-Nearest Neighbors Regressor')
        report=feature_influence(prepared,result,('x',))
        self.assertIsNone(report['error'])
        self.assertEqual(report['scoring'],'neg_mean_absolute_error')
        self.assertGreater(report['table'].Influence.iloc[0],0)

    def test_unsupported_and_invalid_options(self):
        _,prepared,result=experiment()
        result.pipeline=None
        self.assertEqual(importance_method(result),'unsupported')
        self.assertTrue(feature_influence(prepared,result)['error'])
        _,prepared,result=experiment(model='K-Nearest Neighbors')
        for selected in ((),('bad',),('x','x')):
            self.assertTrue(feature_influence(prepared,result,selected)['error'])

    def test_cached_importance_and_retrain_invalidation(self):
        _,prepared,result=experiment(model='K-Nearest Neighbors')
        first=feature_influence(prepared,result,('x',))
        with patch.object(result.pipeline,'predict',side_effect=AssertionError('recomputed')):
            self.assertIs(feature_influence(prepared,result,('x',)),first)
        new=run_classification(prepared,['K-Nearest Neighbors'])
        prepared.classification_run=new
        self.assertIsNot(feature_influence(prepared,new.results[0],('x',)),first)


class ErrorTests(unittest.TestCase):
    def test_binary_errors_and_report_reuse(self):
        prepared=SimpleNamespace(config=SimpleNamespace(problem='classification'),test_positions=np.arange(4),insights_cache={})
        result=ModelResult('test',actual=np.array(['a','a','b','b']),predictions=np.array(['a','b','a','b']),
                           labels=['a','b'],report={'Class: a':{'precision':.4,'recall':.6,'f1-score':.48,'support':2}})
        report=error_analysis(prepared,result)
        self.assertEqual(report['binary']['False positives'],1)
        self.assertEqual(report['binary']['False negatives'],1)
        self.assertEqual(len(report['samples']),2)
        self.assertEqual(report['breakdown'].Rows.sum(),4)
        self.assertTrue(any('exceeds precision' in s for s in report['observations']))
        self.assertIs(error_analysis(prepared,result),report)

    def test_multiclass_no_binary_interpretation(self):
        _,prepared,result=experiment(classes=3)
        report=error_analysis(prepared,result)
        self.assertIsNone(report['binary'])
        self.assertEqual(len(report['per_class']),3)
        self.assertEqual(report['breakdown'].Rows.sum(),len(prepared.y_test))

    def test_regression_errors_residuals_and_target_ranges(self):
        prepared=SimpleNamespace(config=SimpleNamespace(problem='regression'),test_positions=np.arange(40),insights_cache={})
        actual=np.arange(40,dtype=float)
        residual=np.r_[np.ones(20),np.full(20,-5.)]
        result=RegressionResult('test',actual=actual,predictions=actual-residual,residuals=residual)
        report=error_analysis(prepared,result)
        self.assertEqual(report['summary']['Overpredictions'],20)
        self.assertEqual(report['summary']['Underpredictions'],20)
        self.assertEqual(report['summary']['Mean residual'],-2)
        self.assertEqual(report['samples'].iloc[0]['Absolute error'],5)
        self.assertEqual(report['ranges'].Rows.sum(),40)
        self.assertTrue(any('largest observed MAE' in s for s in report['observations']))

    def test_missing_nonfinite_and_small_data(self):
        prepared=SimpleNamespace(config=SimpleNamespace(problem='regression'),test_positions=np.arange(3),insights_cache={})
        result=RegressionResult('test',actual=np.array([1.,2.,np.nan]),predictions=np.array([0.,np.inf,3.]),residuals=np.array([1.,-np.inf,np.nan]))
        report=error_analysis(prepared,result)
        self.assertEqual(report['omitted'],2)
        self.assertEqual(len(report['samples']),1)
        self.assertTrue(report['ranges'].empty)

    def test_misaligned_predictions_rejected(self):
        _,prepared,result=experiment()
        result.predictions=np.array([])
        with self.assertRaises(ValueError):
            error_analysis(prepared,result)


class InsightsUITests(unittest.TestCase):
    def app(self,model='Decision Tree',problem='classification'):
        frame,prepared,result=experiment(problem,model)
        active=replace_dataset({},'test.csv',frame.to_csv(index=False).encode())
        active.prepared_experiment=prepared
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'main.py'))
        app.session_state[ACTIVE_KEY]=active
        app.run(timeout=30)
        app.switch_page('src/views/insights.py').run().run()
        self.assertEqual(app.title[0].value,'Insights')
        return app,prepared,result

    def test_navigation_cache_and_default_data_minimization(self):
        app,prepared,result=self.app()
        self.assertFalse(app.exception)
        cached=prepared.insights_cache[result.name]['errors']
        with patch.object(result.pipeline,'fit',side_effect=AssertionError('refit')):
            app.switch_page('src/views/overview.py').run().run()
            app.switch_page('src/views/insights.py').run().run()
        self.assertFalse(app.exception)
        self.assertIs(prepared.insights_cache[result.name]['errors'],cached)
        for table in app.dataframe:
            self.assertFalse(any(str(col).startswith('Input:') for col in table.value.columns))

    def test_permutation_explicit_then_cached_on_rerender(self):
        app,prepared,result=self.app('K-Nearest Neighbors')
        self.assertNotIn('importance',prepared.insights_cache[result.name])
        app.button(key='insights_permute').click().run(timeout=30)
        self.assertFalse(app.exception)
        report=prepared.insights_cache[result.name]['importance']
        with patch.object(result.pipeline,'predict',side_effect=AssertionError('recomputed')):
            app.run()
        self.assertFalse(app.exception)
        self.assertIs(prepared.insights_cache[result.name]['importance'],report)

    def test_regression_view(self):
        app,_,_=self.app('Linear Regression','regression')
        self.assertFalse(app.exception)
        self.assertTrue(any(header.value=='Residual summary' for header in app.subheader))


if __name__=='__main__':
    unittest.main()
