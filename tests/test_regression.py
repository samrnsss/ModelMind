"""Regression engines, metric edge cases, diagnostics and session behavior."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.state import ACTIVE_KEY, replace_dataset, clear_dataset
from src.ml.preprocessing import ConfigurationError, PreprocessingConfig, prepare_data
from src.ml.regression import (MODEL_NAMES, RegressionResult, make_regressor,
                               evaluate_regression, run_regression)
from src.ml.regression_charts import (diagnostic_data, actual_prediction_chart,
                                      residual_prediction_chart, residual_distribution_chart)


def prepared_data(rows=40, categorical=True):
    frame = pd.DataFrame({'x':np.arange(rows, dtype=float), 'group':['a','b']*(rows//2)+(['a'] if rows%2 else []),
                          'target':np.arange(rows, dtype=float)*2.5 + 3})
    features = ('x','group') if categorical else ('x',)
    return prepare_data(frame, PreprocessingConfig('target', features, ('x',), problem='regression'))


class RegressionTests(unittest.TestCase):
    def test_every_model_sparse_and_dense_and_result_structure(self):
        for categorical in (True,False):
            prepared = prepared_data(categorical=categorical)
            run = run_regression(prepared, MODEL_NAMES)
            for result in run.results:
                with self.subTest(model=result.name, categorical=categorical):
                    self.assertEqual(result.status, 'succeeded', result.error)
                    self.assertIsNone(result.error)
                    self.assertEqual(set(result.metrics), {'MAE','MSE','RMSE','R²'})
                    self.assertTrue(all(np.isfinite(v) for v in result.metrics.values()))
                    self.assertFalse(result.metric_reasons)
                    self.assertGreaterEqual(result.training_seconds, 0)
                    self.assertGreaterEqual(result.prediction_seconds, 0)
                    np.testing.assert_array_equal(result.actual, prepared.y_test)
                    np.testing.assert_allclose(result.residuals, result.actual-result.predictions)
                    np.testing.assert_allclose(result.pipeline.predict(prepared.X_test_raw), result.predictions)
                    self.assertIs(result.pipeline.named_steps['preprocessing'], prepared.preprocessor)

    def test_known_metrics(self):
        metrics, reasons = evaluate_regression([1,2,3], [1,2,5])
        self.assertAlmostEqual(metrics['MAE'], 2/3)
        self.assertAlmostEqual(metrics['MSE'], 4/3)
        self.assertAlmostEqual(metrics['RMSE'], np.sqrt(4/3))
        self.assertEqual(metrics['R²'], -1)
        self.assertFalse(reasons)

    def test_perfect_predictions(self):
        metrics, _ = evaluate_regression([1,2,3], [1,2,3])
        self.assertEqual(metrics, {'MAE':0, 'MSE':0, 'RMSE':0, 'R²':1})

    def test_undefined_r_squared(self):
        for actual, predicted in (([1],[2]), ([3,3],[3,3]), ([3,3],[1,2])):
            metrics, reasons = evaluate_regression(actual, predicted)
            self.assertIsNone(metrics['R²'])
            self.assertIn('R²', reasons)
            self.assertIsNotNone(metrics['MAE'])

    def test_invalid_metric_inputs(self):
        for actual,predicted in (([],[]), ([1],[1,2]), ([[1]],[[1]]), ([np.nan],[1]),
                                 ([1],[np.inf]), (['bad'],[1])):
            metrics, reasons = evaluate_regression(actual,predicted)
            self.assertTrue(all(value is None for value in metrics.values()))
            self.assertEqual(set(reasons), set(metrics))

    def test_overflow_unavailable_without_losing_valid_metric(self):
        metrics, reasons = evaluate_regression([0,1], [1e200,1e200])
        self.assertIsNotNone(metrics['MAE'])
        self.assertIsNone(metrics['MSE'])
        self.assertIsNone(metrics['RMSE'])
        self.assertIn('MSE', reasons)

    def test_tiny_dataset_all_models(self):
        run = run_regression(prepared_data(rows=3), MODEL_NAMES)
        for result in run.results:
            self.assertEqual(result.status,'succeeded',result.error)
            self.assertIsNone(result.metrics['R²'])
            self.assertIn('R²',result.metric_reasons)
        self.assertEqual(run.results[-1].pipeline.named_steps['regressor'].n_neighbors,2)

    def test_identical_training_matrices_and_no_preprocessor_refit(self):
        prepared = prepared_data()
        seen = []
        def factory(name, seed, rows):
            model = make_regressor(name, seed, rows)
            original = model.fit
            def fit(x,y):
                seen.append((x,y))
                return original(x,y)
            model.fit = fit
            return model
        with (patch('src.ml.regression.make_regressor',side_effect=factory),
              patch.object(prepared.preprocessor,'fit',side_effect=AssertionError('refit')),
              patch.object(prepared.preprocessor,'fit_transform',side_effect=AssertionError('refit'))):
            run = run_regression(prepared, MODEL_NAMES)
        self.assertEqual(len(seen),5)
        self.assertTrue(all(x is prepared.X_train and y is prepared.y_train for x,y in seen))
        self.assertTrue(all(result.status == 'succeeded' for result in run.results))
        np.testing.assert_array_equal(run.train_positions, prepared.train_positions)
        np.testing.assert_array_equal(run.test_positions, prepared.test_positions)
        self.assertFalse(set(run.train_positions) & set(run.test_positions))

    def test_failures_and_progress(self):
        for operation in ('fit','predict'):
            bad = make_regressor(MODEL_NAMES[0],42,20)
            good = make_regressor(MODEL_NAMES[1],42,20)
            progress = []
            with (patch.object(bad,operation,side_effect=ValueError('test failure')),
                  patch('src.ml.regression.make_regressor',side_effect=[bad,good])):
                run = run_regression(prepared_data(), MODEL_NAMES[:2],lambda n,t,r: progress.append((n,t,r.status)))
            self.assertEqual(run.results[0].status,'failed')
            self.assertIn('test failure',run.results[0].error)
            self.assertIsNotNone(run.results[0].training_seconds)
            self.assertEqual(run.results[1].status,'succeeded')
            self.assertEqual(progress,[(1,2,'failed'),(2,2,'succeeded')])

    def test_nonfinite_prediction_is_failed_model(self):
        prepared = prepared_data()
        bad = make_regressor(MODEL_NAMES[0],42,20)
        with (patch('src.ml.regression.make_regressor',return_value=bad),
              patch.object(bad,'predict',return_value=np.full(len(prepared.y_test),np.inf))):
            result = run_regression(prepared,MODEL_NAMES[:1]).results[0]
        self.assertEqual(result.status,'failed')
        self.assertTrue(all(v is None for v in result.metrics.values()))
        self.assertIn('nonfinite',result.error)

    def test_invalid_selection_and_problem_type(self):
        prepared = prepared_data()
        for selected in ([], ['bad'], [MODEL_NAMES[0]]*2):
            with self.assertRaises(ConfigurationError):
                run_regression(prepared,selected)
        prepared.config = replace(prepared.config,problem='classification')
        with self.assertRaises(ConfigurationError):
            run_regression(prepared,MODEL_NAMES)

    def test_dataset_state_lifecycle(self):
        state = {}
        content = ('x,target\n'+''.join(f'{i},{i*2}\n' for i in range(20))).encode()
        active = replace_dataset(state,'test.csv',content)
        active.prepared_experiment = prepare_data(active.frame,PreprocessingConfig('target',('x',),('x',),problem='regression'))
        prepared = active.prepared_experiment
        prepared.regression_run = run_regression(prepared,MODEL_NAMES[:1])
        same = replace_dataset(state,'test.csv',content)
        self.assertIs(same.prepared_experiment.regression_run,prepared.regression_run)
        new = replace_dataset(state,'new.csv',content)
        self.assertIsNone(new.prepared_experiment)
        clear_dataset(state)
        self.assertIsNone(state[ACTIVE_KEY])


class DiagnosticTests(unittest.TestCase):
    def test_large_sample_alignment_and_complete_histogram(self):
        actual = np.arange(10_000, dtype=float)
        result = RegressionResult('test', actual=actual, predictions=actual*.9, residuals=actual*.1)
        data = diagnostic_data(result,np.arange(10_000)+100,seed=2)
        repeat = diagnostic_data(result,np.arange(10_000)+100,seed=2)
        self.assertEqual(len(data['points']),5_000)
        pd.testing.assert_frame_equal(data['points'],repeat['points'])
        np.testing.assert_allclose(data['points'].Actual-data['points'].Predicted,data['points'].Residual)
        np.testing.assert_array_equal(data['points'].Row,data['points'].Actual+100)
        self.assertEqual(data['histogram'].Count.sum(),10_000)
        self.assertEqual(data['eligible'],10_000)

    def test_charts_reference_lines_and_orientation(self):
        result = RegressionResult('test',actual=np.array([1.,2.,3.]),predictions=np.array([2.,2.,2.]),residuals=np.array([-1.,0.,1.]))
        data = diagnostic_data(result,np.arange(3))
        figure = actual_prediction_chart(data)
        np.testing.assert_array_equal(figure.data[0].x,result.actual)
        np.testing.assert_array_equal(figure.data[0].y,result.predictions)
        self.assertEqual(figure.data[1].x,figure.data[1].y)
        residual = residual_prediction_chart(data)
        np.testing.assert_array_equal(residual.data[0].x,result.predictions)
        np.testing.assert_array_equal(residual.data[0].y,result.residuals)
        self.assertEqual(residual.layout.shapes[0].y0,0)
        self.assertEqual(sum(residual_distribution_chart(data).data[0].y),3)

    def test_empty_nonfinite_and_constant_residuals(self):
        for values in (np.array([]),np.array([np.inf,np.nan])):
            result = RegressionResult('test',actual=values,predictions=values,residuals=values)
            data = diagnostic_data(result,np.arange(len(values)))
            self.assertTrue(data['points'].empty)
            self.assertEqual(data['omitted'],len(values))
            self.assertTrue(data['histogram_reason'])
        result = RegressionResult('test',actual=np.ones(3),predictions=np.ones(3),residuals=np.zeros(3))
        data = diagnostic_data(result,np.arange(3))
        self.assertEqual(data['histogram'].Count.sum(),3)
        line = actual_prediction_chart(data).data[1]
        self.assertLess(line.x[0],line.x[1])


class RegressionUITests(unittest.TestCase):
    def create_app(self):
        active = replace_dataset({},'test.csv',('x,target\n'+''.join(f'{i},{i%3}\n' for i in range(30))).encode())
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'main.py'))
        app.session_state[ACTIVE_KEY] = active
        app.run(timeout=30)
        app.switch_page('src/views/experiments.py').run().run()
        app.selectbox(key=f'prep_target_{active.fingerprint}').set_value('target').run()
        app.selectbox(key=f'prep_problem_{active.fingerprint}_target').set_value('regression').run()
        app.button[0].click().run()
        return app,active

    def test_train_retrain_navigation_and_problem_switch(self):
        app,active = self.create_app()
        self.assertFalse(any(button.key == 'classification_train' for button in app.button))
        app.button(key='regression_train').click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        prepared = app.session_state[ACTIVE_KEY].prepared_experiment
        run = prepared.regression_run
        self.assertTrue(all(result.status == 'succeeded' for result in run.results))
        self.assertEqual(len(app.get('plotly_chart')),3)
        with patch('src.ui.regression.run_regression',side_effect=AssertionError('retrained')):
            app.selectbox(key='regression_detail').set_value(MODEL_NAMES[1]).run()
            app.switch_page('src/views/overview.py').run().run()
            app.switch_page('src/views/experiments.py').run().run()
        self.assertFalse(app.exception)
        self.assertIs(app.session_state[ACTIVE_KEY].prepared_experiment.regression_run,run)
        app.button(key='regression_train').click().run()
        self.assertIsNot(app.session_state[ACTIVE_KEY].prepared_experiment.regression_run,run)
        app.selectbox(key=f'prep_problem_{active.fingerprint}_target').set_value('classification').run()
        self.assertFalse(any(button.key == 'regression_train' for button in app.button))
        app.button[0].click().run()
        self.assertIsNone(app.session_state[ACTIVE_KEY].prepared_experiment.regression_run)
        self.assertTrue(any(button.key == 'classification_train' for button in app.button))
        self.assertFalse(app.exception)

    def test_failed_models_display_errors_without_charts(self):
        app,_ = self.create_app()
        with patch('src.ml.regression.make_regressor',side_effect=ValueError('test model unavailable')):
            app.button(key='regression_train').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.error),2)
        self.assertEqual(len(app.get('plotly_chart')),0)


if __name__ == '__main__':
    unittest.main()
