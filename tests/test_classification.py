"""Classifier evaluation, isolation, leakage boundary and session integration."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.state import ACTIVE_KEY, replace_dataset, clear_dataset
from src.ml.classification import (MODEL_NAMES, calculate_roc_auc, comparison_table,
                                   evaluate_predictions, make_classifier, run_classification)
from src.ml.preprocessing import ConfigurationError, PreprocessingConfig, prepare_data


def prepared_data(classes=2, rows=60):
    frame = pd.DataFrame({'x': np.arange(rows, dtype=float),
                          'category': [f'c{i % classes}' for i in range(rows)],
                          'target': [f'class{i % classes}' for i in range(rows)]})
    return prepare_data(frame, PreprocessingConfig('target', ('x', 'category'), ('x',)))


class ClassificationTests(unittest.TestCase):
    def test_each_model_binary_and_reusable_pipeline(self):
        prepared = prepared_data()
        run = run_classification(prepared, MODEL_NAMES)
        for result in run.results:
            with self.subTest(model=result.name):
                self.assertEqual(result.status, 'succeeded', result.error)
                self.assertIsNone(result.error)
                self.assertEqual(result.confusion.shape, (2, 2))
                self.assertEqual(result.confusion.sum(), len(prepared.y_test))
                self.assertEqual(set(result.metrics), {'accuracy','precision_macro','recall_macro','f1_macro','roc_auc'})
                self.assertGreaterEqual(result.training_seconds, 0)
                self.assertGreaterEqual(result.prediction_seconds, 0)
                self.assertIsNone(result.roc_auc_reason)
                self.assertTrue(0 <= result.metrics['roc_auc'] <= 1)
                self.assertIn('macro avg', result.report)
                np.testing.assert_array_equal(result.actual, prepared.y_test)
                np.testing.assert_array_equal(result.pipeline.predict(prepared.X_test_raw), result.predictions)

    def test_each_model_multiclass(self):
        run = run_classification(prepared_data(3, 90), MODEL_NAMES)
        for result in run.results:
            with self.subTest(model=result.name):
                self.assertEqual(result.status, 'succeeded', result.error)
                self.assertEqual(result.confusion.shape, (3, 3))
                self.assertIsNone(result.positive_label)
                self.assertIsNone(result.roc_auc_reason)
                self.assertTrue(0 <= result.metrics['roc_auc'] <= 1)

    def test_metrics_known_values(self):
        metrics, matrix, report, reason = evaluate_predictions(
            ['a','a','b','b'], ['a','b','b','b'], ['a','b'], [[.9,.1],[.4,.6],[.2,.8],[.1,.9]])
        self.assertEqual(metrics['accuracy'], .75)
        self.assertAlmostEqual(metrics['precision_macro'], 5/6)
        self.assertAlmostEqual(metrics['recall_macro'], .75)
        self.assertAlmostEqual(metrics['f1_macro'], (2/3 + .8)/2)
        self.assertEqual(metrics['roc_auc'], 1)
        np.testing.assert_array_equal(matrix, [[1,1],[0,2]])
        self.assertIsNone(reason)

    def test_auc_invalid_cases_explained(self):
        cases = [(['a','a'], ['a','b'], [[.5,.5]]*2),
                 (['a','b'], ['a','b','c'], [[.2,.4,.4]]*2),
                 (['a','b'], ['a','b'], None),
                 (['a','b'], ['a','b'], [[1]]),
                 (['a','b'], ['a','b'], [[np.nan,.5],[.5,np.nan]])]
        for args in cases:
            with self.subTest(args=args):
                score, reason = calculate_roc_auc(*args)
                self.assertIsNone(score)
                self.assertTrue(reason)

    def test_multiclass_auc_known_values(self):
        score, reason = calculate_roc_auc(['a','b','c'], ['a','b','c'], np.eye(3))
        self.assertEqual(score, 1)
        self.assertIsNone(reason)

    def test_report_labels_cannot_collide_with_aggregates(self):
        _, _, report, _ = evaluate_predictions(['accuracy','macro avg'], ['accuracy','macro avg'],
                                               ['accuracy','macro avg'])
        self.assertIn('Class: accuracy', report)
        self.assertIn('Class: macro avg', report)
        self.assertEqual(report['accuracy'], 1)

    def test_absent_test_class_preserves_full_confusion_matrix(self):
        metrics, matrix, report, reason = evaluate_predictions(['a','a'], ['a','a'], ['a','b'])
        self.assertEqual(metrics['f1_macro'], .5)
        self.assertEqual(matrix.shape, (2,2))
        self.assertEqual(report['Class: b']['support'], 0)
        self.assertTrue(reason)

    def test_fit_and_prediction_failures_are_isolated(self):
        for operation in ('fit', 'predict'):
            with self.subTest(operation=operation):
                bad = make_classifier(MODEL_NAMES[0], 42, 20)
                good = make_classifier(MODEL_NAMES[1], 42, 20)
                with patch.object(bad, operation, side_effect=ValueError('model error')), \
                     patch('src.ml.classification.make_classifier', side_effect=[bad,good]):
                    run = run_classification(prepared_data(), MODEL_NAMES[:2])
                self.assertEqual(run.results[0].status, 'failed')
                self.assertIsNotNone(run.results[0].training_seconds)
                self.assertEqual(run.results[1].status, 'succeeded')

    def test_same_matrices_no_preprocessing_refit(self):
        prepared = prepared_data()
        seen = []
        original = make_classifier
        def factory(name, seed, rows):
            model = original(name, seed, rows)
            fit = model.fit
            def record_fit(x, y):
                seen.append((x, y))
                return fit(x, y)
            model.fit = record_fit
            return model
        with (patch.object(prepared.preprocessor, 'fit', side_effect=AssertionError('leakage')),
             patch.object(prepared.preprocessor, 'fit_transform', side_effect=AssertionError('leakage')),
             patch('src.ml.classification.make_classifier', side_effect=factory)):
            run = run_classification(prepared, MODEL_NAMES)
        self.assertEqual(len(seen), 5)
        self.assertTrue(all(x is prepared.X_train and y is prepared.y_train for x,y in seen))
        np.testing.assert_array_equal(run.train_positions, prepared.train_positions)
        np.testing.assert_array_equal(run.test_positions, prepared.test_positions)
        self.assertTrue(all(result.status == 'succeeded' for result in run.results))

    def test_failure_isolation_and_progress(self):
        original = make_classifier
        def factory(name, seed, rows):
            if name == MODEL_NAMES[0]:
                raise ValueError('intentional model failure')
            return original(name, seed, rows)
        progress = []
        with patch('src.ml.classification.make_classifier', side_effect=factory):
            run = run_classification(prepared_data(), MODEL_NAMES[:2], lambda n,t,r: progress.append((n,t,r.status)))
        self.assertEqual(run.results[0].status, 'failed')
        self.assertIn('intentional', run.results[0].error)
        self.assertEqual(run.results[1].status, 'succeeded')
        self.assertEqual(progress, [(1,2,'failed'), (2,2,'succeeded')])
        self.assertEqual(len(comparison_table(run)), 2)

    def test_probability_failure_preserves_other_metrics(self):
        model = make_classifier(MODEL_NAMES[0], 42, 20)
        with patch('src.ml.classification.make_classifier', return_value=model), \
             patch.object(model, 'predict_proba', side_effect=ValueError('no scores')):
            result = run_classification(prepared_data(), MODEL_NAMES[:1]).results[0]
        self.assertEqual(result.status, 'succeeded')
        self.assertIsNone(result.metrics['roc_auc'])
        self.assertIn('no scores', result.roc_auc_reason)
        self.assertIsNotNone(result.metrics['accuracy'])

    def test_small_training_set_knn_adjusts_neighbors(self):
        prepared = prepared_data(rows=4)
        run = run_classification(prepared, MODEL_NAMES)
        self.assertTrue(all(result.status == 'succeeded' for result in run.results), [r.error for r in run.results])
        self.assertEqual(run.results[3].pipeline.named_steps['classifier'].n_neighbors, 3)
        self.assertTrue(all(result.metrics['roc_auc'] is None for result in run.results))

    def test_svc_resource_limit_is_independent(self):
        with patch('src.ml.classification.MAX_SVC_TRAIN_ROWS', 1):
            run = run_classification(prepared_data(), [MODEL_NAMES[-1], MODEL_NAMES[1]])
        self.assertEqual(run.results[0].status, 'failed')
        self.assertIn('limited', run.results[0].error)
        self.assertEqual(run.results[1].status, 'succeeded')

    def test_invalid_model_selections_and_regression(self):
        prepared = prepared_data()
        for selection in ([], ['unknown'], [MODEL_NAMES[0]]*2):
            with self.assertRaises(ConfigurationError):
                run_classification(prepared, selection)
        prepared.config = replace(prepared.config, problem='regression')
        with self.assertRaises(ConfigurationError):
            run_classification(prepared, MODEL_NAMES)

    def test_result_state_clears_with_dataset(self):
        state = {}
        data = ('x,target\n'+''.join(f'{i},{i%2}\n' for i in range(20))).encode()
        active = replace_dataset(state, 'test.csv', data)
        active.prepared_experiment = prepare_data(active.frame, PreprocessingConfig('target', ('x',), ('x',)))
        prepared = active.prepared_experiment
        prepared.classification_run = run_classification(prepared, MODEL_NAMES[:1])
        same = replace_dataset(state, 'test.csv', data)
        self.assertIs(same.prepared_experiment.classification_run, prepared.classification_run)
        new = replace_dataset(state, 'new.csv', data)
        self.assertIsNone(new.prepared_experiment)
        clear_dataset(state)
        self.assertIsNone(state[ACTIVE_KEY])


class ClassificationUITests(unittest.TestCase):
    def test_training_navigation_rerender_and_configuration_change(self):
        active = replace_dataset({}, 'test.csv', ('x,target\n'+''.join(f'{i},{i%2}\n' for i in range(30))).encode())
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root/'main.py'))
        app.session_state[ACTIVE_KEY] = active
        app.run(timeout=30)
        app.switch_page('src/views/experiments.py').run().run()
        app.selectbox(key=f'prep_target_{active.fingerprint}').set_value('target').run()
        app.button[0].click().run()
        app.button(key='classification_train').click().run(timeout=30)
        self.assertFalse(app.exception)
        prepared = app.session_state[ACTIVE_KEY].prepared_experiment
        run = prepared.classification_run
        self.assertIsNotNone(run)
        self.assertTrue(all(r.status == 'succeeded' for r in run.results))
        with patch('src.ui.classification.run_classification', side_effect=AssertionError('retrained')):
            app.selectbox(key='classification_detail').set_value(MODEL_NAMES[1]).run()
            app.switch_page('src/views/overview.py').run().run()
            app.switch_page('src/views/experiments.py').run().run()
        self.assertFalse(app.exception)
        self.assertIs(app.session_state[ACTIVE_KEY].prepared_experiment.classification_run, run)
        app.selectbox(key='prep_scaling').set_value('none').run()
        self.assertFalse(any(button.key == 'classification_train' for button in app.button))
        app.button[0].click().run()
        self.assertIsNone(app.session_state[ACTIVE_KEY].prepared_experiment.classification_run)
        self.assertFalse(app.exception)


if __name__ == '__main__':
    unittest.main()
