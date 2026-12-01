"""Arena ranking uses stored metrics only; fixtures never enter the real app."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from src.datasets.state import ACTIVE_KEY, replace_dataset, clear_dataset
from src.ml.preprocessing import PreprocessingConfig
from src.ml.classification import ClassificationRun, ModelResult
from src.ml.regression import RegressionRun, RegressionResult
from src.ml.arena import METRICS, current_run, comparison_data, rank_models, tradeoff_data
from src.ml.arena_charts import comparison_chart, tradeoff_chart


def make_run(problem='classification'):
    config = PreprocessingConfig('target',('x',),('x',),problem=problem)
    if problem == 'classification':
        results = [ModelResult('A',status='succeeded',metrics={'accuracy':.8,'f1_macro':.75,'roc_auc':None},
                               training_seconds=2.,prediction_seconds=.1,roc_auc_reason='Only one test class.'),
                   ModelResult('B',status='succeeded',metrics={'accuracy':.9,'f1_macro':.7,'roc_auc':.95},
                               training_seconds=4.,prediction_seconds=.2)]
        return ClassificationRun(config,np.arange(8),np.array([8,9]),results)
    results = [RegressionResult('A',status='succeeded',metrics={'MAE':2.,'MSE':5.,'RMSE':np.sqrt(5),'R²':-.5},
                                training_seconds=1.,prediction_seconds=.1),
               RegressionResult('B',status='succeeded',metrics={'MAE':1.,'MSE':2.,'RMSE':np.sqrt(2),'R²':.5},
                                training_seconds=3.,prediction_seconds=.2)]
    return RegressionRun(config,np.arange(8),np.array([8,9]),results)


def active_with_run(run):
    active = replace_dataset({},'test.csv',b'x,target\n1,0\n2,1\n')
    active.prepared_experiment = SimpleNamespace(config=run.config,train_positions=run.train_positions,
                                                 test_positions=run.test_positions,classification_run=None,regression_run=None)
    setattr(active.prepared_experiment,f'{run.config.problem}_run',run)
    return active


class ArenaTests(unittest.TestCase):
    def test_classification_comparison_and_directions(self):
        run = make_run()
        table,excluded,notes = comparison_data(run)
        self.assertTrue(excluded.empty)
        self.assertEqual(table.Accuracy.tolist(),[.8,.9])
        self.assertIn('Only one test class.',notes.Reason.tolist())
        for metric in METRICS['classification']:
            self.assertTrue(metric.higher)
        ranked = rank_models(table,METRICS['classification'][0])
        self.assertEqual(ranked.Model.tolist(),['B','A'])
        self.assertEqual(ranked.Rank.tolist(),[1,2])
        self.assertEqual(run.results[0].metrics['accuracy'],.8)

    def test_regression_metric_directions(self):
        table,_,_ = comparison_data(make_run('regression'))
        for metric in METRICS['regression']:
            with self.subTest(metric=metric.label):
                self.assertEqual(metric.higher,metric.key=='R²')
                self.assertEqual(rank_models(table,metric).Model.tolist(),['B','A'])

    def test_exact_ties_share_competition_rank(self):
        run = make_run()
        run.results.append(ModelResult('C',status='succeeded',metrics={'accuracy':.9}))
        ranked = rank_models(comparison_data(run)[0],METRICS['classification'][0])
        self.assertEqual(ranked.Model.tolist(),['B','C','A'])
        self.assertEqual(ranked.Rank.tolist(),[1,1,3])

    def test_missing_metric_unranked_not_zero(self):
        run = make_run()
        ranked = rank_models(comparison_data(run)[0],METRICS['classification'][-1])
        self.assertEqual(ranked.Model.tolist(),['B','A'])
        self.assertTrue(np.isnan(ranked.iloc[-1]['ROC-AUC']))
        self.assertTrue(ranked.Rank.isna().iloc[-1])

    def test_failed_and_unusable_models_separate(self):
        run = make_run()
        run.results.extend([ModelResult('failed',error='fit failed'),ModelResult('empty',status='succeeded'),
                            ModelResult('invalid',status='succeeded',metrics={'accuracy':np.inf,'roc_auc':2})])
        table,excluded,_ = comparison_data(run)
        self.assertEqual(table.Model.tolist(),['A','B'])
        self.assertEqual(excluded.Model.tolist(),['failed','empty','invalid'])
        self.assertEqual(excluded.iloc[0].Reason,'fit failed')

    def test_invalid_values_and_timings(self):
        run = make_run('regression')
        run.results[0].metrics.update(MAE=-1,MSE=np.nan,RMSE=True)
        run.results[0].training_seconds=-2
        run.results[0].prediction_seconds=np.inf
        table,_,notes = comparison_data(run)
        self.assertTrue(table.loc[0,['MAE','MSE','RMSE','Training (s)','Prediction (s)']].isna().all())
        self.assertEqual(table.loc[0,'R²'],-.5)
        self.assertGreaterEqual(len(notes),5)

    def test_empty_and_all_missing_selected_metric(self):
        run = make_run()
        table,_,_ = comparison_data(run)
        ranked = rank_models(table,METRICS['classification'][1])
        self.assertTrue(ranked.Rank.isna().all())
        self.assertTrue(tradeoff_data(ranked,METRICS['classification'][1],'Training (s)').empty)
        run.results=[]
        table,_,_ = comparison_data(run)
        self.assertTrue(rank_models(table,METRICS['classification'][0]).empty)

    def test_tradeoff_score_gaps_and_missing_time(self):
        for problem in ('classification','regression'):
            run=make_run(problem)
            metric=METRICS[problem][0]
            ranked=rank_models(comparison_data(run)[0],metric)
            data=tradeoff_data(ranked,metric,'Training (s)')
            self.assertEqual(data.Model.tolist(),['B','A'])
            self.assertEqual(data.iloc[0]['Gap from leading score'],0)
            self.assertAlmostEqual(data.iloc[1]['Gap from leading score'],.1 if problem=='classification' else 1)
            ranked.loc[0,'Training (s)']=np.nan
            self.assertEqual(len(tradeoff_data(ranked,metric,'Training (s)')),1)

    def test_plot_data_uses_separate_axes_and_omits_missing(self):
        metric=METRICS['classification'][-1]
        ranked=rank_models(comparison_data(make_run())[0],metric)
        figure=comparison_chart(ranked,'ROC-AUC')
        self.assertEqual(list(figure.data[0].x),[.95])
        self.assertEqual(figure.layout.xaxis.rangemode,'tozero')
        data=tradeoff_data(ranked,metric,'Training (s)')
        figure=tradeoff_chart(data,metric,'Training (s)')
        self.assertEqual(list(figure.data[0].x),[4.])
        self.assertEqual(list(figure.data[0].y),[.95])

    def test_current_run_and_incompatible_state(self):
        self.assertIsNone(current_run(None))
        active=active_with_run(make_run())
        first=current_run(active)
        self.assertIsNotNone(first)
        active.prepared_experiment.classification_run=make_run()
        self.assertIsNot(current_run(active),first)
        active.prepared_experiment.config=replace(first.config,random_seed=3)
        self.assertIsNone(current_run(active))
        active.prepared_experiment.config=first.config
        active.prepared_experiment.test_positions=np.array([1,2])
        self.assertIsNone(current_run(active))

    def test_dataset_replacement_and_clear_remove_arena_run(self):
        state={ACTIVE_KEY:active_with_run(make_run())}
        replace_dataset(state,'new.csv',b'x,target\n1,0\n2,1\n3,1\n')
        self.assertIsNone(current_run(state[ACTIVE_KEY]))
        clear_dataset(state)
        self.assertIsNone(current_run(state[ACTIVE_KEY]))


class ArenaUITests(unittest.TestCase):
    def open_arena(self,app):
        # AppTest.switch_page hashes the filename stem, ignoring custom url_path.
        # Match the registered "model-arena" slug without changing app navigation.
        app._page_hash=calc_hash('model-arena')
        app.run().run()
        self.assertEqual(app.title[0].value,'Model Arena')
        return app

    def app(self,active=None):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'main.py'))
        app.session_state[ACTIVE_KEY]=active
        app.run(timeout=30)
        return self.open_arena(app)

    def test_empty_state_link(self):
        app=self.app()
        self.assertFalse(app.exception)
        self.assertTrue(any('No trained experiment' in header.value for header in app.header))
        self.assertTrue(any(link.label=='Open Experiments' for link in app.get('page_link')))

    def test_both_problem_types_without_training_or_evaluation(self):
        for problem in ('classification','regression'):
            with (patch('src.ml.classification.run_classification',side_effect=AssertionError('training')),
                  patch('src.ml.regression.run_regression',side_effect=AssertionError('training')),
                  patch('src.ml.classification.evaluate_predictions',side_effect=AssertionError('evaluation')),
                  patch('src.ml.regression.evaluate_regression',side_effect=AssertionError('evaluation'))):
                active=active_with_run(make_run(problem))
                app=self.app(active)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get('plotly_chart')),4)
                app.selectbox(key=f'arena_metric_{problem}').set_value(METRICS[problem][-1].label).run()
                app.switch_page('src/views/overview.py').run().run()
                self.open_arena(app)
                self.assertFalse(app.exception)
                self.assertIs(current_run(app.session_state[ACTIVE_KEY]),current_run(active))

    def test_retraining_and_configuration_update_reflected(self):
        active=active_with_run(make_run())
        app=self.app(active)
        active.prepared_experiment.classification_run.results[0].metrics['accuracy']=1.
        app.run()
        self.assertEqual(app.dataframe[0].value.iloc[0]['Model'],'A')
        active.prepared_experiment.classification_run=None
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('plotly_chart')),0)

    def test_all_failed_and_no_selected_metric(self):
        run=make_run()
        run.results=[ModelResult('failed',error='intentional')]
        app=self.app(active_with_run(run))
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('plotly_chart')),0)
        app=self.app(active_with_run(make_run()))
        app.selectbox(key='arena_metric_classification').set_value('Precision (macro)').run()
        self.assertFalse(app.exception)
        self.assertTrue(any('unavailable for every model' in info.value for info in app.info))


if __name__=='__main__':
    unittest.main()
