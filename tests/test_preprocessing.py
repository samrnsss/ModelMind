"""Preprocessing behavior, holdout leakage prevention and setup UI regression tests."""
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from src.datasets.state import ACTIVE_KEY, clear_dataset, replace_dataset
from src.ml.preprocessing import (ConfigurationError, PreprocessingConfig, prepare_data,
                                  build_preprocessor, training_preview)


def dense(value):
    return value.toarray() if hasattr(value,'toarray') else value


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'amount':np.arange(20,dtype=float),
                                   'group':['A','B']*10, 'unused':range(20), 'target':[0,1]*10})
        self.config = PreprocessingConfig('target',('amount','group'),('amount',))

    def test_target_separation_exclusion_and_split(self):
        result = prepare_data(self.frame,self.config)
        self.assertEqual(result.X_train.shape[0],16)
        self.assertEqual(result.X_test.shape[0],4)
        self.assertEqual(list(result.X_train_raw),['amount','group'])
        self.assertFalse(set(result.train_positions)&set(result.test_positions))
        self.assertEqual(set(result.train_positions)|set(result.test_positions),set(range(20)))
        self.assertEqual(len(result.feature_names),result.X_train.shape[1])
        self.assertFalse(any('target' in x or 'unused' in x for x in result.feature_names))
        np.testing.assert_array_equal(result.y_train.to_numpy(),self.frame.target.iloc[result.train_positions].astype(str))

    def test_mean_median_and_constant_numerical_imputation(self):
        frame = self.frame.copy()
        frame.loc[[2,4,7,10],'amount']=np.nan
        for strategy in ('mean','median','constant'):
            config = replace(self.config,numerical_imputation=strategy,numerical_constant=-7.,scaling='none')
            result = prepare_data(frame,config)
            imputer = result.preprocessor.named_steps['columns'].named_transformers_['numeric'].named_steps['impute']
            expected = {'mean':result.X_train_raw.amount.mean(), 'median':result.X_train_raw.amount.median(),'constant':-7.}[strategy]
            self.assertAlmostEqual(imputer.statistics_[0],expected)
            self.assertTrue(np.isfinite(dense(result.X_train)).all())
            missing = result.X_train_raw.amount.isna().to_numpy()
            np.testing.assert_allclose(dense(result.X_train)[missing,0],expected)

    def test_categorical_imputation_and_one_hot(self):
        frame = self.frame.copy()
        frame.loc[[1,4,7,11],'group']=None
        for strategy in ('most_frequent','constant'):
            result = prepare_data(frame,replace(self.config,categorical_imputation=strategy,categorical_constant='MISSING'))
            branch = result.preprocessor.named_steps['columns'].named_transformers_['categorical']
            expected = 'MISSING' if strategy=='constant' else result.X_train_raw.group.mode().iloc[0]
            self.assertEqual(branch.named_steps['impute'].statistics_[0],expected)
            np.testing.assert_array_equal(dense(result.X_train)[:,1:].sum(axis=1),1)

    def test_scalers_and_no_scaling(self):
        for scaling in ('standard','minmax','none'):
            result = prepare_data(self.frame,replace(self.config,scaling=scaling))
            values = dense(result.X_train)[:,0]
            if scaling=='standard':
                self.assertAlmostEqual(values.mean(),0)
                self.assertAlmostEqual(values.std(),1)
            elif scaling=='minmax':
                self.assertAlmostEqual(values.min(),0)
                self.assertAlmostEqual(values.max(),1)
            else:
                np.testing.assert_allclose(values,result.X_train_raw.amount)

    def test_leakage_statistics_scaling_and_category_vocabulary(self):
        frame = self.frame.copy()
        config = replace(self.config,problem='regression',numerical_imputation='mean')
        train,test = train_test_split(np.arange(len(frame)),test_size=.2,random_state=42)
        frame.loc[train[:2],'amount']=np.nan
        frame.loc[test,'amount']=1_000_000.
        frame.loc[test,'group']='TEST_ONLY'
        original = frame.copy(deep=True)
        result = prepare_data(frame,config)
        branches = result.preprocessor.named_steps['columns'].named_transformers_
        expected = frame.loc[train,'amount'].mean()
        self.assertAlmostEqual(branches['numeric'].named_steps['impute'].statistics_[0],expected)
        self.assertAlmostEqual(branches['numeric'].named_steps['scale'].mean_[0],expected)
        self.assertNotIn('TEST_ONLY',branches['categorical'].named_steps['encode'].categories_[0])
        np.testing.assert_array_equal(dense(result.X_test)[:,1:],0)
        self.assertGreater(dense(result.X_test)[:,0].min(),1000)
        pd.testing.assert_frame_equal(frame,original)

    def test_unseen_future_categories(self):
        result = prepare_data(self.frame,self.config)
        future = pd.DataFrame({'amount':[5.], 'group':['unseen']})
        transformed = dense(result.preprocessor.transform(future))
        self.assertEqual(transformed.shape[1],result.X_train.shape[1])
        self.assertEqual(transformed[:,1:].sum(),0)

    def test_stratification_and_reproducibility(self):
        first = prepare_data(self.frame,self.config)
        second = prepare_data(self.frame,self.config)
        self.assertTrue(first.stratified)
        self.assertEqual(first.y_test.value_counts().to_dict(),{'0':2,'1':2})
        np.testing.assert_array_equal(first.train_positions,second.train_positions)
        changed = prepare_data(self.frame,replace(self.config,random_seed=3,test_size=.3))
        self.assertEqual(len(changed.y_test),6)
        self.assertFalse(np.array_equal(first.train_positions,changed.train_positions))

    def test_stratification_fallback_is_disclosed(self):
        frame = self.frame.copy()
        frame['target'] = ['common']*19+['rare']
        result = prepare_data(frame,self.config)
        self.assertFalse(result.stratified)
        self.assertTrue(any('not feasible' in x for x in result.notices))
        self.assertIn('rare',set(result.y_train))

    def test_fallback_without_training_class_is_rejected(self):
        frame = self.frame.copy()
        frame['target'] = ['common']*20
        frame.loc[0,'target']='rare'  # position 0 is in test for seed 42
        with self.assertRaisesRegex(ConfigurationError,'every target class'):
            prepare_data(frame,self.config)

    def test_missing_targets_error_or_explicit_drop(self):
        frame = self.frame.copy()
        frame['target']=frame.target.astype(float)
        frame.loc[[0,3],'target']=np.nan
        with self.assertRaisesRegex(ConfigurationError,'missing values'):
            prepare_data(frame,self.config)
        result = prepare_data(frame,replace(self.config,missing_target='drop'))
        self.assertEqual(result.dropped_targets,2)
        self.assertEqual(len(result.y_train)+len(result.y_test),18)
        self.assertFalse({0,3}&set(result.train_positions))
        self.assertFalse({0,3}&set(result.test_positions))
        self.assertFalse(result.y_train.isna().any())

    def test_invalid_configurations(self):
        changes = [{'features':()}, {'features':('target','amount')}, {'features':('missing',)},
                   {'features':('amount','amount')}, {'target':'absent'}, {'numerical':('group',)},
                   {'numerical':('unused',)}, {'test_size':0.}, {'test_size':.9},
                   {'random_seed':-1}, {'random_seed':1.5}, {'problem':'other'},
                   {'scaling':'bad'}, {'numerical_imputation':'bad'}, {'categorical_imputation':'bad'},
                   {'missing_target':'bad'}, {'numerical_constant':np.inf}, {'categorical_constant':''}]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ConfigurationError):
                prepare_data(self.frame,replace(self.config,**change))

    def test_empty_constant_continuous_and_unsuitable_targets(self):
        for frame in (self.frame.iloc[:0],self.frame.iloc[:1],self.frame.assign(target=1),
                      self.frame.assign(target=np.nan),self.frame.assign(target=np.arange(20)*.3)):
            with self.assertRaises(ConfigurationError):
                prepare_data(frame,self.config)
        with self.assertRaises(ConfigurationError):
            prepare_data(self.frame.assign(target='text'),replace(self.config,problem='regression'))
        with self.assertRaises(ConfigurationError):
            prepare_data(self.frame.assign(target=np.inf),replace(self.config,problem='regression'))

    def test_numeric_infinities_normalized_without_mutating_source(self):
        frame=self.frame.copy()
        frame.loc[[1,4],'amount']=np.inf
        before=frame.copy(deep=True)
        result=prepare_data(frame,self.config)
        self.assertTrue(np.isfinite(dense(result.X_train)).all())
        self.assertTrue(any('infinite' in x for x in result.notices))
        future=pd.DataFrame({'amount':[np.inf], 'group':['A']})
        result.preprocessor.transform(future)
        self.assertTrue(np.isinf(future.amount.iloc[0]))
        pd.testing.assert_frame_equal(frame,before)

    def test_all_null_training_columns_require_constant(self):
        frame=self.frame.copy()
        frame['amount']=np.nan
        with self.assertRaisesRegex(ConfigurationError,'no finite training'):
            prepare_data(frame,self.config)
        result=prepare_data(frame,replace(self.config,numerical_imputation='constant',numerical_constant=8.,scaling='none'))
        np.testing.assert_array_equal(dense(result.X_train)[:,0],8.)
        frame=self.frame.copy()
        frame['group']=None
        with self.assertRaisesRegex(ConfigurationError,'no observed training'):
            prepare_data(frame,self.config)
        result=prepare_data(frame,replace(self.config,categorical_imputation='constant'))
        self.assertEqual(result.X_train.shape[1],2)

    def test_numeric_only_categorical_only_and_nullable_values(self):
        frame=self.frame.convert_dtypes()
        frame.loc[1,'amount']=pd.NA
        for config in (replace(self.config,features=('amount',)),
                       replace(self.config,features=('group',),numerical=())):
            result=prepare_data(frame,config)
            self.assertTrue(np.isfinite(dense(result.X_train)).all())

    def test_training_only_empty_check(self):
        frame=self.frame.copy()
        config=replace(self.config,problem='regression')
        train,test=train_test_split(np.arange(20),test_size=.2,random_state=42)
        frame.loc[train,'amount']=np.nan
        with self.assertRaisesRegex(ConfigurationError,'no finite training'):
            prepare_data(frame,config)

    def test_high_cardinality_and_preview_bounds(self):
        with patch('src.ml.preprocessing.MAX_ENCODED_FEATURES',1), self.assertRaises(ConfigurationError):
            prepare_data(self.frame,self.config)
        frame=pd.DataFrame({'group':[f'c{i}' for i in range(100)],'target':range(100)})
        config=PreprocessingConfig('target',('group',),(),problem='regression')
        result=prepare_data(frame,config)
        self.assertTrue(hasattr(result.X_train,'toarray'))
        self.assertEqual(training_preview(result,1000,1000).shape,(25,50))

    def test_unfitted_builder_clone_and_unique_feature_names(self):
        transformer=clone(build_preprocessor(self.config))
        self.assertFalse(hasattr(transformer.named_steps['columns'],'transformers_'))
        result=prepare_data(self.frame,self.config)
        self.assertEqual(len(set(result.feature_names)),len(result.feature_names))

    def test_duplicate_row_indices_are_split_by_position(self):
        frame=self.frame.copy()
        frame.index=[0]*len(frame)
        result=prepare_data(frame,self.config)
        self.assertFalse(set(result.train_positions)&set(result.test_positions))
        self.assertEqual(len(result.y_train)+len(result.y_test),20)

    def test_prepared_state_lifecycle(self):
        state={}
        active=replace_dataset(state,'test.csv',b'x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n7,0\n8,1\n9,0\n10,1\n')
        active.prepared_experiment=prepare_data(active.frame,PreprocessingConfig('target',('x',),('x',)))
        same=replace_dataset(state,'test.csv',b'x,target\n1,0\n2,1\n3,0\n4,1\n5,0\n6,1\n7,0\n8,1\n9,0\n10,1\n')
        self.assertIs(same.prepared_experiment,active.prepared_experiment)
        new=replace_dataset(state,'new.csv',b'x,target\n1,0\n2,1\n')
        self.assertIsNone(new.prepared_experiment)
        clear_dataset(state)
        self.assertIsNone(state[ACTIVE_KEY])


class SetupPageTests(unittest.TestCase):
    def test_navigation_preserves_prepared_result_and_configuration(self):
        state={}
        active=replace_dataset(state,'nav.csv',('amount,target\n'+''.join(f'{i},{i%2}\n' for i in range(20))).encode())
        root=Path(__file__).resolve().parents[1]
        app=AppTest.from_file(str(root/'main.py'))
        app.session_state[ACTIVE_KEY]=active
        app.run(timeout=30)
        app.switch_page('src/views/experiments.py').run(timeout=30).run(timeout=30)
        app.selectbox(key=f'prep_target_{active.fingerprint}').set_value('target').run()
        app.selectbox(key='prep_scaling').set_value('minmax').run()
        app.button[0].click().run(timeout=30)
        prepared=app.session_state[ACTIVE_KEY].prepared_experiment
        self.assertIsNotNone(prepared)
        app.switch_page('src/views/overview.py').run().run()
        with patch('src.ui.experiments.prepare_data',side_effect=AssertionError('refitted on navigation')):
            app.switch_page('src/views/experiments.py').run().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox(key='prep_scaling').value,'minmax')
        self.assertIs(app.session_state[ACTIVE_KEY].prepared_experiment,prepared)

    def test_prepare_preview_invalid_edit_and_no_refit(self):
        state={}
        active=replace_dataset(state,'test.csv',('amount,target\n'+''.join(f'{i},{i%2}\n' for i in range(20))).encode())
        root=Path(__file__).resolve().parents[1]
        app=AppTest.from_file(str(root/'src/views/experiments.py'))
        app.session_state[ACTIVE_KEY]=active
        app.run(timeout=30)
        self.assertFalse(app.exception)
        app.selectbox(key=f'prep_target_{active.fingerprint}').set_value('target').run()
        app.button[0].click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        prepared=app.session_state[ACTIVE_KEY].prepared_experiment
        self.assertIsNotNone(prepared)
        with patch('src.ui.experiments.prepare_data',side_effect=AssertionError('refitted')):
            app.selectbox(key='prep_preview_rows').set_value(25).run()
            app.button[0].click().run()
        self.assertFalse(app.exception)
        app.multiselect(key=f'prep_features_{active.fingerprint}_target').set_value([]).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertEqual(len(app.dataframe),0)


if __name__=='__main__':
    unittest.main()
