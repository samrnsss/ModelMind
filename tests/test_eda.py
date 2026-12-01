"""Run using python -m unittest discover -s tests -v."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.datasets.state import ACTIVE_KEY, replace_dataset, clear_dataset
from src.eda import analysis as eda
from src.eda import charts


class EdaTests(unittest.TestCase):
    def test_numerical_distribution_uses_all_finite_values(self):
        result = eda.numerical_distribution(pd.Series([1.,2.,3.,4.,np.inf,-np.inf,None]))
        self.assertEqual(result['eligible'],4)
        self.assertEqual(result['excluded'],3)
        self.assertEqual(result['histogram']['Count'].sum(),4)
        self.assertEqual(result['stats']['Mean'],2.5)
        self.assertEqual(result['stats']['Median'],2.5)
        self.assertAlmostEqual(result['stats']['Std deviation'],1.2909944487)
        self.assertEqual(result['stats']['Skewness'],0)
        self.assertEqual(len(charts.histogram_chart(result,'value').data),1)

    def test_box_whiskers_and_outlier_count(self):
        result = eda.box_summary(pd.Series([1.,2.,3.,4.,100.]))
        self.assertEqual(result['Lower whisker'],1)
        self.assertEqual(result['Upper whisker'],4)
        self.assertEqual(result['Outliers'],1)
        self.assertEqual(result['Maximum'],100)

    def test_empty_and_constant_distributions(self):
        for values in ([], [None,np.inf]):
            self.assertEqual(eda.numerical_distribution(pd.Series(values))['eligible'],0)
        result = eda.numerical_distribution(pd.Series([2.]*20))
        self.assertEqual(result['histogram']['Count'].sum(),20)
        self.assertIsNone(result['stats']['Skewness'])
        single = eda.box_summary(pd.Series([2.]))
        self.assertIsNone(single['Std deviation'])
        self.assertEqual(single['Upper whisker'],2)

    def test_categorical_frequencies_and_denominator(self):
        result = eda.categorical_distribution(pd.Series(['A','A','B',None]))
        self.assertEqual(result['excluded'],1)
        self.assertEqual(result['table'].iloc[0]['Frequency'],2)
        self.assertAlmostEqual(result['table'].iloc[0]['Percentage'],200/3)
        self.assertEqual(result['table']['Frequency'].sum(),3)
        self.assertTrue(eda.categorical_distribution(pd.Series([],dtype='string'))['table'].empty)
        charts.frequency_chart(result).to_json()

    def test_high_cardinality_remainder_collision_and_limits(self):
        values = pd.Series(['Other categories (combined)']*100+[f'C{i}' for i in range(100)])
        result = eda.categorical_distribution(values,top=10)
        self.assertEqual(len(result['table']),11)
        self.assertEqual(result['table']['Frequency'].sum(),200)
        self.assertNotEqual(result['remainder'],'Other categories (combined)')
        self.assertAlmostEqual(result['table']['Percentage'].sum(),100)
        self.assertLessEqual(len(eda.categorical_distribution(values,top=10000)['table']),21)

    def test_scatter_pairwise_exclusions_and_reproducible_sample(self):
        frame = pd.DataFrame({'x':np.arange(20000,dtype=float),'y':np.arange(20000,dtype=float)*2})
        frame.loc[0,'x'] = np.inf
        frame.loc[1,'y'] = np.nan
        before = frame.copy(deep=True)
        first = eda.relationship(frame,'x','y','numerical','numerical')
        second = eda.relationship(frame,'x','y','numerical','numerical')
        self.assertEqual(first['eligible'],19998)
        self.assertEqual(first['excluded'],2)
        self.assertEqual(len(first['data']),5000)
        self.assertTrue(first['sampled'])
        pd.testing.assert_frame_equal(first['data'],second['data'])
        pd.testing.assert_frame_equal(frame,before)
        self.assertEqual(len(charts.scatter_chart(first).data[0].x),5000)

    def test_mixed_relationship_both_axis_orders_exact_box_counts(self):
        frame = pd.DataFrame({'group':['A','A','B','B',None], 'value':[1.,3.,4.,np.inf,8.]})
        for x,y,xt,yt in [('group','value','categorical','numerical'),('value','group','numerical','categorical')]:
            result = eda.relationship(frame,x,y,xt,yt)
            self.assertEqual(result['kind'],'box')
            self.assertEqual(result['eligible'],3)
            self.assertEqual(result['data']['Finite values'].sum(),3)
            self.assertEqual(result['data'].iloc[0]['Median'],2)
            figure = charts.box_chart(result['data'],result['numeric'],result['category'])
            self.assertEqual(figure.data[0].median[0],2)
            self.assertIsNone(figure.data[0].y)
            figure.to_json()

    def test_large_group_boxes_use_all_rows(self):
        frame = pd.DataFrame({'group':['A']*10000+['B']*10000,'value':range(20000)})
        result = eda.relationship(frame,'group','value','categorical','numerical')
        self.assertEqual(result['data']['Finite values'].sum(),20000)
        self.assertEqual(result['data'].iloc[0]['Median'],4999.5)

    def test_categorical_relationship_bounded_heatmap_counts(self):
        frame = pd.DataFrame({'a':[f'A{i}' for i in range(100)], 'b':[f'B{i%20}' for i in range(100)]})
        result = eda.relationship(frame,'a','b','categorical','categorical')
        self.assertEqual(result['data'].shape,(11,11))
        self.assertEqual(result['data'].to_numpy().sum(),100)
        charts.heatmap_chart(result['data'],'a','b').to_json()

    def test_empty_relationships_and_unsupported_types(self):
        frame = pd.DataFrame({'a':pd.Series([],dtype='float64'),'b':pd.Series([],dtype='string')})
        self.assertEqual(eda.relationship(frame,'a','b','numerical','categorical')['eligible'],0)
        self.assertEqual(eda.relationship(frame,'a','b','categorical','categorical')['eligible'],0)
        with self.assertRaises(ValueError):
            eda.relationship(frame,'a','a','numerical','numerical')
        with self.assertRaises(ValueError):
            eda.relationship(frame,'a','b','datetime','categorical')

    def test_correlations_exact_pair_counts_and_missing_infinity(self):
        frame = pd.DataFrame({'a':[1.,2.,3.,4.,np.inf], 'b':[2.,4.,6.,None,10.],
                              'c':[-1.,-2.,-3.,-4.,-5.], 'constant':[3.]*5})
        result = eda.correlations(frame,list(frame))
        self.assertAlmostEqual(result['matrix'].loc['a','b'],1.)
        self.assertAlmostEqual(result['matrix'].loc['a','c'],-1.)
        self.assertEqual(result['observations'].loc['a','b'],3)
        self.assertTrue(pd.isna(result['matrix'].loc['a','constant']))
        self.assertEqual(len(result['pairs']),3)
        self.assertFalse((result['pairs']['First feature']==result['pairs']['Second feature']).any())
        charts.heatmap_chart(result['matrix'],'','',result['observations']).to_json()

    def test_correlation_insufficient_empty_and_column_limit(self):
        self.assertTrue(eda.correlations(pd.DataFrame(),[])['matrix'].empty)
        frame = pd.DataFrame({'a':[1,2],'b':[2,3]})
        self.assertTrue(eda.correlations(frame,['a','b'])['pairs'].empty)
        wide = pd.DataFrame({str(i):range(4) for i in range(21)})
        with self.assertRaises(ValueError):
            eda.correlations(wide,list(wide))
        with self.assertRaises(ValueError):
            eda.correlations(pd.DataFrame({'text':['a','b']}),['text'])

    def test_rule_based_recommendations(self):
        self.assertIn('Histogram',eda.recommendation('numerical'))
        self.assertIn('frequencies',eda.recommendation('categorical'))
        self.assertIn('Scatter',eda.recommendation('numerical','numerical'))
        self.assertIn('box',eda.recommendation('boolean','numerical'))
        self.assertIn('heatmap',eda.recommendation('categorical','boolean'))
        self.assertIn('No supported',eda.recommendation('datetime'))

    def test_bounded_session_cache_and_lifecycle(self):
        state = {}
        active = replace_dataset(state,'test.csv',b'x\n1\n2\n')
        result = eda.cached(active,('x',),lambda: {'a':1})
        self.assertIs(eda.cached(active,('x',),lambda: self.fail('recalculated')),result)
        for i in range(20):
            eda.cached(active,('item',i),lambda:i)
        self.assertEqual(len(active.eda_cache),eda.MAX_CACHE_ENTRIES)
        new = replace_dataset(state,'new.csv',b'y\n3\n')
        self.assertEqual(new.eda_cache,{})
        clear_dataset(state)
        self.assertIsNone(state[ACTIVE_KEY])


class EdaPageTests(unittest.TestCase):
    def test_all_modes_with_active_data(self):
        state = {}
        active = replace_dataset(state,'test.csv',b'x,y,group\n1,2,A\n2,4,A\n3,6,B\n4,8,B\n')
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'src/views/data_analysis.py'))
        app.session_state[ACTIVE_KEY] = active
        app.run(timeout=25)
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('plotly_chart')),2)
        app.selectbox(key=f'eda_feature_{active.fingerprint}').set_value('group').run()
        self.assertFalse(app.exception)
        for mode in ('Relationships','Correlations'):
            app.segmented_control(key='eda_mode').set_value(mode).run(timeout=25)
            self.assertFalse(app.exception)
            self.assertGreaterEqual(len(app.get('plotly_chart')),1)
        app.multiselect(key=f'eda_correlation_columns_{active.fingerprint}').set_value([]).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('plotly_chart')),0)

    def test_no_dataset_in_routed_application(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root/'main.py')).run(timeout=25)
        from streamlit.util import calc_hash
        from src.config import VIEWS
        app._page_hash = calc_hash(next(slug for name,slug,_ in VIEWS if name=='Data Analysis'))
        app.run(timeout=25).run(timeout=25)
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value,'Data Analysis')
        self.assertIn('Start with your dataset',[header.value for header in app.header])
        self.assertTrue(any(link.label=='Open Dataset Explorer' for link in app.get('page_link')))
        self.assertEqual(len(app.get('plotly_chart')),0)


if __name__=='__main__':
    unittest.main()
