"""Fresh-process coverage for the quality -> Insights -> Experiments import chain."""
from pathlib import Path
import subprocess
import sys
import unittest


class RuntimeImportTests(unittest.TestCase):
    def test_quality_helper_and_consumers_import_in_fresh_process(self):
        root = Path(__file__).resolve().parents[1]
        script = '''
from pathlib import Path
import numpy as np
from src.datasets import quality
from src.ml import insights
from src.ui import experiments
assert Path(quality.__file__).resolve() == Path('src/datasets/quality.py').resolve()
assert insights.finite_quantiles is quality.finite_quantiles
np.testing.assert_allclose(quality.finite_quantiles([-1e308, 1e308], [.25,.5,.75]), [-5e307,0,5e307])
assert quality.numeric_statistics(__import__('pandas').Series([1e308,1e308]))['Mean'] == 1e308
'''
        completed = subprocess.run([sys.executable, '-B', '-c', script], cwd=root,
                                   capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_experiments_and_insights_render_in_fresh_process(self):
        root = Path(__file__).resolve().parents[1]
        script = '''
from pathlib import Path
from streamlit.testing.v1 import AppTest
from src.datasets.state import ACTIVE_KEY, replace_dataset
from src.ml.preprocessing import PreprocessingConfig, prepare_data
from src.ml.classification import run_classification
from src.ml.insights import commit_experiment_run
active = replace_dataset({}, 'test.csv', ('x,target\\n'+''.join(f'{i},{i%2}\\n' for i in range(20))).encode())
p = prepare_data(active.frame, PreprocessingConfig('target',('x',),('x',)))
commit_experiment_run(p, run_classification(p,['Decision Tree']))
active.prepared_experiment = p
app = AppTest.from_file(str(Path('main.py').resolve()))
app.session_state[ACTIVE_KEY] = active
app.run(timeout=30)
for page, title in [('experiments','Experiments'),('insights','Insights')]:
    app.switch_page(f'src/views/{page}.py').run(timeout=30).run(timeout=30)
    assert not app.exception, str(app.exception)
    assert app.title[0].value == title
    if page == 'experiments':
        assert app.selectbox(key=f'prep_target_{active.fingerprint}') is not None
    else:
        assert app.selectbox(key='insights_model_classification').value == 'Decision Tree'
        assert len(app.get('plotly_chart')) > 0
'''
        completed = subprocess.run([sys.executable, '-B', '-c', script], cwd=root,
                                   capture_output=True, text=True, timeout=90)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == '__main__':
    unittest.main()
