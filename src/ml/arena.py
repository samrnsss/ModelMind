"""Read-only adapters and ranking for existing classification/regression results."""
from dataclasses import dataclass
import numbers

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    higher: bool = True


METRICS = {
    'classification': (Metric('accuracy','Accuracy'), Metric('precision_macro','Precision (macro)'),
                       Metric('recall_macro','Recall (macro)'), Metric('f1_macro','F1 (macro)'),
                       Metric('roc_auc','ROC-AUC')),
    'regression': (Metric('MAE','MAE',False), Metric('MSE','MSE',False), Metric('RMSE','RMSE',False), Metric('R²','R²')),
}
TIMES = ('Training (s)', 'Prediction (s)')


def current_run(active):
    """Never fall back to an older run from another configuration or split."""
    prepared = getattr(active, 'prepared_experiment', None)
    if prepared is None or prepared.config.problem not in METRICS:
        return None
    run = getattr(prepared, f'{prepared.config.problem}_run', None)
    if run is None or run.config != prepared.config:
        return None
    if not (np.array_equal(run.train_positions, prepared.train_positions)
            and np.array_equal(run.test_positions, prepared.test_positions)):
        return None
    return run


def finite_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, (bool,np.bool_)) and np.isfinite(value)


def metric_value(value, metric):
    if not finite_number(value):
        return None
    value = float(value)
    if metric.key in ('MAE','MSE','RMSE') and value < 0:
        return None
    if metric.key == 'R²' and value > 1:
        return None
    if metric.key not in ('MAE','MSE','RMSE','R²') and not 0 <= value <= 1:
        return None
    return value


def comparison_data(run):
    """Normalize stored values only; no predictions or metric calculations."""
    metrics = METRICS[run.config.problem]
    rows, excluded, notes = [], [], []
    for result in run.results:
        if result.status != 'succeeded':
            excluded.append({'Model':result.name, 'Status':result.status, 'Reason':result.error or 'Model did not complete successfully.'})
            continue
        values = {metric.label:metric_value(result.metrics.get(metric.key),metric) for metric in metrics}
        if all(value is None for value in values.values()):
            excluded.append({'Model':result.name, 'Status':'unusable', 'Reason':'No valid finite evaluation metrics are stored.'})
            continue
        row = {'Model':result.name, **values}
        for label, field in zip(TIMES, ('training_seconds','prediction_seconds')):
            value = getattr(result,field,None)
            row[label] = float(value) if finite_number(value) and value >= 0 else None
        rows.append(row)
        for metric in metrics:
            if values[metric.label] is None:
                reason = getattr(result,'metric_reasons',{}).get(metric.key)
                if metric.key == 'roc_auc':
                    reason = getattr(result,'roc_auc_reason',None)
                notes.append({'Model':result.name, 'Field':metric.label,
                              'Reason':reason or 'No valid finite value is stored for this metric.'})
        for label in TIMES:
            if row[label] is None:
                notes.append({'Model':result.name,'Field':label,'Reason':'Timing is missing, nonfinite or negative.'})
        for notice in getattr(result,'notices',[]):
            notes.append({'Model':result.name,'Field':'Model warning','Reason':notice})
    columns = ['Model',*(metric.label for metric in metrics),*TIMES]
    return (pd.DataFrame(rows,columns=columns), pd.DataFrame(excluded,columns=['Model','Status','Reason']),
            pd.DataFrame(notes,columns=['Model','Field','Reason']))


def rank_models(table, metric):
    ranked = table.copy()
    ranked.insert(0,'Rank',ranked[metric.label].rank(method='min',ascending=not metric.higher,na_option='keep').astype('Int64'))
    return ranked.sort_values(['Rank','Model'],na_position='last',kind='stable').reset_index(drop=True)


def tradeoff_data(ranked, metric, timing):
    """Observed score gaps and times, without a synthetic overall score."""
    if timing not in TIMES:
        raise ValueError('Choose training or prediction time.')
    data = ranked.loc[ranked[metric.label].notna() & ranked[timing].notna(), ['Model',metric.label,timing]].copy()
    valid = ranked[metric.label].dropna()
    best = (valid.max() if metric.higher else valid.min()) if len(valid) else None
    # Subtraction can overflow for extreme valid R²/error values; expose unavailable gaps.
    with np.errstate(over='ignore',invalid='ignore'):
        data['Gap from leading score'] = best-data[metric.label] if metric.higher else data[metric.label]-best
    data['Gap from leading score'] = data['Gap from leading score'].replace([np.inf,-np.inf],np.nan)
    return data
