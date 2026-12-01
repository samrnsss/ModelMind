"""Factual held-out diagnostics and fitted-model explanations; never fit models."""
import numpy as np
import pandas as pd
from sklearn.metrics import get_scorer
from src.datasets.quality import finite_quantiles, numeric_statistics

MAX_PERMUTATION_ROWS = 500
MAX_PERMUTATION_FEATURES = 10
PERMUTATION_REPEATS = 3


def commit_experiment_run(prepared, run):
    """Commit a completed run and immediately release obsolete fitted-result caches."""
    setattr(prepared, f'{run.config.problem}_run', run)
    getattr(prepared, 'insights_cache', {}).clear()


def result_cache(prepared, result):
    cache = getattr(prepared, 'insights_cache', None)
    if cache is None:
        cache = prepared.insights_cache = {}
    # Keep only current run results, and retain identity to prevent stale reuse on retrain.
    run = getattr(prepared, f'{prepared.config.problem}_run', None)
    current = {item.name:item for item in run.results} if run is not None else {result.name:result}
    for name in list(cache):
        if cache[name]['result'] is not current.get(name):
            del cache[name]
    if result.name not in cache or cache[result.name]['result'] is not result:
        cache[result.name] = {'result':result}
    return cache[result.name]


def importance_method(result):
    pipeline = getattr(result,'pipeline',None)
    if pipeline is None or not getattr(pipeline,'steps',None):
        return 'unsupported'
    model = pipeline.steps[-1][1]
    if hasattr(model,'feature_importances_'):
        return 'native'
    if hasattr(model,'coef_'):
        return 'coefficients'
    return 'permutation' if callable(getattr(model,'predict',None)) else 'unsupported'


def feature_influence(prepared, result, selected=(), class_index=0):
    """One cached explanation per fitted result, replaced when options change."""
    method = importance_method(result)
    key = (method,tuple(selected),class_index)
    cache = result_cache(prepared,result)
    if cache.get('importance_key') == key:
        return cache['importance']
    output = {'method':method,'table':pd.DataFrame(),'observations':[],'error':None}
    try:
        if method == 'unsupported':
            raise ValueError('No supported fitted predictor is available for this result.')
        model = result.pipeline.steps[-1][1]
        if method in ('native','coefficients'):
            values = np.asarray(model.feature_importances_ if method=='native' else model.coef_,dtype=float)
            if values.ndim == 2:
                if not 0 <= class_index < len(values):
                    raise ValueError('Choose an available coefficient class.')
                values = values[class_index]
            if values.ndim != 1 or len(values) != len(prepared.feature_names) or not np.isfinite(values).all():
                raise ValueError('Importance values do not match the transformed feature names or are nonfinite.')
            output['table'] = pd.DataFrame({'Feature':prepared.feature_names,'Influence':values})
            output['table'] = output['table'].iloc[np.argsort(-np.abs(values),kind='stable')].reset_index(drop=True)
        else:
            selected = tuple(selected)
            if not selected or len(set(selected)) != len(selected) or len(selected)>MAX_PERMUTATION_FEATURES:
                raise ValueError('Select 1–10 distinct input features for permutation importance.')
            if not set(selected).issubset(prepared.config.features):
                raise ValueError('A selected feature is not an input to this experiment.')
            rows = len(prepared.y_test)
            if not rows:
                raise ValueError('Held-out observations are required.')
            rng = np.random.default_rng(prepared.config.random_seed)
            indices = np.sort(rng.choice(rows,min(rows,MAX_PERMUTATION_ROWS),replace=False))
            x = prepared.X_test_raw.iloc[indices].copy()
            y = prepared.y_test.iloc[indices]
            scoring = 'accuracy' if prepared.config.problem=='classification' else 'neg_mean_absolute_error'
            scorer = get_scorer(scoring)
            baseline = float(scorer(result.pipeline,x,y))
            records = []
            for feature in selected:
                original = x[feature].copy()
                drops = []
                for _ in range(PERMUTATION_REPEATS):
                    x[feature] = original.iloc[rng.permutation(len(x))].to_numpy()
                    drops.append(baseline-float(scorer(result.pipeline,x,y)))
                x[feature] = original
                records.append({'Feature':feature,'Influence':float(np.mean(drops)),
                                'Repeat SD':float(np.std(drops,ddof=1))})
            if not np.isfinite(baseline) or not all(np.isfinite(row['Influence']) and np.isfinite(row['Repeat SD']) for row in records):
                raise ValueError('Permutation scores were nonfinite for these observations.')
            output.update(rows=len(x),total_rows=rows,scoring=scoring,baseline=baseline,repeats=PERMUTATION_REPEATS,
                          positions=prepared.test_positions[indices])
            output['table'] = pd.DataFrame(records).sort_values('Influence',ascending=False,kind='stable').reset_index(drop=True)
        if not output['table'].empty:
            first = output['table'].iloc[0]
            if method=='coefficients':
                sentence=f'{first.Feature} has the largest absolute coefficient in this displayed coefficient vector ({first.Influence:.6g}).'
            else:
                sentence=f'{first.Feature} is first by {method} importance among the displayed analysis features ({first.Influence:.6g}); ties may share that value.'
            output['observations'].append(sentence)
    except Exception as exc:
        output['error'] = f'{type(exc).__name__}: {exc}'
    cache['importance_key'], cache['importance'] = key, output
    return output


def error_analysis(prepared, result):
    cache = result_cache(prepared,result)
    if 'errors' in cache:
        return cache['errors']
    actual, predicted = np.asarray(result.actual), np.asarray(result.predictions)
    positions = prepared.test_positions
    if actual.ndim!=1 or predicted.shape!=actual.shape or len(actual)!=len(positions):
        raise ValueError('Stored predictions are not aligned with this test split.')
    observations=[]
    if prepared.config.problem=='classification':
        valid = pd.notna(actual) & pd.notna(predicted)
        a,p = actual[valid],predicted[valid]
        wrong = a!=p
        samples = pd.DataFrame({'Row position':positions[valid][wrong],'Actual':a[wrong],'Predicted':p[wrong]})
        breakdown = pd.DataFrame({'Actual':a,'Predicted':p}).value_counts(sort=True).rename('Rows').reset_index()
        per_class = pd.DataFrame([{'Class':label,**result.report.get(f'Class: {label}',{})} for label in result.labels])
        binary = None
        if len(result.labels)==2:
            negative, positive = result.labels
            fp = int(((a==negative)&(p==positive)).sum())
            fn = int(((a==positive)&(p==negative)).sum())
            binary = {'Positive class':positive,'Negative class':negative,'False positives':fp,'False negatives':fn}
            samples['Error type'] = np.where(samples.Predicted==positive,'False positive','False negative')
        observations.append(f'{int(wrong.sum()):,} of {len(a):,} evaluated observations were misclassified.')
        for row in per_class.to_dict('records'):
            precision,recall=row.get('precision'),row.get('recall')
            if precision is not None and recall is not None and np.isfinite(precision) and np.isfinite(recall) and recall>precision:
                observations.append(f'Class {row["Class"]}: stored recall ({recall:.4g}) exceeds precision ({precision:.4g}).')
        output=dict(samples=samples,breakdown=breakdown,per_class=per_class,binary=binary,
                    omitted=int((~valid).sum()),observations=observations[:6])
    else:
        a,p=actual.astype(float),predicted.astype(float)
        residual=np.asarray(result.residuals,dtype=float)
        if residual.shape!=a.shape:
            raise ValueError('Stored residuals are not aligned with test observations.')
        valid=np.isfinite(a)&np.isfinite(p)&np.isfinite(residual)
        a,p,r=a[valid],p[valid],residual[valid]
        samples=pd.DataFrame({'Row position':positions[valid],'Actual':a,'Predicted':p,'Residual':r,'Absolute error':np.abs(r)})
        samples=samples.sort_values('Absolute error',ascending=False,kind='stable').reset_index(drop=True)
        summary={'Evaluated rows':len(r),'Overpredictions':int((r<0).sum()),'Underpredictions':int((r>0).sum()),'Exact predictions':int((r==0).sum())}
        if len(r):
            stats = numeric_statistics(pd.Series(r))
            summary.update({'Mean residual':stats['Mean'],'Median residual':stats['Median'],
                            'Residual 25%':stats['25%'],'Residual 75%':stats['75%']})
            observations.append(f'{summary["Overpredictions"]:,} overpredictions and {summary["Underpredictions"]:,} underpredictions among {len(r):,} finite test rows.')
        ranges=pd.DataFrame()
        ranges_reason = None
        if len(a)>=20 and len(np.unique(a))>=4:
            try:
                edges = np.unique(finite_quantiles(a, [0,.25,.5,.75,1]))
                if len(edges)<2 or not np.isfinite(edges).all() or not (edges[1:]>edges[:-1]).all() or edges[0]>a.min() or edges[-1]<a.max():
                    raise ValueError('Finite increasing boundaries covering all targets could not be constructed.')
                bins = np.searchsorted(edges[1:-1], a, side='left')
                records = []
                for i in range(len(edges)-1):
                    group = r[bins==i]
                    if not len(group):
                        continue
                    records.append({'Target range':f'{"[" if i==0 else "("}{float(edges[i])!r}, {float(edges[i+1])!r}]',
                                    'Rows':len(group), 'MAE':numeric_statistics(pd.Series(np.abs(group)))['Mean'],
                                    'Mean_residual':numeric_statistics(pd.Series(group))['Mean']})
                ranges = pd.DataFrame(records)
            except (ValueError, FloatingPointError, OverflowError) as exc:
                ranges_reason = f'Target-range comparison unavailable: {exc}'
        if not ranges.empty:
            eligible=ranges.loc[(ranges.Rows>=5)&ranges.MAE.notna()]
            if len(eligible)>=2:
                top=eligible.loc[eligible.MAE.idxmax()]
                observations.append(f'Target range {top["Target range"]} has the largest observed MAE among ranges with at least 5 rows ({top.MAE:.6g}; {top.Rows} rows).')
        output=dict(samples=samples,summary=summary,ranges=ranges,ranges_reason=ranges_reason,
                    omitted=int((~valid).sum()),observations=observations)
    cache['errors']=output
    return output
