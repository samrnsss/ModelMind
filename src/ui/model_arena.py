"""Read-only comparison workspace for the current stored experiment."""
from dataclasses import asdict
import streamlit as st

from src.ml.arena import METRICS, TIMES, current_run, comparison_data, rank_models, tradeoff_data
from src.ml.arena_charts import comparison_chart, tradeoff_chart


def model_arena(active):
    run = current_run(active)
    if run is None:
        with st.container(border=True):
            st.header('No trained experiment to compare',anchor=False)
            st.write('Prepare a classification or regression experiment and train models to compare their held-out results here.')
            st.page_link('src/views/experiments.py',label='Open Experiments')
        return
    problem = run.config.problem
    st.text(f'{active.name} · {problem.title()} · Target: {run.config.target}')
    st.caption(f'{len(run.train_positions):,} training rows · {len(run.test_positions):,} test rows · '
               f'Seed {run.config.random_seed}. All comparisons use this stored run and its shared holdout split. '
               'Unprepared edits in Experiments do not change this run.')
    with st.expander('Stored experiment configuration'):
        st.json(asdict(run.config))
    table, excluded, notes = comparison_data(run)
    if not excluded.empty:
        with st.expander(f'Failed or unusable results ({len(excluded)})',expanded=table.empty):
            st.dataframe(excluded,hide_index=True,width='stretch')
    if table.empty:
        st.info('No successful models with valid metrics are available in this run.')
        st.page_link('src/views/experiments.py',label='Review the experiment')
        return
    options = METRICS[problem]
    chosen = st.selectbox('Rank by',[metric.label for metric in options],
                           key=f'arena_metric_{problem}',persist_state='session')
    metric = next(metric for metric in options if metric.label == chosen)
    ranked = rank_models(table,metric)
    direction = 'Higher' if metric.higher else 'Lower'
    st.caption(f'{direction} {chosen} is better. Exact ties share a rank; unavailable scores remain unranked. '
               'Click table headers to sort the display; the Rank column and highlight still use the selected metric.')
    leaders = ranked.loc[ranked['Rank'].eq(1).fillna(False)]
    with st.container(border=True):
        st.subheader(f'Leading on {chosen}',anchor=False)
        if leaders.empty:
            st.info('This metric is unavailable for every model. Choose another ranking metric.')
        else:
            st.text(' · '.join(leaders.Model.tolist()))
            st.write(f'Stored score: {leaders.iloc[0][chosen]:.8g}' + (' · Exact tie' if len(leaders)>1 else ''))
            st.caption('This is the leading result on the selected metric, not a claim of best overall performance.')
    st.header('Leaderboard',anchor=False)
    st.dataframe(ranked,hide_index=True,width='stretch')
    if problem == 'classification':
        st.caption('Precision, recall and F1 are macro averages. ROC-AUC is binary or macro one-vs-rest, as recorded by the engine.')
    else:
        st.caption('MAE and RMSE use target units; MSE uses squared units. R² can be negative and is unavailable on insufficient or constant test targets.')
    if not notes.empty:
        with st.expander('Metric availability and model warnings'):
            st.dataframe(notes,hide_index=True,width='stretch')
    st.header('Performance and speed',anchor=False)
    st.caption('Each chart has its own labeled scale and a zero baseline. Lime marks leaders on the selected score, '
               'not necessarily the fastest models. Missing values are omitted from the corresponding chart.')
    for field in (chosen,*TIMES):
        st.subheader(field,anchor=False)
        if ranked[field].notna().any():
            st.plotly_chart(comparison_chart(ranked,field),width='stretch',key=f'arena_bar_{field}')
        else:
            st.info(f'No valid {field} values are available.')
    st.header('Score and speed trade-offs',anchor=False)
    timing = st.selectbox('Compare score against',TIMES,key='arena_timing',persist_state='session')
    tradeoffs = tradeoff_data(ranked,metric,timing)
    if tradeoffs.empty:
        st.info('A valid score and timing are needed for this comparison.')
    else:
        st.caption(f'Further left means faster; {"higher" if metric.higher else "lower"} means better {chosen}. '
                   'Hover to identify models. Score gaps use the leading stored score, not a statistical significance threshold.')
        st.plotly_chart(tradeoff_chart(tradeoffs,metric,timing),width='stretch',key='arena_tradeoff')
        st.dataframe(tradeoffs,hide_index=True,width='stretch')
    st.caption('Training time excludes preprocessing. Classification prediction time includes probabilities; regression prediction '
               'time covers target predictions. These are single wall-clock measurements on this machine, not repeated benchmarks. '
               'Small score differences may not generalize. There are no confidence intervals or cross-validation results; '
               'repeated model selection against the same test split can bias estimates.')
