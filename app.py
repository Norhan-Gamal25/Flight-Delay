"""Streamlit GUI for the flight-delay data-mining project.  Run: streamlit run app.py"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from dm_core import *

st.set_page_config(page_title='Flight Delay Data Mining', layout='wide')
st.title('Flight Delay Data Mining')

# ---------------------------------------------------------------- load data
default_dataset = Path(__file__).parent / 'data' / 'nyc_flights_2013.csv'
up = st.sidebar.file_uploader('Upload a CSV', type='csv')
if up is not None:
    data = pd.read_csv(up)
    data_source = f'Uploaded file: {up.name}'
elif 'data' in st.session_state:
    data = st.session_state['data']
    data_source = st.session_state.get('data_source', 'Previously loaded data')
elif default_dataset.is_file():
    data = pd.read_csv(default_dataset)
    data_source = 'OpenIntro sample of NYC flights, 2013'
else:
    st.error(
        'The bundled NYC flight dataset is missing. Add '
        '`data/nyc_flights_2013.csv` to the deployment repository or upload a CSV.'
    )
    st.stop()
st.session_state['data'] = data
st.session_state['data_source'] = data_source
data = clean_frame(data)
st.sidebar.success(f'{len(data):,} rows x {data.shape[1]} columns')
st.caption(
    f'Dataset: {data_source}. Predicting arrival delay over 15 minutes using '
    'scheduled flight details and departure delay; arrival outcomes are excluded '
    'from model inputs.'
)
with st.expander('Preview data'):
    st.dataframe(data.head(50))

num_all, cat_all = split_cols(data)
binary_cols = [c for c in data.columns if data[c].nunique() == 2]
task = st.sidebar.selectbox(
    'Task',
    ['Outlier detection', 'Classification', 'Clustering', 'Association rules'],
    index=1,
)
SAMPLE = 20000

# ---------------------------------------------------------------- outlier detection
if task == 'Outlier detection':
    method = st.sidebar.selectbox('Method', ['Z-score', 'Standard deviation', 'IQR', 'Mahalanobis'])
    key = {'Z-score': 'zscore', 'Standard deviation': 'sd', 'IQR': 'iqr', 'Mahalanobis': 'mahalanobis'}[method]
    feats = st.sidebar.multiselect('Numeric features', num_all, default=num_all[:4])
    thr = st.sidebar.slider('Threshold', 0.5, 10.0, float(default_threshold(key, max(len(feats), 1))), 0.1)
    label = st.sidebar.selectbox('Reference label (optional)', ['none'] + binary_cols)
    if st.sidebar.button('Run') and feats:
        d = data.sample(min(len(data), SAMPLE), random_state=SEED)
        score = outlier_scores(d[feats], key); flag = (score > thr).astype(int)
        st.metric('Flagged as outliers', f'{int(flag.sum()):,} ({flag.mean():.2%})')
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(); ax.hist(score.clip(upper=score.quantile(.999)), bins=60); ax.axvline(thr, color='red', ls='--'); ax.set(title='Anomaly score + threshold'); c1.pyplot(fig)
        fig, ax = plt.subplots()
        if len(feats) >= 2: ax.scatter(d[feats[0]], d[feats[1]], c=flag, cmap='coolwarm', s=6); ax.set(xlabel=feats[0], ylabel=feats[1], title='2D scatter (red = outlier)')
        c2.pyplot(fig)
        st.subheader('Flagged rows'); st.dataframe(d.assign(score=score.round(3))[flag == 1].sort_values('score', ascending=False).head(200))
        if label != 'none':
            y = d[label].astype(int); m = eval_binary(y, flag, score); cm = m.pop('cm')
            st.subheader('Evaluation vs label'); st.table(pd.DataFrame([m]).round(4))
            fig, ax = plt.subplots(figsize=(3.5, 3)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax); st.pyplot(fig)

# ---------------------------------------------------------------- classification
elif task == 'Classification':
    if not binary_cols:
        st.warning('Classification requires a binary target column (exactly two values).')
        st.stop()
    target = st.sidebar.selectbox('Target', binary_cols, index=binary_cols.index('is_late') if 'is_late' in binary_cols else 0)
    name = st.sidebar.selectbox('Classifier', ['Logistic Regression', 'Decision Tree', 'Random Forest', 'KNN'])
    test_size = st.sidebar.slider('Test size', 0.1, 0.5, 0.2, 0.05)
    scale = st.sidebar.selectbox('Scaling', ['standard', 'minmax', 'none'])
    params = {}
    if name in ('Decision Tree', 'Random Forest'): params['max_depth'] = st.sidebar.slider('max_depth', 2, 30, 10)
    if name == 'Random Forest': params['n_estimators'] = st.sidebar.slider('n_estimators', 50, 300, 100, 50)
    if name == 'KNN': params['k'] = st.sidebar.slider('k', 1, 51, 11, 2)
    if name == 'Logistic Regression': params['C'] = st.sidebar.select_slider('C', [0.01, 0.1, 1.0, 10.0], 1.0)
    if st.sidebar.button('Run model + robustness check'):
        res = run_classification(data, target, name, test_size=test_size, scale=scale, max_rows=40000, **params)
        cols = st.columns(5)
        for col, k in zip(cols, ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']):
            col.metric(k, f'{res[k]:.3f}' if k in res else 'N/A')
        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(); sns.heatmap(res['cm'], annot=True, fmt='d', cmap='Blues', ax=ax); ax.set(title='Confusion matrix', xlabel='predicted', ylabel='actual'); c1.pyplot(fig)
        if res['roc'] is None:
            c2.info('ROC curve and AUC are unavailable because the test split contains only one class.')
        else:
            fpr, tpr, _ = res['roc']; fig, ax = plt.subplots(); ax.plot(fpr, tpr, label=f"AUC={res['AUC']:.3f}"); ax.plot([0, 1], [0, 1], 'k--'); ax.legend(); ax.set(title='ROC curve'); c2.pyplot(fig)
        st.subheader('Predictions (test set)'); st.dataframe(res['table'].head(500))
        st.subheader('Robustness: repeated stratified cross-validation')
        st.caption(
            'Five folds repeated twice (10 evaluations). Preprocessing is fitted '
            'inside each training fold; values below show mean and fold-to-fold '
            'standard deviation.'
        )
        fold_scores = run_robustness(
            data,
            target,
            name,
            scale=scale,
            n_splits=5,
            n_repeats=2,
            max_rows=40000,
            **params,
        )
        summary = pd.DataFrame(
            {"Mean": fold_scores.mean(), "Std. dev.": fold_scores.std(ddof=1)}
        )
        st.dataframe(summary.round(3))
        st.line_chart(fold_scores[['AUC', 'F1']])

# ---------------------------------------------------------------- clustering
elif task == 'Clustering':
    method = st.sidebar.selectbox('Method', ['K-means', 'Hierarchical'])
    k = st.sidebar.slider('k (clusters)', 2, 10, 4)
    feats = st.sidebar.multiselect('Numeric features', num_all, default=num_all[:5])
    if st.sidebar.button('Run') and feats:
        r = run_clustering(data, method, k, feats, max_rows=4000)
        c = st.columns(2); c[0].metric('SSE', f"{r['sse']:.0f}"); c[1].metric('Silhouette', f"{r['silhouette']:.3f}")
        fig, ax = plt.subplots(); ax.scatter(r['xy'][:, 0], r['xy'][:, 1], c=r['labels'], cmap='tab10', s=8); ax.set(title='Clusters (PCA 2D)'); st.pyplot(fig)
        sizes = pd.Series(r['labels']).value_counts().sort_index(); fig, ax = plt.subplots(); sizes.plot.bar(ax=ax); ax.set(title='Cluster sizes'); st.pyplot(fig)
        st.dataframe(data.loc[r['index'], feats].assign(cluster=r['labels']).head(500))

# ---------------------------------------------------------------- association rules
else:
    cols = st.sidebar.multiselect('Columns for baskets', list(data.columns), default=[c for c in cat_all][:4] + [c for c in binary_cols][:1])
    min_sup = st.sidebar.slider('min_support', 0.01, 0.5, 0.05, 0.01)
    min_conf = st.sidebar.slider('min_confidence', 0.1, 1.0, 0.3, 0.05)
    min_lift = st.sidebar.slider('min_lift', 1.0, 3.0, 1.1, 0.1)
    if st.sidebar.button('Run') and cols:
        d = data[cols].sample(min(len(data), 20000), random_state=SEED).copy()
        for c in d.columns:
            if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 6:
                d[c] = pd.qcut(d[c].rank(method='first'), 3, labels=['low', 'mid', 'high']).astype(str)
        rules = association_rules_df(apriori(make_basket(d, cols), min_support=min_sup, max_len=3), min_conf, min_lift)
        st.metric('Rules found', len(rules)); st.dataframe(rules.round(3).head(200))
        if len(rules):
            top = rules.head(10).iloc[::-1]; fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(top['antecedent'] + ' -> ' + top['consequent'], top['lift']); ax.set(title='Top rules by lift'); st.pyplot(fig)
            fig, ax = plt.subplots(); s = ax.scatter(rules['support'], rules['confidence'], c=rules['lift'], cmap='viridis'); plt.colorbar(s, label='lift'); ax.set(xlabel='support', ylabel='confidence'); st.pyplot(fig)
