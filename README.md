# Flight Delay Data Mining

A Streamlit application for exploring flight data and applying common data-mining techniques. It includes a sample NYC flights dataset from 2013 and lets you upload another CSV for analysis.

## Requirements

- Python 3.9 or newer
- Packages listed in `requirements.txt`

## Run the application

From the project folder, install the dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit will print a local URL to open in your browser.

## Features

Choose an analysis task from the sidebar:

- **Classification** — train a classifier and review its metrics, confusion matrix, ROC curve, predictions, and repeated cross-validation results.
- **Outlier detection** — identify unusual numeric records using Z-score, standard deviation, IQR, or Mahalanobis scoring.
- **Clustering** — group records with K-means or hierarchical clustering and inspect cluster visualizations and summary metrics.
- **Association rules** — find relationships among selected columns using support, confidence, and lift.

The app loads `data/nyc_flights_2013.csv` by default. To analyze other data, upload a CSV from the sidebar. For classification, choose a binary target column; the default target is `is_late` when available.

## Project files

- `app.py` — Streamlit user interface
- `dm_core.py` — data cleaning and data-mining functions
- `data/nyc_flights_2013.csv` — bundled sample dataset
- `datamining-project-final-edition.ipynb` — project notebook
- `requirements.txt` — Python dependencies
