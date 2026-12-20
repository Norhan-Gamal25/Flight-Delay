# Flight Delay Data Mining

Interactive Streamlit app for outlier detection, binary classification, clustering,
and association-rule analysis.

## Run locally

```text
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app includes a real, curated sample of 32,735 NYC flights from 2013 in
`data/nyc_flights_2013.csv`. It is based on the OpenIntro `nycflights` sample of
the `nycflights13` on-time records, sourced from the U.S. Bureau of Transportation
Statistics. The source data is CC0. Upload a CSV from the sidebar to use your own
data.

The app opens on **Classification** with `is_late` as the target (arrival delay
over 15 minutes). Inputs contain scheduled flight details and departure delay;
arrival time, air time, and arrival delay are excluded to avoid target leakage.
The default Logistic Regression is evaluated on both a stratified holdout and
repeated 5-fold cross-validation. On this historical sample, its 10-fold AUC
average is approximately 0.903 (standard deviation approximately 0.006). This is
a reproducible benchmark demonstration, not a guarantee of performance on current
flights or other airports.

Dataset references:

- [OpenIntro NYC flights dataset](https://www.openintro.org/data/index.php?data=nycflights)
- [nycflights13 dataset documentation and source](https://nycflights13.tidyverse.org/reference/flights.html)
- [nycflights13 repository and license](https://github.com/tidyverse/nycflights13)

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository. Include `app.py`, `dm_core.py`,
   `requirements.txt`, and the `data/nyc_flights_2013.csv` file.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app
   from that repository and select `app.py` as the entry point.
3. Deploy. The included historical flight dataset loads automatically; users can
   upload their own CSV from the sidebar.
