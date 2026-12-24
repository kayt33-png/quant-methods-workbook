# From Financial Signals to Out-of-Sample Tests

**Kaung Thant** · Python · Coursework practice · Systematic trading

Can a classifier improve on a constant probability forecast? This teaching workbook connects simple factor rankings with a separate, time-ordered comparison of trading rules. All example prices are simulated.

This is a practice implementation inspired by smart-beta and quantitative trading tutorials. It is presented as a learning exercise, with fresh examples and explicit timing checks.

![Holdout wealth in an artificial market with one-session signal delay](results/signals.png)

[Open the worked notebook](walkthrough.ipynb) · [Read the implementation](workbook.py) · [Inspect the tests](test_analysis.py)

## Two exercises

**Cross-sectional ranks.** Rank stocks on 63-session momentum and low volatility. Compare a 70% momentum weighting with a 30% weighting. The [two portfolios](results/factors.csv) are end-of-sample illustrations. They never feed the earlier backtest.

**Delayed signals.** Compare a passive position, a 5/20-session trend rule, mean reversion, logistic regression and a random forest. Classifiers use recent returns, volatility and the distance from a rolling mean. A probability above 0.55 signals a long position.

- Construct the signal at close t and trade at close t+1. Evaluate the return ending at t+2.
- Reserve the last 30% of eligible feature dates for evaluation. Remove the last two training rows to avoid using holdout prices in training labels.
- Apply 0.10% per unit of position turnover, including initial entry and final liquidation.
- Compare the estimated probabilities with the training-period positive-return frequency using the Brier score. Lower values indicate smaller squared probability errors.

The [simulated example](results/brier.csv) gives the constant forecast a score of 0.250, versus 0.254 for logistic regression and 0.262 for the random forest. The more complex models do worse on this path. The illustration supports testing against simple baselines, without drawing conclusions about any actual security.

## Optional price data

~~~bash
python workbook.py --csv "../inputs/rba tutorial 1.2.csv" --stock pekat
~~~

Use a **Date** column with day-first dates, a **fbmklci** column and at least two complete, positive stock price columns over 180 or more sessions. Headers are normalised to lowercase. Set the stock argument to a matching lower-case column name.

## Run the example

Use Python 3.12 in the repository folder. The example works offline after installation.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python workbook.py
python -m unittest -v
~~~

In Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`. The notebook is optional. To run it, install JupyterLab in the same environment with `python -m pip install jupyterlab`, then use `python -m jupyter lab walkthrough.ipynb`.

The [results](results/) folder contains a snapshot of the example. New runs write to the ignored `local/` folder. Keep private inputs and any notebook outputs containing them off GitHub.
