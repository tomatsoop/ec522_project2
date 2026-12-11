
# US Electric Vehicle Registration Forecast

Sabrina Zhang  
EC 522 — Forecasting Final Project : Fall 2026

## Project Overview

This project evaluates several forecasting methods to predict monthly
electric vehicle registrations in the United States using historical
EV registrations, gasoline prices, and automobile loan interest rates.

## Required R Packages

- tidyverse
- fpp3
- ggtime
- glmnet
- forecast
- knitr

Install the required packages using:

```r
install.packages(c("tidyverse", "fpp3", "ggtime",
                   "glmnet", "forecast", "knitr"))
```

## Data Sources

- Ember — EV Sales Data Tracker
- ALFRED — US Regular All Formulations Gas Price (GASREGM)
- FRED — 60 Month New Car Auto Loan Rate (BRMALR0102)

## Running the Analysis

1. Clone or download this repository.
2. Set the working directory to the project directory.
3. Install the required R packages.
4. Ensure the CSV files are located in the `data/` folder.
5. Run the R script:

```r
source("final_script.R")
```

6. Open and render the Quarto write-up `project2_writeup.qmd` to reproduce the final report.

## Forecasting Methods

- Naive
- Seasonal Naive
- Mean
- Drift
- ETS
- ARIMA
- Log ARIMA
- ARIMAX
- Lasso Regression
- Equal-weight combined forecasts

## Updating the forecast

Final forecast uses data to predict EV registrations in November 2026.
The model can be updated by downloading new csv data from the sources 
and saved to `data/` under the same file names. The rendered Quarto document 
reports hard coded dates and interpretations. 


#### AI Disclosure 
ChatGPT was used to assist with code implementation, debugging, editing, and the README
section. Any changes and code product was reviewed by the author upon final implementation.
