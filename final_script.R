library(tidyverse)
library(fpp3)
library(ggtime)
library(glmnet)


# Reading in the data
ev = read_csv("data/monthly_ev_sales.csv")
gas = read_csv("data/gas_initial_release_only.csv")
car_rate = read_csv("data/60_new_car_rate.csv")
ev
# Filtering EV and adding log
ev = ev |>
  filter(
    Area == "United States",
    Drivetrain == "Electric vehicle (BEV+PHEV)") |>
  select(Date, Registrations) |>
  mutate(Date = yearmonth(Date)) |>
  arrange(Date) |>
  mutate(diff_ev = difference(log(Registrations)))

# Filter Gas and add lags
gas = gas |> rename(gas_price = GASREGM, Date = period_start_date) |> select(-realtime_start_date)
gas = gas |> mutate(                        # Taking the log difference and its lags
  gas_diff = difference(log(gas_price)), 
  diff_lag4 = lag(gas_diff, 4),
  diff_lag6 = lag(gas_diff, 6), 
  diff_lag8 = lag(gas_diff, 8)) |>
  mutate(Date = yearmonth(Date)) |> as_tsibble(index = Date)

# Group Car rates by monthly average and add lags
car_rate = car_rate |> 
  rename(rate = BRMALR0102, Date = observation_date) |> 
  mutate(Date = yearmonth(Date)) |>
  group_by(Date) |>
  summarise(rate = mean(rate, na.rm = TRUE)) |>
  ungroup() |>  arrange(Date) |>
  as_tsibble(index = Date) |>
  mutate(rate_diff = difference(rate),
         rate_lag1 = lag(rate_diff, 1),
         rate_lag3 = lag(rate_diff, 3),
         rate_lag6 = lag(rate_diff, 6))

# Merge the data sets
ev_gas = ev |> left_join(gas, by = "Date") |> left_join(car_rate, by = "Date") |> 
  as_tsibble(index = Date)

# Plotted Logged Difference EV Growth with Policy Shocks
ev_gas_plot = ev_gas |>
  filter(Date >= yearmonth("2022 May")) |>
  ggplot(aes(x = Date, y = diff_ev)) + geom_line() +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_vline(
    xintercept = yearmonth("2023 Jan"),
    color = "blue",
    linetype = "dashed") +
  geom_vline(
    xintercept = yearmonth("2025 Oct"),
    color = "red",
    linetype = "dashed") +
  labs(title = "EV Growth Around Policy Changes",
    y = "Log-differenced EV registrations") + 
  annotate(
    "text",
    x = yearmonth("2023 Jan"),
    y = Inf,
    label = "Manufacturer Sales Cap Removed",
    color = "blue",
    vjust = 1.5,
    hjust = 0
  ) +
  annotate(
    "text",
    x = yearmonth("2025 Oct"),
    y = Inf,
    label = "Federal EV Tax Credits Expire",
    color = "red",
    vjust = 3,
    hjust = 1
  ) +
geom_vline(
  xintercept = yearmonth("2025 Jul"),
  color = "darkorange",
  linetype = "dashed"
) +
  annotate(
    "text",
    x = yearmonth("2025 Jul"),
    y = Inf,
    label = "Tax Credit Expiration Announced",
    color = "darkorange",
    vjust = 5,
    hjust = 1
  ) +theme_minimal()

# Train test split
# Setting up train test split: We subset Jan 2023 
train = ev_gas |> filter(Date < yearmonth("2023 Jan"))
test = ev_gas |> filter(Date >= yearmonth("2023 Jan"))
nrow(train) #144 
nrow(test) # 45 month 

# Starting Models
model_train= train |>
  model(naive = NAIVE(Registrations), 
        snaive = SNAIVE(Registrations),
        mean = MEAN(Registrations),
        drift = RW(Registrations ~ drift()),
        ets = ETS(Registrations), 
        arima = ARIMA(Registrations), 
        log_arima = ARIMA(log(Registrations)), 
        arimax = ARIMA(log(Registrations) ~
                diff_lag4 + diff_lag6 +
                diff_lag8 + rate_lag1 +
                rate_lag3 + rate_lag6))

# Evaluating training error
model_err_train = model_train |> accuracy() |> 
  select(.model, RMSE, MAE, MAPE) |> arrange(RMSE)

# FRQ
model_err_train |> knitr::kable()
# The bench mark model we are trying to beat is the Drift model for simple bench mark and the ARIMA model.

# Setting up function 
# Set up Comparing RMSE function 

# FRQ 
# Plotting residuals 
r_ets =  model_train |> select(ets) |> gg_tsresiduals()
r_arima = model_train |> select(arima) |> gg_tsresiduals()
r_log_arima = model_train |> select(log_arima) |> gg_tsresiduals()

r_ets
r_arima
r_log_arima

#Ljung residual test
lb_results = model_train |>
  augment() |>
  features(.innov, ljung_box, lag = 12) |> knitr::kable(digits = 4)

# Trying out a lasso for every lag and parameter
# For loop for every lag 1-12 for every parameter


library(glmnet)

#Lasso Regression 

# 1. Generate lagged predictors
ev_gas = ev_gas |> arrange(Date)

for (i in 1:12) {
  ev_gas = ev_gas |>
    mutate(
      !!paste0("ev_lag", i) := lag(diff_ev, i),
      !!paste0("gas_lag", i) := lag(gas_diff, i),
      !!paste0("rate_lag", i) := lag(rate_diff, i))}

# 2. Prepare training data
lasso_train = ev_gas |>
  filter(Date < yearmonth("2023 Jan")) |>
  as_tibble() |>
  select(
    diff_ev,
    matches("^(ev|gas|rate)_lag[0-9]+$")
  ) |>
  drop_na()

x_train = lasso_train |>
  select(-diff_ev) |>
  as.matrix()

y_train = lasso_train$diff_ev

# Verify predictors
colnames(x_train)
ncol(x_train)

# 3. Initial Lasso estimation
lasso_model = glmnet(
  x = x_train,
  y = y_train,
  alpha = 1,
  standardize = TRUE)

# Coefficient paths
plot(lasso_model, xvar = "lambda", label = TRUE)

# Identify the first retained predictor
coef(lasso_model, s = lasso_model$lambda[2])


# Optimizing Lambda 
lambda_grid = exp(seq(-8, -1, length.out = 100))

n_train = nrow(x_train)
initial_train = 96

cv_errors = matrix(
  NA_real_,
  nrow = n_train - initial_train,
  ncol = length(lambda_grid))

for (i in initial_train:(n_train - 1)) {
  
  fit = glmnet(
    x_train[1:i, ],
    y_train[1:i],
    alpha = 1,
    lambda = lambda_grid,
    standardize = TRUE)
  
  pred = predict(
    fit, newx = x_train[i + 1, , drop = FALSE],
    s = lambda_grid)
  
  cv_errors[i - initial_train + 1, ] =
    (y_train[i + 1] - pred)^2}

# Find RMSE-minimizing lambda
cv_rmse = sqrt(colMeans(cv_errors))

best_lambda = lambda_grid[which.min(cv_rmse)]

best_lambda
min(cv_rmse)

# Plot validation RMSE
optimal_lambda = tibble(
  lambda = lambda_grid,
  RMSE = cv_rmse) |>
  ggplot(aes(x = log(lambda), y = RMSE)) +
  geom_line() +
  geom_vline(
    xintercept = log(best_lambda),
    linetype = "dashed",
    color = "red") +
  labs(
    title = "Lasso Lambda Optimization",
    subtitle = "Expanding-window validation",
    x = "Log Lambda", y = "Validation RMSE (Log Growth)") + theme_minimal()


# ============================================================
# REFIT MODEL USING OPTIMAL LAMBDA
# ============================================================

lasso_final = glmnet(
  x_train, y_train,
  alpha = 1, lambda = best_lambda,standardize = TRUE)

# Extract retained coefficients
b = as.matrix(coef(lasso_final))

b[b[, 1] != 0, , drop = FALSE]

# Number of retained predictors, excluding intercept
sum(b[-1, 1] != 0)


# ============================================================
# RESIDUAL DIAGNOSTICS
# ============================================================

lasso_fitted = as.numeric(
  predict(lasso_final, newx = x_train))

lasso_residuals = y_train - lasso_fitted

# Residual time plot
tibble(
  observation = seq_along(lasso_residuals),
  residual = lasso_residuals) |>
  ggplot(aes(x = observation, y = residual)) +
  geom_line() +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(
    title = "Lasso Training Residuals",
    x = "Observation", y = "Residual") + theme_minimal()

# Residual autocorrelation
acf(lasso_residuals, lag.max = 24, main = "ACF of Lasso Residuals")

# Ljung-Box test
Box.test(lasso_residuals, lag = 12,type = "Ljung-Box")


# ============================================================
# OUT-OF-SAMPLE EXPANDING-WINDOW FORECASTING
# ============================================================

# Previous month's registrations for back-transformation
ev_gas = ev_gas |>
  mutate(prev_reg = lag(Registrations))

# Prepare complete dataset
lasso_data = ev_gas |>
  as_tibble() |>
  select(Date, Registrations, prev_reg,diff_ev,
    all_of(colnames(x_train))) |> drop_na()

x_all = lasso_data |>
  select(all_of(colnames(x_train))) |>
  as.matrix()

y_all = lasso_data$diff_ev

# Initial training period ends December 2022
initial = sum(lasso_data$Date < yearmonth("2023 Jan"))

n = nrow(lasso_data)

predictions = rep(NA_real_, n)

# Expanding-window one-step-ahead forecasting
for (i in initial:(n - 1)) {
  
  fit = glmnet(
    x_all[1:i, ],
    y_all[1:i],
    alpha = 1,
    lambda = best_lambda,
    standardize = TRUE)
  
  predictions[i + 1] = as.numeric(
    predict(fit, newx = x_all[i + 1, , drop = FALSE]))}

# Back-transform predicted growth to registration levels
lasso_results = lasso_data |>
  mutate(
    pred_growth = predictions,
    pred_reg = prev_reg * exp(pred_growth),
    error = Registrations - pred_reg
  ) |>
  filter(Date >= yearmonth("2023 Jan"))


# ============================================================
# OUT-OF-SAMPLE FORECAST ACCURACY
# ============================================================

lasso_accuracy = lasso_results |>
  summarise(
    .model = "lasso_expanding",
    RMSE = sqrt(mean(error^2)),
    MAE = mean(abs(error)),
    MAPE = mean(abs(error / Registrations)) * 100
  )

lasso_accuracy

# Accuracy table
lasso_accuracy |> knitr::kable(digits = 2)

# Actual versus predicted registrations
lasso_plot = lasso_results |>
  ggplot(aes(x = Date)) +
  geom_line(aes(y = Registrations, color = "Actual")) +
  geom_line( aes(y = pred_reg, color = "Lasso")) +
  labs(
    title = "Lasso Out-of-Sample Forecasts",
    subtitle = "Expanding-window one-month-ahead forecasts",
    x = "Date", y = "EV Registrations",color = NULL) +theme_minimal()

### Benchmark models 
# Expanding-window cross-validation
ev_cv = ev_gas |>
  stretch_tsibble(.init = 144, .step = 1)

# Estimate competing models
model_cv = ev_cv |>
  model(
    naive = NAIVE(Registrations),
    snaive = SNAIVE(Registrations),
    mean = MEAN(Registrations),
    drift = RW(Registrations ~ drift()),
    ets = ETS(Registrations),
    arima = ARIMA(Registrations),
    log_arima = ARIMA(log(Registrations)))

# One-month-ahead forecasts
model_fc = model_cv |> forecast(h = 1) |>filter(Date <= max(ev_gas$Date))

# Out-of-sample accuracy
model_cv_accuracy = model_fc |>
  accuracy(ev_gas) |> select(.model, RMSE, MAE, MAPE) |> arrange(RMSE)

# ARIMAX expanding-window estimation
arimax_cv = ev_cv |>
  model(
    arimax = ARIMA(log(Registrations) ~
                     diff_lag4 + diff_lag6 +
                     diff_lag8 + rate_lag1 +
                     rate_lag3 + rate_lag6))

# Prepare predictor values for each forecast month
arimax_new = ev_cv |>
  new_data(n = 1) |>
  left_join(ev_gas |>as_tibble() |>
      select(Date, diff_lag4, diff_lag6, diff_lag8,
        rate_lag1, rate_lag3, rate_lag6), by = "Date") |>
  filter(Date <= max(ev_gas$Date))

# One-month-ahead forecasts
arimax_fc = arimax_cv |> forecast(new_data = arimax_new)

# Out-of-sample accuracy
arimax_accuracy = arimax_fc |> accuracy(ev_gas) |>select(.model, RMSE, MAE, MAPE)

# ARIMAX vs Lasso
arimax_lasso_plot = ggplot() +
  geom_line(
    data = test,
    aes(x = Date, y = Registrations, color = "Actual")
  ) +
  geom_line(
    data = arimax_fc |> as_tibble(),
    aes(x = Date, y = .mean, color = "ARIMAX")
  ) +
  geom_line(
    data = lasso_results,
    aes(x = Date, y = pred_reg, color = "Lasso")
  ) +
  scale_color_manual(values = c(
    "Actual" = "black",
    "ARIMAX" = "red",
    "Lasso" = "darkgreen"
  )) +
  labs(
    title = "ARIMAX vs Lasso Forecasts",
    subtitle = "Expanding-window one-month-ahead forecasts",
    x = "Date",
    y = "EV Registrations",
    color = "Model"
  ) +
  theme_minimal()

arimax_lasso_plot

# Equal weight forecast model from ETS + ARIMA + Log(ARIMA)
combined_cv = model_cv |>
  mutate(combined = (ets + arima + log_arima) / 3)

combined_fc = combined_cv |>
  select(combined) |>
  forecast(h = 1) |>
  filter(Date <= max(ev_gas$Date))

combined_accuracy = combined_fc |>
  accuracy(ev_gas) |>
  select(.model, RMSE, MAE, MAPE)


# Equal weights forecast
final_accuracy = bind_rows(model_cv_accuracy,
                           lasso_accuracy, arimax_accuracy,
                           combined_accuracy) |> arrange(RMSE)

# Combine forecasts from the four models
forecast_plot = bind_rows(
  model_fc |>
    filter(.model %in% c(
      "log_arima", "drift", "arima", "ets", "naive"
    )) |>
    as_tibble() |>
    select(Date, .model, prediction = .mean),
  
  arimax_fc |>
    as_tibble() |>
    select(Date, .model, prediction = .mean),
  
  lasso_results |>
    transmute(Date, .model = "lasso", prediction = pred_reg),
  
  combined_fc |>
    as_tibble() |>
    select(Date, .model, prediction = .mean)
)

combined_interval = combined_fc |>
  hilo(level = 95) |>
  unpack_hilo(`95%`) |>
  as_tibble()

# Plot forecasts against actual registrations
forecast_graph = ggplot() +
  geom_ribbon(
    data = combined_interval,
    aes(
      x = Date, ymin = `95%_lower`, ymax = `95%_upper`),
    fill = "blue", alpha = 0.12) +
  geom_line(
    data = test, aes(x = Date, y = Registrations, color = "Actual"), linewidth = 1) +
  geom_line(
    data = forecast_plot,
    aes(x = Date, y = prediction, color = .model), linewidth = 0.7) +
  labs(
    title = "Out-of-Sample Forecast Comparison",
    subtitle = "One-month-ahead forecasts with combined 95% prediction intervals",
    x = "Date",  y = "EV Registrations", color = "Model") +
  scale_color_manual(values = c(
    "Actual" = "black",
    "log_arima" = "blue",
    "arimax" = "red",
    "lasso" = "darkgreen",
    "drift" = "orange",
    "arima" = "purple",
    "combined" = "brown",
    "ets" = "pink",
    "naive" = "gray")) +
    theme_minimal()

interval_accuracy = combined_interval |>
  select(Date, `95%_lower`, `95%_upper`) |>
  left_join(
    test |> as_tibble() |> select(Date, Registrations),
    by = "Date"
  ) |>
  mutate(
    covered = Registrations >= `95%_lower` &
      Registrations <= `95%_upper`
  )

# Look at how well the actual data falls within 95% confidence interval
interval_accuracy_tbl = interval_accuracy |>
  summarise(
    n = n(), n_covered = sum(covered),
    n_missed = sum(!covered), coverage = mean(covered) * 100,
    avg_width = mean(`95%_upper` - `95%_lower`)) |> knitr::kable(digits = 2)

# View the missing Dates
missed_dates = interval_accuracy |>
  filter(!covered) |>
  select(Date, Registrations, `95%_lower`, `95%_upper`)

# expand on it 

# Final DM test
# Diebold-Mariano Tests

# Combine out-of-sample forecast errors
dm_data = forecast_plot |>
  left_join(
    test |> as_tibble() |> select(Date, Registrations),
    by = "Date"
  ) |>
  mutate(error = Registrations - prediction) |>
  select(Date, .model, error) |>
  pivot_wider(names_from = .model, values_from = error) |>
  arrange(Date)

# Log ARIMA vs Drift
dm_drift = forecast::dm.test(
  dm_data$log_arima, dm_data$drift,
  alternative = "two.sided", h = 1, power = 2)

# Log ARIMA vs Lasso
dm_lasso = forecast::dm.test(
  dm_data$log_arima, dm_data$lasso,
  alternative = "two.sided", h = 1, power = 2)

# Log ARIMA vs ARIMAX
dm_arimax = forecast::dm.test(
  dm_data$log_arima, dm_data$arimax,
  alternative = "two.sided", h = 1, power = 2)

# Log ARIMA vs ARIMA
dm_arima = forecast::dm.test(
  dm_data$log_arima, dm_data$arima,
  alternative = "two.sided", h = 1, power = 2)

# Lasso vs ARIMAX
dm_lasso_arimax = forecast::dm.test(
  dm_data$lasso, dm_data$arimax,
  alternative = "two.sided", h = 1, power = 2)

# Combined DM results table
dm_results = tibble(
  Comparison = c(
    "Log ARIMA vs Drift",
    "Log ARIMA vs Lasso",
    "Log ARIMA vs ARIMAX",
    "Log ARIMA vs ARIMA",
    "Lasso vs ARIMAX"
  ),
  DM = c(
    dm_drift$statistic,
    dm_lasso$statistic,
    dm_arimax$statistic,
    dm_arima$statistic,
    dm_lasso_arimax$statistic
  ),
  p_value = c(
    dm_drift$p.value,
    dm_lasso$p.value,
    dm_arimax$p.value,
    dm_arima$p.value,
    dm_lasso_arimax$p.value
  ),
  RMSE_improvement = c(
    1 - sqrt(mean(dm_data$log_arima^2)) / sqrt(mean(dm_data$drift^2)),
    1 - sqrt(mean(dm_data$log_arima^2)) / sqrt(mean(dm_data$lasso^2)),
    1 - sqrt(mean(dm_data$log_arima^2)) / sqrt(mean(dm_data$arimax^2)),
    1 - sqrt(mean(dm_data$log_arima^2)) / sqrt(mean(dm_data$arima^2)),
    1 - sqrt(mean(dm_data$lasso^2)) / sqrt(mean(dm_data$arimax^2))
  ) * 100
) |>
  mutate(Significant = if_else(p_value < 0.05, "Yes", "No"))

# Additional equal-weight forecast combinations
# ============================================================
# COMBINED FORECAST MODELS
# ============================================================

dm_data = dm_data |>
  mutate(
    combined2 = (ets + arimax) / 2,
    combined3 = (ets + lasso + arimax) / 3,
    combined4 = (ets + arima + log_arima + arimax) / 4
  )

# Forecast error correlation
error_correlation = dm_data |>
  select(ets, arima, log_arima, arimax, lasso) |>
  cor()

# Combined forecast RMSE comparison
combined_comparison = dm_data |>
  summarise(
    across(
      c(ets, arima, log_arima, arimax, lasso,
        combined, combined2, combined3, combined4),
      ~ sqrt(mean(.x^2))
    )
  ) |>
  pivot_longer(
    everything(),
    names_to = "Model",
    values_to = "RMSE"
  ) |>
  arrange(RMSE)

# Additional combined forecast accuracy
combined_extra_accuracy = dm_data |>
  left_join(
    test |> as_tibble() |> select(Date, Registrations),
    by = "Date"
  ) |>
  pivot_longer(
    cols = c(combined2, combined3, combined4),
    names_to = ".model",
    values_to = "error"
  ) |>
  group_by(.model) |>
  summarise(
    RMSE = sqrt(mean(error^2)),
    MAE = mean(abs(error)),
    MAPE = mean(abs(error / Registrations)) * 100,
    .groups = "drop"
  )

# Final accuracy table: all 13 models
final_accuracy = final_accuracy |>
  filter(!.model %in% c("combined2", "combined3", "combined4")) |>
  bind_rows(combined_extra_accuracy) |>
  arrange(RMSE)

# ============================================================
# ADDITIONAL DIEBOLD-MARIANO TESTS
# ============================================================

# Combined 4 vs Log ARIMA
dm_combined4 = forecast::dm.test(
  dm_data$combined4,
  dm_data$log_arima,
  alternative = "two.sided",
  h = 1, power = 2
)

# Log ARIMA vs Naive
dm_naive = forecast::dm.test(
  dm_data$log_arima,
  dm_data$naive,
  alternative = "two.sided",
  h = 1, power = 2
)

# Combined 4 vs Naive
dm_combined_naive = forecast::dm.test(
  dm_data$combined4,
  dm_data$naive,
  alternative = "two.sided",
  h = 1, power = 2
)

# ============================================================
# LOG ARIMA PREDICTION INTERVALS
# ============================================================

log_arima_interval = model_fc |>
  filter(.model == "log_arima") |>
  hilo(level = 95) |>
  unpack_hilo(`95%`) |>
  as_tibble()

# Plot out-of-sample forecasts
forecast_graph = ggplot() +
  geom_ribbon(
    data = log_arima_interval,
    aes(
      x = Date,
      ymin = `95%_lower`,
      ymax = `95%_upper`
    ),
    fill = "blue", alpha = 0.12
  ) +
  geom_line(
    data = test,
    aes(x = Date, y = Registrations, color = "Actual"),
    linewidth = 1
  ) +
  geom_line(
    data = forecast_plot,
    aes(x = Date, y = prediction, color = .model),
    linewidth = 0.7
  ) +
  labs(
    title = "Out-of-Sample Forecast Comparison",
    subtitle = "One-month-ahead forecasts with Log ARIMA 95% prediction intervals",
    x = "Date",
    y = "EV Registrations",
    color = "Model"
  ) +
  scale_color_manual(values = c(
    "Actual" = "black",
    "log_arima" = "blue",
    "arimax" = "red",
    "lasso" = "darkgreen",
    "drift" = "orange",
    "arima" = "purple",
    "combined" = "brown",
    "ets" = "pink",
    "naive" = "gray"
  )) +
  theme_minimal()

# ============================================================
# PREDICTION INTERVAL EVALUATION
# ============================================================

interval_accuracy = log_arima_interval |>
  select(Date, `95%_lower`, `95%_upper`) |>
  left_join(
    test |> as_tibble() |> select(Date, Registrations),
    by = "Date"
  ) |>
  mutate(
    covered = Registrations >= `95%_lower` &
      Registrations <= `95%_upper`
  )

# Empirical coverage and average interval width
interval_accuracy_tbl = interval_accuracy |>
  summarise(
    n = n(),
    n_covered = sum(covered),
    n_missed = sum(!covered),
    coverage = mean(covered) * 100,
    avg_width = mean(`95%_upper` - `95%_lower`)
  ) |>
  knitr::kable(digits = 2)

# Observations outside the prediction interval
missed_dates = interval_accuracy |>
  filter(!covered) |>
  select(Date, Registrations, `95%_lower`, `95%_upper`)

# ============================================================
# FINAL ONE-MONTH-AHEAD FORECAST
# ============================================================

# Refit Log ARIMA using the entire available sample
final_model = ev_gas |>
  model(log_arima = ARIMA(log(Registrations)))

# Final model specification
report(final_model)

# Final model residual diagnostics
final_residuals = final_model |>
  gg_tsresiduals()

# One-month-ahead forecast
final_fc = final_model |>
  forecast(h = 1)

# Final 95% prediction interval
final_interval = final_fc |>
  hilo(level = 95) |>
  unpack_hilo(`95%`) |>
  as_tibble()

# Final forecast table
final_interval |>
  select(Date, .mean, `95%_lower`, `95%_upper`) |>
  knitr::kable(digits = 0)