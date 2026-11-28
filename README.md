# Taking Sales Forecasting Further: Black Week Demand Planning with Prophet

In my previous projects, I explored how to build and evaluate sales forecasts using Python and Prophet. I started with [Building My First Sales Forecast in Python with Prophet](https://github.com/Ibarca/Building-My-First-Sales-Forecast-in-Python-with-Prophet/blob/7d96a4d40f1ad34093ce58e52e6a35fa6e6f112e/README.md), where I explained how Prophet uses historical trends and seasonal patterns to predict future sales.

I then took it a step further with [Forecast Validation with Prophet: Backtesting Using One Train-Test Split](https://github.com/Ibarca/Forecast-Validation-with-Prophet-Backtesting-Using-One-Train-Test-Split/blob/main/README.md), focusing on how to evaluate forecast accuracy using historical data.

This time, I want to explore **how incorporating promotional events and discount information into Prophet can improve demand forecasts**, applying what I've learned to a practical e-commerce demand-planning exercise: Black Friday.

Let's go!

<p align="center">
  <img src="https://raw.githubusercontent.com/Ibarca/Predicting-Product-Demand-from-Sales-and-Marketing-Campaigns/cdd54471b803b965e2f9e94b4feee944d6729975/Images/black_week_optimized.jpg"
       alt="Black Week"
       width="850">
</p>

## 1. What Am I Adding This Time?

In e-commerce, historical sales patterns alone may not fully explain future demand. Promotional events, pricing decisions and discount levels can also be associated with changes in purchasing behaviour.

To incorporate this additional information into Prophet, I'll use **external regressors**, allowing the model to consider relevant commercial variables alongside its existing trend and seasonality components.

<p align="center">
  <img src="https://raw.githubusercontent.com/Ibarca/Predicting-Product-Demand-from-Sales-and-Marketing-Campaigns/bddf56d92f9a2fa3d48e49df9402d607894a587c/Images/Image%2008.11.26%20at%2017.01.jpeg"
       alt="Adding regressors to Prophet for demand forecasting"
       width="850">
</p>


## 2. Understanding Regressors in Prophet

External regressors are additional variables that allow a forecasting model to capture relationships beyond historical trends and seasonality. In e-commerce, these could include pricing decisions, marketing campaigns, website traffic or external factors such as weather.

### Different Types of Regressors

Depending on the information they represent, regressors can take different forms:

| Type | Description | E-commerce examples |
|---|---|---|
| **Binary** | Indicates whether a condition is present (1) or absent (0) | Black Friday, promotional events |
| **Continuous numerical** | Represents a measurable quantity | Discount percentage, product price, marketing spend |
| **Discrete numerical** | Represents countable quantities | Number of active campaigns, advertising impressions |
| **Categorical** | Represents categories without a natural order | Campaign type, marketing channel |
| **Ordinal** | Represents categories with a meaningful order | Promotion intensity: low, medium, high |

In Prophet, external regressors are added using `add_regressor()`. Since Prophet requires numerical inputs, categorical variables must first be encoded, for example using one-hot encoding.

> [!IMPORTANT]
> Regressor values must be available for both historical and future dates. If future values are unknown, they must be estimated or defined through planning assumptions.

### Which Regressors Am I Using?

For this project, I'll focus on two regressors:

- **`promotion_flag` (binary):** Indicates whether a promotional event is taking place. This helps the model capture demand patterns associated with events such as Black Friday, whose dates change every year.
- **`discount_pct` (continuous numerical):** Represents the percentage discount applied to each product, allowing the model to consider historical relationships between discount levels and demand.

> [!TIP]
> **Why regressors instead of Prophet's `holidays`?**
>
> Prophet also offers a built-in `holidays` argument for recurring events with changing dates. It works well for binary events, but it can't represent a varying intensity such as a discount percentage. Using regressors for both variables keeps the three model configurations directly comparable.

> [!NOTE]
> **More regressors don't necessarily mean better forecasts.**
>
> Adding too many variables can introduce noise and increase the risk of overfitting. Highly correlated regressors can also make their individual effects difficult to interpret.
>
> For this reason, I'll focus on two commercially relevant variables and use historical backtesting to evaluate their predictive value.


## 3. What Can Regressors Actually Tell Us?

Imagine a product that sold **100 units during Black Week with a 10% discount**. If the retailer plans to offer a **30% discount** this year, should we expect the same demand?

Not necessarily. By incorporating promotional events and discount percentages as regressors, Prophet can learn how sales have historically varied under different promotional conditions and use these relationships to forecast future demand.

> [!IMPORTANT]
> **Forecasting demand is different from measuring promotional impact.**
>
> Prophet can forecast expected demand under different promotional conditions, but it cannot establish how much additional demand a specific discount would cause.
>
> For this project, I'll focus on **predicting demand under planned promotional conditions**, rather than measuring the causal impact of discounts.



## 4. Project Objective

For this exercise, I'll use synthetic sales data from a fictional consumer-electronics retailer to forecast product-level demand for **Black Week 2026 (23–30 November)**.

Building on my previous Prophet projects, I want to explore whether incorporating **promotional events and planned discounts** can improve forecast accuracy compared with relying on historical sales patterns alone.

To evaluate this, I'll backtest three approaches against Black Week 2025:

- **Baseline Prophet:** Historical sales, trend and seasonality.
- **Prophet + Promotional Events:** Adding a binary indicator for promotional periods.
- **Prophet + Promotional Events + Discounts:** Incorporating discount percentages as an additional regressor.

I'll then use the available historical data and planned promotional conditions to generate the final Black Week 2026 demand forecast.

<p align="center">
  <img src="https://raw.githubusercontent.com/Ibarca/Predicting-Product-Demand-from-Sales-and-Marketing-Campaigns/d89c61faa656c4171a18c5aff73c1e7283deb403/Images/Image%2008.11.26%20at%2022.49.jpeg"
       alt="Illustrative Black Week historical sales and demand forecast (2023–2026)"
       title="Black Week: Historical Sales and Forecast"
       width="850">
</p>

<p align="center">
  <em>Figure 1. Conceptual illustration of Black Week sales history and the 2026 forecast. Values are illustrative, not actual model results.</em>
</p>

The focus of this project is on **incorporating promotional information into Prophet and evaluating its predictive value**, rather than revisiting forecasting fundamentals or extending the analysis into inventory planning.


## 5. Understanding the Data

For this project, I'll use a synthetic dataset representing the historical sales and promotional activities of a fictional consumer electronics retailer.

The dataset covers daily sales from January 2023 to October 2026 and includes a product assortment of 40 SKUs.

The data is organised into three CSV files, each serving a different purpose in the forecasting process.
| Dataset | Purpose |
|---|---|
| `sales_daily.csv` | Historical daily sales, discount percentages and stockout indicators at SKU level. |
| `products.csv` | Product catalogue, product characteristics and lifecycle information. |
| `marketing_calendar.csv` | Historical and planned promotional events. |

Together, these datasets provide the historical sales and commercial information needed to prepare the forecasting models.

> [!NOTE]
> Although the data is synthetic, it is designed to simulate realistic e-commerce demand patterns, including seasonality, promotional activity and stockouts.


## 6. Data Preparation

Before building the forecasting models, I'll select the relevant products, account for stockouts and prepare the promotional variables required by Prophet.

### 6.1. Selecting Relevant Products

Not all 40 products are suitable for this forecasting exercise. To ensure sufficient historical data for learning promotional demand patterns, I'll focus on products that:

- Have sales history covering Black Week 2023, 2024 and 2025.
- Remain active in 2026.

Based on these criteria, 21 products have been selected for the forecasting exercise.

### 6.2. Handling Stockouts

**Recorded sales don't always reflect actual customer demand.** During stockouts, sales may drop despite continued demand, leading the model to learn misleading patterns.

Since Prophet can handle missing observations, I'll set `y` to missing (`NaN`) on days where `stockout_flag = 1`. These days are excluded from model training and accuracy evaluation, while the original data is retained for historical reporting.

The regressor values on those days remain populated, since Prophet requires complete regressor values for every date.

This approach won't recover lost demand and may still underestimate demand during periods with frequent stockouts, but it helps prevent the model from learning artificially low sales patterns.

### 6.3. Preparing Promotional Variables (Regressors)

To incorporate promotional information into the forecasting models, I'll prepare the two regressors introduced earlier:

- **`promotion_flag`**: Derived from `marketing_calendar.csv`.
- **`discount_pct`**: Historical discount percentages available in `sales_daily.csv`.

Since Prophet requires regressor values for both historical and future dates, I'll use planned promotional activities and discounts when generating future forecasts.

The resulting training dataset will follow the structure required by Prophet, where `ds` represents the date and `y` the daily units sold.

| ds | y | promotion_flag | discount_pct |
|---|---:|---:|---:|
| 2025-11-22 | 24 | 0 | 0 |
| 2025-11-23 | 28 | 0 | 0 |
| 2025-11-24 | 65 | 1 | 15 |
| 2025-11-25 | 72 | 1 | 20 |
| 2025-11-26 | 81 | 1 | 25 |

*Illustrative example for a single SKU, with discounts expressed in percentage points.*

This structure allows Prophet to learn how promotional activity and discount levels are associated with changes in product demand.

> [!NOTE]
> **Checking the overlap between regressors.**
>
> Discounts are mostly applied during promotional events, so the two regressors are likely to be correlated. Historically, discounts ranged from [X]% to [Y]%. Strong overlap makes their individual effects harder to separate, which is one more reason to judge them by forecast accuracy rather than by their coefficients.


## 7. Building and Evaluating the Forecast

Before forecasting Black Week 2026, I'll backtest three Prophet configurations across the 21 selected products.

To simulate a realistic forecasting exercise, I'll use the sales history available up to the end of October 2025 to predict demand during Black Week 2025.

| Period | Dates |
|---|---|
| Training period | 1 January 2023 – 31 October 2025 |
| Evaluation period | 24 November – 1 December 2025 |

The gap between the two periods is intentional: in practice, Black Week demand plans are prepared weeks in advance, so the models forecast 3–4 weeks ahead rather than starting the day after training ends.

All three approaches will use the same training data and evaluation period to ensure a fair comparison.

| Approach | Variables |
|---|---|
| Baseline Prophet | Historical sales, trend and seasonality |
| Prophet + Events | Baseline + `promotion_flag` |
| Prophet + Events + Discounts | Baseline + `promotion_flag` + `discount_pct` |

The following code examples illustrate the implementation for a single SKU. The same methodology will be applied to all 21 selected products.

### 7.1. Baseline Prophet

I'll start with a standard Prophet model without external regressors, which will serve as the benchmark for evaluating the additional variables.

```python
model_baseline = Prophet()

model_baseline.fit(train[["ds", "y"]])

forecast_baseline = model_baseline.predict(
    test[["ds"]]
)
```

**[Insert baseline forecast visualization and observations]**

### 7.2. Prophet with Promotional Events

Next, I'll introduce `promotion_flag` as an external regressor using Prophet's `add_regressor()` method.

By default, Prophet treats regressors as additive, meaning a promotion adds the same number of units regardless of a product's usual demand. Since promotional uplift typically scales with baseline sales, I'll use `mode="multiplicative"`, so the effect is expressed as a percentage increase instead.

```python
model_events = Prophet()

model_events.add_regressor("promotion_flag", mode="multiplicative")

model_events.fit(
    train[["ds", "y", "promotion_flag"]]
)

forecast_events = model_events.predict(
    test[["ds", "promotion_flag"]]
)
```

This configuration allows Prophet to account for recurring promotional events without explicitly considering discount levels.

**[Insert promotional events forecast visualization and observations]**

### 7.3. Prophet with Promotional Events and Discounts

Finally, I'll introduce `discount_pct` as a second external regressor, allowing the model to account for differences in discount levels.

```python
model_full = Prophet()

model_full.add_regressor("promotion_flag", mode="multiplicative")
model_full.add_regressor("discount_pct", mode="multiplicative")

model_full.fit(
    train[["ds", "y", "promotion_flag", "discount_pct"]]
)

forecast_full = model_full.predict(
    test[["ds", "promotion_flag", "discount_pct"]]
)
```

**[Insert promotional events and discounts forecast visualization and observations]**

### 7.4. Evaluating and Comparing Results

I'll compare the performance of the three approaches using **Weighted Absolute Percentage Error (WAPE)**, calculated across all eligible SKU-day observations and excluding stockout-affected days:

$$
\text{WAPE} = \frac{\sum |\text{actual} - \text{forecast}|}{\sum \text{actual}}
$$

Unlike MAPE, WAPE weights errors by sales volume, so high-selling products have a greater influence on the result and low-volume days don't inflate the error.

The backtest uses the discounts actually applied during Black Week 2025. This means the results show how well each model performs when the discount plan is known in advance, which is realistic for planned campaigns but may overstate accuracy if discounts change at short notice.

| Approach | WAPE | Relative Improvement vs. Baseline |
|---|---:|---:|
| Baseline Prophet | TBD | — |
| Prophet + Events | TBD | TBD |
| Prophet + Events + Discounts | TBD | TBD |

**[Insert overall WAPE comparison chart]**

**[Insert WAPE comparison by SKU]**

**[Insert actual vs. predicted sales comparison]**

The results will help determine whether the additional regressors improve predictive performance and whether the increased model complexity is justified.


### 7.5. Generating the Black Week 2026 Forecast

Based on the backtesting results, I'll select an appropriate model configuration and retrain it using the historical data available up to 31 October 2026.

I'll then generate the demand forecast for Black Week 2026 (23–30 November), using the planned promotional events and discounts.

The final forecast will help answer the following commercial questions:

- How many units are expected to sell across the selected products?
- Which products are expected to experience the highest demand?
- Which products show the largest expected demand changes compared with Black Week 2025?

Alongside the point forecast, I'll report Prophet's uncertainty interval (`yhat_lower` and `yhat_upper`), which gives a realistic range for planning rather than a single number.

**[Insert Black Week 2026 forecast visualization]**

**[Insert product-level demand forecast summary]**

The forecasts represent estimates based on historical patterns and the planned promotional conditions, not guaranteed sales outcomes.


## 8. Key Findings and Business Implications

### Key Findings

**[To be completed after evaluating the forecasting results]**

### Business Implications

**[To be completed based on the Black Week 2026 forecast and its implications for commercial planning]**


## 9. Limitations and Future Improvements

While this project demonstrates how promotional information can be incorporated into demand forecasting, several limitations should be considered:

- **Synthetic data:** The results may not fully reflect the complexity of real-world customer behaviour.
- **Limited promotional history:** Only a few historical Black Week periods are available for learning promotional demand patterns.
- **Stockouts:** Excluding affected observations does not recover lost demand.
- **Promotional assumptions:** Forecast accuracy depends partly on the reliability of future promotional plans and discount information.
- **Model validation:** A single historical backtest provides limited evidence of model performance across different periods.

Future improvements could include additional backtesting periods, alternative forecasting models and scenario-based forecasting under different promotional conditions.
