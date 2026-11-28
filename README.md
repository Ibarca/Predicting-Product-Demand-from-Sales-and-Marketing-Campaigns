 
# Taking Sales Forecasting Further: Black Friday Demand Planning with Prophet

In my previous projects, I explored how to build and evaluate sales forecasts using Python and Prophet. I started with [Building My First Sales Forecast in Python with Prophet](https://github.com/Ibarca/Building-My-First-Sales-Forecast-in-Python-with-Prophet/blob/7d96a4d40f1ad34093ce58e52e6a35fa6e6f112e/README.md), where I explained how Prophet uses historical trends and seasonal patterns to predict future sales. I then took it a step further with [Forecast Validation with Prophet: Backtesting Using One Train-Test Split](https://github.com/Ibarca/Forecast-Validation-with-Prophet-Backtesting-Using-One-Train-Test-Split/blob/main/README.md), focusing on how to evaluate forecast accuracy using historical data.

While these exercises helped to understand both forecasting and model evaluation, I was still relying on Prophet's built-in seasonalities without considering additional factors that could influence demand. With Black Friday approaching, I thought it would be a good opportunity to build on what I've learned and explore **how to incorporate promotional events and discount information into Prophet**, this time applying the model to a practical e-commerce demand-planning problem. Let's go!



<p align="center">
  <img src="https://raw.githubusercontent.com/Ibarca/Predicting-Product-Demand-from-Sales-and-Marketing-Campaigns/cdd54471b803b965e2f9e94b4feee944d6729975/Images/black_week_optimized.jpg"
       alt="Black Week"
       width="850">
</p>




## 1. What Am I Adding This Time?

In e-commerce, demand is not only influenced by historical trends and seasonality. Promotional activities, discounts and other commercial factors can also be associated with changes in purchasing behaviour.

In my previous projects, I relied on Prophet's historical trend and seasonality components. This time, I want to take the next step by incorporating additional information into the model, specifically **promotional events and discount percentages**, and exploring whether this helps improve demand forecasts.

<p align="center">
  <img src="https://github.com/Ibarca/Predicting-Product-Demand-from-Sales-and-Marketing-Campaigns/blob/bddf56d92f9a2fa3d48e49df9402d607894a587c/Images/Image%2008.11.26%20at%2017.01.jpeg"
       alt="Adding regressors to Prophet for demand forecasting"
       width="850">
</p>

## 2. Understanding Regressors in Prophet

Regressors are additional variables that help a forecasting model capture relationships that may not be fully explained by historical trends and seasonality. In e-commerce, these could include pricing decisions, marketing campaigns, website traffic or external factors such as weather.

### Different Types of Regressors

Depending on the information they represent, regressors can take different forms:

| Type | Description | E-commerce examples |
|---|---|---|
| **Binary** | Indicates whether a condition is present (1) or absent (0) | Black Friday, promotional events |
| **Continuous numerical** | Represents a measurable quantity | Discount percentage, product price, marketing spend, temperature |
| **Discrete numerical** | Represents countable quantities | Number of active campaigns, advertising impressions |
| **Categorical** | Represents distinct categories without a natural order | Campaign type, marketing channel |
| **Ordinal** | Represents categories with a meaningful order | Promotion intensity: low, medium, high |

In Prophet, external regressors are added using `add_regressor()`. Since Prophet works with numerical inputs, categorical variables first need to be converted into numerical values, for example using binary indicators.

### Which Regressors Am I Using?

For this project, I'll focus on two regressors:

- **Promotional events:** A binary variable that takes the value `1` when a promotional event is taking place and `0` otherwise. This allows the model to capture demand patterns associated with events such as Black Friday, whose dates change every year.
- **Discount percentage:** A numerical variable representing the discount applied to each product, ranging from `0%` to `100%`. This allows Prophet to consider historical relationships between discount levels and sales.

Both variables will be included alongside Prophet's trend and seasonality components using `add_regressor()`.


> [!NOTE]
> **More regressors don't necessarily mean better forecasts.**
>
> Adding too many variables can introduce noise and increase the risk of **overfitting**, where the model learns patterns specific to historical data that don't generalize well to future demand. Highly correlated regressors can also make it difficult to interpret their individual effects.
>
> For this reason, I'll focus on two relevant regressors and use historical backtesting to evaluate whether they actually improve forecast accuracy.


## 3. What Can Regressors Actually Tell Us?

Imagine a product that sold **100 units during Black Week with a 10% discount**. If the retailer plans to offer a **30% discount** this year, should we expect the same demand?

Not necessarily. By including promotional events and discount percentages as regressors, Prophet can consider how sales have historically varied under different promotional conditions, provided there's enough relevant data to learn from.

> [!IMPORTANT]
> **Forecasting demand is different from measuring promotional impact.**
>
> Prophet can use promotional information to forecast expected demand, but it cannot necessarily determine how much additional demand a specific discount would cause. For this project, I'll focus on **predicting demand under planned promotional conditions**, rather than measuring the causal impact of discounts.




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

For those interested in the fundamentals, I've covered them in my previous projects: [Building My First Sales Forecast in Python with Prophet](https://github.com/Ibarca/Building-My-First-Sales-Forecast-in-Python-with-Prophet/blob/7d96a4d40f1ad34093ce58e52e6a35fa6e6f112e/README.md), where I explored trends and seasonality, and [Forecast Validation with Prophet: Backtesting Using One Train-Test Split](https://github.com/Ibarca/Forecast-Validation-with-Prophet-Backtesting-Using-One-Train-Test-Split/blob/main/README.md), where I focused on evaluating forecast accuracy.

## 5. Understanding the Data

For this project, I'm working with three CSV files that provide the historical sales, product information and promotional calendar needed to build the forecast.

| Dataset | Key Columns | Purpose |
|---|---|---|
| `sales_daily.csv` | `date`, `sku`, `units_sold`, `discount_pct`, `stockout_flag` | Daily product sales, discount information and stock availability |
| `products.csv` | `sku`, product information, lifecycle dates | Identifying products with sufficient historical data |
| `marketing_calendar.csv` | Event dates, event status, promotional indicators | Historical and planned promotional periods |

The forecasting process starts with `sales_daily.csv`, which I'll combine with the marketing calendar to incorporate promotional information. In particular, I'll use **discount percentages and promotional-event indicators as external regressors** to explore whether they improve forecast accuracy.

> [!NOTE]
> **A limitation of synthetic data**
>
> Because the data is simulated, the relationships between sales, discounts and promotional events depend on the assumptions used to generate it. Any improvements in forecasting accuracy should therefore be interpreted within the context of this exercise rather than as evidence of how the model would perform with real retail data.

### Handling Stockouts

One important consideration when forecasting demand is that **recorded sales don't always reflect actual customer demand**. If a product runs out of stock, sales may drop even though customers are still interested in purchasing it. Without accounting for this, the model could interpret the lower sales as a decline in demand.

Fortunately, the dataset includes a `stockout_flag` that allows me to identify these situations. I'll exclude stockout-affected observations from model training and accuracy evaluation, while keeping the original data for historical reporting.

This approach won't recover the demand lost during stockouts, but it should help prevent the model from learning misleading patterns caused by limited product availability.


## 5. Preparing the Promotional Variables
### Preparing Promotional Variables (Regressors)

To account for promotional activity in the demand forecast, I'll prepare two external regressors:

- **`promotion_flag`**: A binary variable indicating whether a promotional event is taking place (1) or not (0).
- **`discount_pct`**: A numerical variable representing the percentage discount applied to each product.

While the promotional indicator will be derived from the `marketing_calendar.csv`, historical discount percentages are already available in the `sales_daily.csv` dataset.

For future predictions, both variables will be prepared using the planned promotional activities and discounts.

The resulting dataset will follow the structure required by Prophet:

| ds | y | promotion_flag | discount_pct |
|---|---:|---:|---:|
| 2025-11-22 | 24 | 0 | 0 |
| 2025-11-23 | 28 | 0 | 0 |
| 2025-11-24 | 65 | 1 | 15 |
| 2025-11-25 | 72 | 1 | 20 |
| 2025-11-26 | 81 | 1 | 25 |

*Illustrative example for a single SKU.*

This structure allows Prophet to learn the relationship between promotional activity, discount levels and product demand.

## 5. Building and Evaluating the Forecast

## Building and Evaluating the Forecast

Before forecasting Black Week 2026, I'll backtest three Prophet configurations across the 21 selected products, recreating the Black Week 2025 forecast using only the sales history available before the event.

| **Approach** | **Variables** |
|---|---|
| Baseline Prophet | Historical sales, trend and seasonality |
| Prophet + Events | Baseline + `promotion_flag` |
| Prophet + Events + Discounts | Baseline + `promotion_flag` + `discount_pct` |

All three approaches will use the same training cutoff and evaluation period to ensure a fair comparison.

To illustrate the implementation, the following code examples focus on a single SKU. However, the same methodology will be applied to all 21 selected products.

### 1. Baseline Prophet

I'll start with a standard Prophet model without external regressors. This will serve as a benchmark to assess whether incorporating promotional information improves forecast accuracy.

```python
model_baseline = Prophet()

model_baseline.fit(train[["ds", "y"]])

forecast_baseline = model_baseline.predict(
    test[["ds"]]
)
```

At this stage, Prophet relies exclusively on historical sales patterns, trend and seasonality, without explicit information about promotional activities.

**[Insert baseline forecast visualization]**

### 2. Prophet with Promotional Events

Next, I'll introduce `promotion_flag` as an external regressor using Prophet's `add_regressor()` method.

```python
model_events = Prophet()

model_events.add_regressor("promotion_flag")

model_events.fit(
    train[["ds", "y", "promotion_flag"]]
)

forecast_events = model_events.predict(
    test[["ds", "promotion_flag"]]
)
```

Unlike the baseline model, this configuration can learn how demand typically changes during promotional periods. However, it cannot explicitly account for differences in discount levels.

**[Insert promotional events forecast visualization]**

### 3. Prophet with Promotional Events and Discounts

Finally, I'll introduce `discount_pct` as a second external regressor.

```python
model_full = Prophet()

model_full.add_regressor("promotion_flag")
model_full.add_regressor("discount_pct")

model_full.fit(
    train[["ds", "y", "promotion_flag", "discount_pct"]]
)

forecast_full = model_full.predict(
    test[["ds", "promotion_flag", "discount_pct"]]
)
```

This configuration allows Prophet to account for both the occurrence of promotional events and the relationship between discount levels and product demand.

**[Insert promotional events and discounts forecast visualization]**

### 4. Evaluating and Comparing Results

I'll compare the forecasting performance of the three approaches using **Weighted Absolute Percentage Error (WAPE)** across all 21 products, excluding stockout-affected observations.

If only realized discounts are available for the backtest, the evaluation will be conditional on those values rather than fully replicating a historical planning exercise.

| **Approach** | **WAPE** | **Improvement vs. Baseline** |
|---|---|---|
| Baseline Prophet | TBD | — |
| Prophet + Events | TBD | TBD |
| Prophet + Events + Discounts | TBD | TBD |

**[Insert WAPE comparison chart]**

**[Insert actual vs. predicted sales comparison]**

The results will help determine whether incorporating promotional information improves predictive performance and whether the additional model complexity is justified.

### 5. Generating the Black Week 2026 Forecast

Based on the backtesting results, I'll select an appropriate model configuration, retrain it using the available historical data and generate the Black Week 2026 forecast using the relevant planned promotional information.

**[Insert Black Week 2026 forecast visualization]**

## 6. Forecasting Black Week 2026

After evaluating the models, I'll use the available sales history through October 2026 and the planned promotional information to forecast demand for Black Week 2026.

The forecast will focus on expected units sold for each product, allowing me to compare anticipated demand with historical Black Week performance.

I'll look at three main questions:

- How many units are expected to sell across the selected products?
- Which products show the largest expected demand changes compared with 2025?
- Which products deserve closer attention when preparing inventory?

**[Insert total Black Week 2026 forecast]**

**[Insert product-level forecast comparison]**

The forecasts will represent estimates based on historical patterns and the planned promotional conditions, not guaranteed sales outcomes.

## 7. Translating the Forecast into Demand Planning

The most interesting part of this exercise is understanding how the forecasts could support commercial decisions.

For example, if a product is expected to experience significantly higher demand than in the previous year, a retailer may want to review whether sufficient inventory will be available. Similarly, products with previous Black Week stockouts may deserve additional attention.

However, forecasting demand is only one part of inventory planning. To calculate actual replenishment requirements, we would also need current stock levels, incoming deliveries, supplier lead times and potentially safety-stock targets.

Since this exercise focuses on demand forecasting, I'll use the results to identify potential planning priorities rather than calculate exact purchase orders.

**[Insert product-level planning recommendations based on actual results]**

## 8. Limitations

There are several limitations worth keeping in mind when interpreting the results.

First, the dataset is synthetic, so the findings don't represent the performance of a real retailer.

Second, the model has only three historical Black Weeks from which to learn promotional effects. This makes it difficult to draw strong conclusions about the relationship between discounts and demand.

Third, excluding stockout-affected observations avoids treating constrained sales as normal demand, but it doesn't estimate the sales that were lost.

Finally, the backtest focuses on Black Week 2025. Although this is useful for understanding the model's historical performance, additional evaluation periods would be needed to assess how reliably the approach performs across different years.

## 9. Key Takeaways

*To be completed after running the analysis.*

With this project, I want to move beyond forecasting based only on trends and seasonality and explore how additional commercial information can be incorporated into Prophet.

The main learning objective is to understand how promotional events and discount information affect the forecasting process, whether they provide useful predictive information and how the resulting forecasts can support demand planning.

Ultimately, I'm interested in connecting the technical side of forecasting with the commercial decisions that retailers need to make before major promotional events.

---

*All data used in this project is synthetic. The retailer and products are fictional.*
