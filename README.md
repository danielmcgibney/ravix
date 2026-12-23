# Ravix

Ravix is a Python package for regression analysis and data visualization. It provides tools for model fitting, prediction, and various types of plots to help visualize your data.

## Features

- Model fitting and prediction with convenient formula notation
- Streamlined code for plotting (boxplot, histogram, scatter plot, etc.)
- Regression analysis diagnostic tools
- Hypothesis tests and confidence intervals for means and proportions, one-way ANOVA, and chi-square tests
- Odds ratios, classification results, and ROC curves for logistic regression
- Integration with popular libraries like `pandas` and `statsmodels`

## Installation

You can install the package using `pip`:

```sh
pip install ravix
```

## Usage

Here are some examples of how to use the key functions in the package.

### Importing the Package

To use the functions provided by the package, import it as follows:

```python
import ravix
```

### Getting Data

There are multiple datasets available from Ravix and are easily attained using the `get_data` function.  The datasets currently available can be found using the following:

```python
import ravix
ravix.get_data()
```

See [Applied Linear Regression for Business Analytics with Python](https://www.businessregression.com) for details regarding these datasets.  Sample import example:

```python
import ravix

# Load data from ravix
df = ravix.get_data("betas.csv")

# Format the data (for later)
df.drop(columns = df.columns[0], inplace=True)
```

### Model Fitting and Prediction

Ravix formula supports formula functionality similar to R. Fit a model with a formula:

```python
# Fit model with formula 
model = ravix.ols("SPY ~ .", df)
```

Summary types are specified using the `out` argument.  Different summaries are available including:

* simple (default)
* statsmodels 
* R
* ANOVA
* coefficients (coef)
* odds ratios (odds), for logistic models

```python
# Generate a model summary
model.summary()
```

Rows with a missing value in any variable used in the formula are dropped, and the number dropped is printed.

### Making Predictions

A Statsmodels object is created by default.  From this object, the predict function can be used. Since `df` is the dataframe used to fit the model, the following lines produce the same result.

```python
# Make predictions
ravix.predict(model, df)

# Produce fitted values
ravix.predict(model)
```

### Logistic Regression

```python
churn = ravix.get_data("salary_churn.csv")
model = ravix.logistic("Churn ~ Salary", data=churn)

model.summary(out="odds")    # Odds ratios
ravix.confusion(model)       # Confusion matrix, accuracy, sensitivity, and specificity
ravix.roc(model)             # ROC curve and AUC
ravix.plot(model)            # Binned residual plot
```

Use `ravix.compare(reduced, full)` for a likelihood-ratio test of two nested logistic models.

### General Plotting

Plotting code is streamlined and built on top of Seaborn and MatPlotLib. Samples provided below.

```python
# Generate a boxplot
ravix.boxplot("SPY ~ .", df)

# Generate a histogram
ravix.hist(df.SPY)

# Multiple histograms
ravix.hist(df)

# Scatter plot
ravix.plot("MSFT ~ SPY", data = df)

# Multiple Scatter plots
ravix.plot(df)

# Correlation Plot
ravix.plot_cor(df)
```

### Hypothesis Tests and Confidence Intervals

Tests and confidence intervals are available for means and proportions, with one sample, two samples, or paired data (means only).

| | Test | Confidence interval |
|---|---|---|
| Mean, unknown population standard deviation | `t_test` | `t_ci` |
| Mean, known population standard deviation | `z_test` | `z_ci` |
| Proportion | `prop_test` | `prop_ci` |
| Counts in categories | `chisq_test` | |
| Means of two or more groups | `anova_test` | `tukey`, for each pair |

```python
toys = ravix.get_data("marketing_toys.csv")

# One-sample t-test and confidence interval
ravix.t_test(toys.Sales, mu=690)
ravix.t_ci(toys.Sales)

# Two-sample t-test (Welch) with a formula
ravix.t_test("Sales ~ Toy", data=toys)

# Summary statistics in place of data
ravix.t_test(mu=50, xbar=52, s=8, n=30)
ravix.z_test(mu=50, xbar=52, sigma=8, n=30)
ravix.t_test(xbar=[52, 48], s=[8, 12], n=[30, 22])

# One proportion: 58 successes in 100 trials
ravix.prop_test(58, 100, p=0.5)
ravix.prop_ci(58, 100)                     # Wilson interval
ravix.prop_ci(58, 100, method="simple")    # Textbook formula

# Two proportions
ravix.prop_test([58, 45], [100, 100])

# Chi-square tests of independence and goodness-of-fit
ravix.chisq_test([[30, 20], [25, 45]])
ravix.chisq_test([45, 32, 23], p=[0.40, 0.35, 0.25])

# One-way ANOVA (Welch) and pairwise comparisons (Games-Howell)
strategies = ravix.get_data("marketing_strategies.csv")
ravix.anova_test("Revenue ~ Strategy", data=strategies)
ravix.tukey("Revenue ~ Strategy", data=strategies)
```

Results are printed by default. Use `return_dict=True` to return them as a dictionary instead.

## Contributing

We welcome contributions to Ravix! If you find a bug or have a feature request, please open an issue on [GitHub](https://github.com/danielmcgibney/ravix). You can also contribute by:

1. Forking the repository
2. Creating a new branch (`git checkout -b feature-branch`)
3. Committing your changes (`git commit -am 'Add some feature'`)
4. Pushing to the branch (`git push origin feature-branch`)
5. Creating a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

We would like to thank all contributors and users of Ravix for their support and feedback.