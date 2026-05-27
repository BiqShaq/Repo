# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


def non_parametric_bootstrap_median_se(data, n_bootstrap=10000):

    # Calculates the standard error of the median using a non-parametric bootstrap. This method makes no assumption about the data's distribution

    data_array = np.array(data)
    n_size = len(data_array)
    bootstrap_medians = np.empty(n_bootstrap)

    print(f"\nPerforming {n_bootstrap} non-parametric bootstrap resamples.")

    for i in range(n_bootstrap):
        bootstrap_sample = np.random.choice(data_array, size=n_size, replace=True)
        bootstrap_medians[i] = np.median(bootstrap_sample)

    standard_error = np.std(bootstrap_medians, ddof=1)
    print("Non-parametric calculation complete.")
    return standard_error

def parametric_bootstrap_median_se(data, n_bootstrap=10000):

    # Calculates the standard error of the median using a parametric bootstrap (data is normally distributed in this case)

    sample_mean = np.mean(data)
    sample_std = np.std(data, ddof=1)
    n_size = len(data)
    bootstrap_medians = np.empty(n_bootstrap)

    print(f"\nPerforming {n_bootstrap} parametric bootstrap resamples...")
    print(f"Assuming a Normal Distribution (mean={sample_mean:.4f}, std={sample_std:.4f})")

    for i in range(n_bootstrap):
        bootstrap_sample = np.random.normal(loc=sample_mean, scale=sample_std, size=n_size)
        bootstrap_medians[i] = np.median(bootstrap_sample)

    standard_error = np.std(bootstrap_medians, ddof=1)
    print("Parametric calculation complete.")
    return standard_error


# QQ plots


def create_custom_qq_plot(data):

    print("\n Generated Q-Q Plot:")
    n = len(data)
    sorted_data = np.sort(data)

    # Blom plotting positions using p(i) = (i - 0.375) / (n + 0.25)
    blom_positions = (np.arange(1, n + 1) - 0.375) / (n + 0.25)

    # Theoretical quantiles from the standard normal distribution
    theoretical_quantiles = stats.norm.ppf(blom_positions)

    # Scaling theoretical quantiles to match the data's ranges
    data_mean = np.mean(sorted_data)
    data_std = np.std(sorted_data, ddof=1)
    scaled_theoretical_quantiles = theoretical_quantiles * data_std + data_mean

    # Plotting style
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(sorted_data, scaled_theoretical_quantiles, c='dodgerblue', edgecolor='k', alpha=0.8, label='Data Quantiles')

    # Reference line for normally distributed data (set at 45 degrees, i.e. y=x line)
    all_values = np.concatenate([sorted_data, scaled_theoretical_quantiles])
    line_min, line_max = np.min(all_values), np.max(all_values)
    ax.plot([line_min, line_max], [line_min, line_max], 'r--', lw=2, label='Normal Reference Line (y=x)')

    ax.set_xlabel('Sample Quantiles', fontsize=12)
    ax.set_ylabel('Theoretical Quantiles', fontsize=12)
    ax.set_title('Normal Q-Q Plot', fontsize=14, fontweight='bold')
    ax.legend()
    ax.set_aspect('equal')

    plt.show()

    # Normality tests, Kolmogorov or Shapiro - based on sample size (Here 50 is chosen as the threshold based on the literature)

def perform_ks_or_shapiro(data, alpha):

    sample_size = len(data)

    print("-" * 50)
    if sample_size <= 50:
        test_name = f"Shapiro-Wilk test (n = {sample_size} <= 50)"
        statistic, p_value = stats.shapiro(data)
    else:
        test_name = f"Kolmogorov-Smirnov test (n = {sample_size} > 50)"
        data_standardized = (data - np.mean(data)) / np.std(data, ddof=1)
        statistic, p_value = stats.kstest(data_standardized, 'norm')

    is_normal = p_value >= alpha
    verdict = "Normal" if is_normal else "Not Normal"

    print(f"Normality Test 1: {test_name}")
    print(f"  - Statistic: {statistic:.4f}")
    print(f"  - P-value: {p_value:.5f}")
    print(f"  - Verdict at alpha={alpha:.2f}: Data appears {verdict}")

    return is_normal

    # Anderson Darling test to determine the fit
def perform_anderson_darling(data, alpha):

    print("-" * 50)
    print("Normality Test 2: Anderson-Darling (A-D) Test & Q-Q Plot")

    n = len(data)
    if n < 8:
        print("  - Warning: A-D test is unreliable for n < 8. Skipping test.")
        create_custom_qq_plot(data) # Still show the plot
        return None

    sorted_data = np.sort(data)
    mean, std = np.mean(sorted_data), np.std(sorted_data, ddof=1)
    standardized_data = (sorted_data - mean) / std
    cdf_values = np.clip(stats.norm.cdf(standardized_data), 1e-15, 1 - 1e-15)

    # Adjusted Anderson-Darling calculations

    i = np.arange(1, n + 1)
    s = np.sum((2 * i - 1) * (np.log(cdf_values) + np.log(1 - cdf_values[::-1])))
    ad = -n - s / n
    ad_star = ad * (1 + (0.75 / n) + (2.25 / (n**2)))

    if ad_star >= 0.6:
        p_value = np.exp(1.2937 - 5.709 * ad_star + 0.0186 * (ad_star**2))
    elif ad_star > 0.34:
        p_value = np.exp(0.9177 - 4.279 * ad_star - 1.38 * (ad_star**2))
    elif ad_star > 0.2:
        p_value = 1 - np.exp(-8.318 + 42.796 * ad_star - 59.938 * (ad_star**2))
    else:
        p_value = 1 - np.exp(-13.436 + 101.14 * ad_star - 223.73 * (ad_star**2))

    is_normal = p_value >= alpha
    verdict = "Normal" if is_normal else "Not Normal"

    print(f"  - Anderson-Darling (AD): {ad:.4f}")
    print(f"  - Adjusted A-D Statistic (AD*): {ad_star:.4f}")
    print(f"  - P-value: {p_value:.5f}")
    print(f"  - Verdict at alpha={alpha:.5f}: Data appears {verdict}")

    create_custom_qq_plot(data)

    return is_normal

  # Data input by user

def main_analysis_workflow():

    print("~Median (DRL) & Total Uncertainty Calculation Tool~")

    try:
        file_path = input("Enter the path to your Excel file: ")

        df_cols = pd.read_excel(file_path, nrows=0).columns.tolist()
        print("\nColumns found:", ", ".join(df_cols))
        column_name = input("Which column contains the data? ")

        while True:
            try:
                ci_str = input("Enter confidence interval (e.g., 0.95 is recommended): ")
                ci = float(ci_str)
                if 0 < ci < 1:
                    alpha = 1 - ci
                    break
                else: print("Please enter a value between 0 and 1.")
            except ValueError: print("Invalid input. Please enter a number (e.g., 0.95).")

        while True:
            try:
                tolerance_str = input("Enter the machine tolerance level (%) (e.g., 5 for 5%): ")
                tolerance = float(tolerance_str)
                if tolerance >= 0: break
                else: print("Please enter a non-negative value.")
            except ValueError: print("Invalid input. Please enter a numeric value.")

        df = pd.read_excel(file_path)
        data = pd.to_numeric(df[column_name], errors='coerce').dropna()

        if data.empty:
            print(f"\n Error: The column '{column_name}' is empty or has no numeric data.")
            return

        print(f"\nSuccessfully loaded {len(data)} numeric data points.")

        is_normal_ks_sw = perform_ks_or_shapiro(data, alpha)
        is_normal_ad = perform_anderson_darling(data, alpha)

        print("-" * 50)
        print("Choosing Bootstrap method:")

        se_median = 0.0
        if is_normal_ks_sw and is_normal_ad:
            print("Both normality tests passed. Using *Parametric Bootstrap*.")
            se_median = parametric_bootstrap_median_se(data)
        else:
            print("At least one normality test failed. Using *Non-Parametric Bootstrap*.")
            se_median = non_parametric_bootstrap_median_se(data)

        # Coverage factor set at k=1.96, assuming normally distributed machine tolerance
        drl_value = data.median()
        coverage_factor_k = 1.96
        systematic_uncertainty = ((tolerance / 100) * drl_value) / coverage_factor_k

        # Addition of the two (calculated) uncertainty types
        drl_uncertainty = np.sqrt(se_median**2 + systematic_uncertainty**2)

        print("\n" + "="*26 + " FINAL RESULTS " + "="*26)
        print(f"Median (DRL Value):                     {drl_value:.4f}")
        print("-" * 67)
        print(f"Uncertainty from Bootstrap resampling (Statistical Error):    {se_median:.4f} (Standard Error of the Median)")
        print(f"Uncertainty from machine tolerance:    {systematic_uncertainty:.4f}")
        print("-" * 67)
        print(f"Combined DRL Uncertainty:               {drl_uncertainty:.4f}")
        print("="*67)

    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found.")
    except KeyError:
        print(f"Error: Column '{column_name}' not found in the file.\nAvailable columns are: {df_cols}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

if __name__ == "__main__":
    main_analysis_workflow()