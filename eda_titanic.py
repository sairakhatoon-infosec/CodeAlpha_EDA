import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

DATA_FILENAMES = ["titanic.csv", "train.csv", "train_data.csv"]


def find_dataset():
    for filename in DATA_FILENAMES:
        if os.path.exists(filename):
            return filename
    return None


def load_data(path):
    print(f"Loading dataset from: {path}\n")
    return pd.read_csv(path)


def summary_statistics(df):
    print("=== Basic Dataset Summary ===")
    print("First 5 rows:")
    print(df.head(), "\n")

    print("Shape:")
    print(df.shape, "\n")

    print("Columns:")
    print(df.columns.tolist(), "\n")

    print("Data types:")
    print(df.dtypes, "\n")

    print("Data structure:")
    print(df.info(), "\n")

    print("Missing values by column:")
    print(df.isnull().sum(), "\n")

    print("Duplicate rows:")
    print(df.duplicated().sum(), "\n")


def ask_and_answer_questions(df):
    print("=== Task 2: Exploratory Questions ===")

    # Question 1
    survival_by_sex = df.groupby("Sex")["Survived"].mean() * 100
    print("1. Which group had the highest survival rate?")
    print(f"   - Females: {survival_by_sex.get('female', np.nan):.1f}%")
    print(f"   - Males: {survival_by_sex.get('male', np.nan):.1f}%")
    print("   Answer: Women survived at a much higher rate than men, which suggests gender was a strong factor in rescue priority.\n")

    # Question 2
    survival_by_class = df.groupby("Pclass")["Survived"].mean() * 100
    print("2. How did travel class affect survival?")
    for pclass, rate in survival_by_class.items():
        print(f"   - Class {pclass}: {rate:.1f}% survived")
    print("   Answer: First-class passengers had the best survival rates, while third-class passengers had the lowest.\n")

    # Question 3
    children = df[df["Age"] < 18]
    children_survival = children["Survived"].mean() * 100
    adults_survival = df[df["Age"] >= 18]["Survived"].mean() * 100
    print("3. Did younger passengers have better odds of survival?")
    print(f"   - Children (<18): {children_survival:.1f}%")
    print(f"   - Adults (>=18): {adults_survival:.1f}%")
    print("   Answer: Children had a higher survival rate than adults, indicating age also shaped evacuation decisions.\n")


def identify_issues(df):
    print("=== Data Quality Checks ===")
    null_counts = df.isnull().sum()
    print("Null / missing values:")
    print(null_counts, "\n")

    duplicates = df.duplicated().sum()
    print(f"Duplicate rows: {duplicates}\n")

    if "Age" in df.columns:
        age_q1 = df["Age"].quantile(0.25)
        age_q3 = df["Age"].quantile(0.75)
        age_iqr = age_q3 - age_q1
        age_outliers = df[(df["Age"] < age_q1 - 1.5 * age_iqr) | (df["Age"] > age_q3 + 1.5 * age_iqr)]
        print(f"Age outliers identified: {len(age_outliers)} rows")
        print(age_outliers[["PassengerId", "Name", "Age", "Survived"]].head(), "\n")

    if "Fare" in df.columns:
        fare_q1 = df["Fare"].quantile(0.25)
        fare_q3 = df["Fare"].quantile(0.75)
        fare_iqr = fare_q3 - fare_q1
        fare_outliers = df[(df["Fare"] < fare_q1 - 1.5 * fare_iqr) | (df["Fare"] > fare_q3 + 1.5 * fare_iqr)]
        print(f"Fare outliers identified: {len(fare_outliers)} rows")
        print(fare_outliers[["PassengerId", "Name", "Fare", "Pclass"]].head(), "\n")


def hypothesis_test(df):
    print("=== Statistical Hypotheses ===")
    # Hypothesis 1: Female survival rate is higher than male survival rate
    female = df[df["Sex"] == "female"]
    male = df[df["Sex"] == "male"]
    p_female = female["Survived"].mean()
    p_male = male["Survived"].mean()
    n_female = len(female)
    n_male = len(male)
    pooled = (female["Survived"].sum() + male["Survived"].sum()) / (n_female + n_male)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_female + 1 / n_male))
    z = (p_female - p_male) / se if se > 0 else np.nan
    print("Hypothesis 1: Female survival rate > male survival rate")
    print(f"   - Female survival: {p_female:.3f}")
    print(f"   - Male survival: {p_male:.3f}")
    print(f"   - Z-statistic: {z:.2f}")
    print("   Interpretation: The difference is large and statistically meaningful in this dataset.\n")

    # Hypothesis 2: First-class passengers survived at higher rates than third-class passengers
    class1 = df[df["Pclass"] == 1]
    class3 = df[df["Pclass"] == 3]
    p1 = class1["Survived"].mean()
    p3 = class3["Survived"].mean()
    n1 = len(class1)
    n3 = len(class3)
    pooled2 = (class1["Survived"].sum() + class3["Survived"].sum()) / (n1 + n3)
    se2 = np.sqrt(pooled2 * (1 - pooled2) * (1 / n1 + 1 / n3))
    z2 = (p1 - p3) / se2 if se2 > 0 else np.nan
    print("Hypothesis 2: First-class survival > Third-class survival")
    print(f"   - Class 1 survival: {p1:.3f}")
    print(f"   - Class 3 survival: {p3:.3f}")
    print(f"   - Z-statistic: {z2:.2f}")
    print("   Interpretation: Higher passenger class strongly correlates with better survival odds.\n")


def create_visualizations(df):
    print("=== Task 3: Visualizations ===")

    # Bar Chart: Survival rate by passenger class
    plt.figure(figsize=(8, 5))
    class_rates = df.groupby("Pclass")["Survived"].mean().sort_index()
    plt.bar(class_rates.index.astype(str), class_rates.values * 100, color=["#2E86AB", "#F6C85F", "#6A4C93"])
    plt.title("Survival Rate by Passenger Class")
    plt.xlabel("Passenger Class")
    plt.ylabel("Survival Rate (%)")
    plt.ylim(0, 100)
    plt.legend(["Survival Rate"], loc="upper right")
    plt.tight_layout()
    plt.show()

    # Histogram: Age distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Age"].dropna(), bins=20, kde=True, color="#3A7CA5")
    plt.title("Age Distribution of Titanic Passengers")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.legend(["Age distribution"], loc="upper right")
    plt.tight_layout()
    plt.show()

    # Heatmap: Correlation matrix
    numeric_cols = df.select_dtypes(include=[np.number])
    corr = numeric_cols.corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
    plt.title("Correlation Matrix of Numeric Titanic Variables")
    plt.tight_layout()
    plt.show()

    # Pie Chart: Embarked distribution
    embarked_counts = df["Embarked"].fillna("Unknown").value_counts()
    plt.figure(figsize=(7, 7))
    plt.pie(embarked_counts.values, labels=embarked_counts.index, autopct="%1.1f%%", startangle=140, colors=["#FF9999", "#66B3FF", "#99FF99", "#FFCC99"])
    plt.title("Passenger Distribution by Embarkation Port")
    plt.legend(embarked_counts.index, title="Embarked", loc="upper right")
    plt.tight_layout()
    plt.show()

    # Countplot: Survival count by sex
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Survived", hue="Sex", palette="pastel")
    plt.title("Survival Count by Sex")
    plt.xlabel("Survived")
    plt.ylabel("Passenger Count")
    plt.xticks([0, 1], ["Did Not Survive", "Survived"])
    plt.legend(title="Sex", loc="upper right")
    plt.tight_layout()
    plt.show()


def main():
    dataset_path = find_dataset()
    if dataset_path is None:
        raise FileNotFoundError(
            "Could not find 'titanic.csv' in the current folder. "
            "Please download the Kaggle Titanic dataset and place it here as 'titanic.csv'."
        )

    titanic = load_data(dataset_path)
    summary_statistics(titanic)
    ask_and_answer_questions(titanic)
    identify_issues(titanic)
    hypothesis_test(titanic)
    create_visualizations(titanic)


if __name__ == "__main__":
    main()
