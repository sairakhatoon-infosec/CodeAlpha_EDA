import os  # import os for file path operations and dataset existence checks
import sys  # import sys for graceful program exit on missing files
import pandas as pd  # import pandas for data loading and manipulation
import numpy as np  # import numpy for numeric calculations and hypothesis testing
import matplotlib.pyplot as plt  # import matplotlib.pyplot for plotting and saving figures
import seaborn as sns  # import seaborn for statistical visualizations and styling

# Section 1: Imports and Data Loading
sns.set_theme(style="whitegrid")  # set the global plotting style for seaborn and matplotlib
DATA_FILENAMES = ["titanic.csv", "train.csv"]  # expected dataset filenames in the current folder
ADDITIONAL_FILES = ["test.csv", "gender_submission.csv"]  # additional Kaggle Titanic files


def get_dataset_path():  # function to locate the Titanic CSV file
    """Return the dataset path if a supported Titanic dataset file exists, otherwise None."""
    for filename in DATA_FILENAMES:  # search for the preferred dataset filenames in order
        if os.path.exists(filename):  # check whether the file exists in the current directory
            return filename  # return the first matching filename
    return None  # return None if no supported file is present


def get_additional_files():  # function to collect any supporting Kaggle Titanic files
    """Return a list of additional Titanic CSV files found in the current folder."""
    return [filename for filename in ADDITIONAL_FILES if os.path.exists(filename)]  # return present additional files


def load_titanic_data(path):  # function to load the dataset into a pandas DataFrame
    """Load Titanic dataset from a CSV file and return a DataFrame."""
    return pd.read_csv(path)  # read the CSV file into pandas and return the DataFrame


def print_dataset_intro(df):  # function to print dataset overview information
    """Print the first rows, shape, columns, and data types of the dataset."""
    print("=== Section 1: Imports and Data Loading ===")  # header for the loading section
    print("Dataset loaded successfully. Displaying initial overview...\n")  # user-friendly message
    print("First 5 rows:")  # label for the row preview
    print(df.head(), "\n")  # print first 5 rows of the dataset
    print("Shape of dataset:")  # label for shape output
    print(df.shape, "\n")  # print number of rows and columns
    print("Columns in dataset:")  # label for column list
    print(df.columns.tolist(), "\n")  # print the list of column names
    print("Data types for each column:")  # label for data type output
    print(df.dtypes, "\n")  # print data types of all columns


# Section 2: Data Cleaning and Issues Detection

def inspect_data_quality(df):  # function to inspect nulls, duplicates, and simple anomalies
    """Inspect the Titanic dataset for missing values, duplicates, and outliers."""
    print("=== Section 2: Data Cleaning and Issues Detection ===")  # section header for data cleaning
    print("Checking for missing values and duplicates...\n")  # explanatory message

    null_summary = df.isnull().sum()  # count missing values for every column
    print("Missing values by column:")  # label for null summary
    print(null_summary, "\n")  # print missing value counts

    duplicate_count = df.duplicated().sum()  # count duplicate rows in the dataset
    print(f"Duplicate rows found: {duplicate_count}\n")  # print duplicate row count

    if "Age" in df.columns:  # only compute age outliers when Age exists in the dataset
        age_q1 = df["Age"].quantile(0.25)  # calculate first quartile for Age
        age_q3 = df["Age"].quantile(0.75)  # calculate third quartile for Age
        age_iqr = age_q3 - age_q1  # calculate the interquartile range for Age
        age_outliers = df[(df["Age"] < age_q1 - 1.5 * age_iqr) | (df["Age"] > age_q3 + 1.5 * age_iqr)]  # identify outliers
        print(f"Age outliers identified: {len(age_outliers)}")  # report number of age outliers
        print(age_outliers[["PassengerId", "Name", "Age", "Survived"]].head(), "\n")  # show a sample of age outliers

    if "Fare" in df.columns:  # only compute fare outliers when Fare exists in the dataset
        fare_q1 = df["Fare"].quantile(0.25)  # calculate first quartile for Fare
        fare_q3 = df["Fare"].quantile(0.75)  # calculate third quartile for Fare
        fare_iqr = fare_q3 - fare_q1  # calculate the interquartile range for Fare
        fare_outliers = df[(df["Fare"] < fare_q1 - 1.5 * fare_iqr) | (df["Fare"] > fare_q3 + 1.5 * fare_iqr)]  # identify fare outliers
        print(f"Fare outliers identified: {len(fare_outliers)}")  # report number of fare outliers
        print(fare_outliers[["PassengerId", "Name", "Fare", "Pclass"]].head(), "\n")  # show a sample of fare outliers


# Section 3: EDA - Questions, Trends, Hypotheses

def ask_and_answer_questions(df):  # function to ask and answer exploratory questions
    """Ask and answer three meaningful EDA questions about the Titanic dataset."""
    print("=== Section 3: EDA - Questions, Trends, Hypotheses ===")  # section header for EDA narratives
    print("Answering three key questions about survival, class, and age...\n")  # context message

    survival_by_sex = df.groupby("Sex")["Survived"].mean() * 100  # compute survival percentage by sex
    print("Question 1: Which gender had the highest survival rate?")  # question prompt
    print(f"   - Female survival rate: {survival_by_sex.get('female', np.nan):.1f}%")  # print female survival rate
    print(f"   - Male survival rate: {survival_by_sex.get('male', np.nan):.1f}%")  # print male survival rate
    print("   Answer: Females had a clearly higher survival rate, indicating gender likely influenced rescue priorities.\n")  # answer interpretation

    survival_by_class = df.groupby("Pclass")["Survived"].mean() * 100  # compute survival percentage by passenger class
    print("Question 2: How did passenger class affect survival?")  # question prompt
    for pclass, rate in survival_by_class.items():  # loop through each passenger class
        print(f"   - Class {pclass}: {rate:.1f}% survived")  # print class survival rate
    print("   Answer: First-class passengers had the highest chance of survival, while third-class passengers had the lowest.\n")  # answer interpretation

    if "Age" in df.columns:  # perform age-based question if Age is present
        child_survival = df[df["Age"] < 18]["Survived"].mean() * 100  # survival percentage for children
        adult_survival = df[df["Age"] >= 18]["Survived"].mean() * 100  # survival percentage for adults
        print("Question 3: Did children survive at higher rates than adults?")  # question prompt
        print(f"   - Children (<18): {child_survival:.1f}%")  # print child survival rate
        print(f"   - Adults (>=18): {adult_survival:.1f}%")  # print adult survival rate
        print("   Answer: Children survived at a higher rate than adults, suggesting age affected evacuation decisions.\n")  # answer interpretation
    else:  # fallback when the Age column is missing
        print("Question 3: Age column unavailable, skipping age-based question.\n")  # fallback message


def perform_hypothesis_tests(df):  # function to test two statistical hypotheses
    """Run simple hypothesis tests for survival by gender and class."""
    print("=== Section 3: Hypotheses and Trend Testing ===")  # header for hypothesis testing
    print("Testing whether gender and class differences are statistically meaningful...\n")  # context message

    female_survival = df[df["Sex"] == "female"]["Survived"]  # survival values for female passengers
    male_survival = df[df["Sex"] == "male"]["Survived"]  # survival values for male passengers
    p_female = female_survival.mean()  # average survival probability for females
    p_male = male_survival.mean()  # average survival probability for males
    n_female = len(female_survival)  # number of female passengers
    n_male = len(male_survival)  # number of male passengers
    pooled_prob = (female_survival.sum() + male_survival.sum()) / (n_female + n_male)  # pooled survival probability
    se_gender = np.sqrt(pooled_prob * (1 - pooled_prob) * (1 / n_female + 1 / n_male))  # standard error for the gender proportion difference
    z_gender = (p_female - p_male) / se_gender if se_gender > 0 else np.nan  # z-score for gender survival difference
    print("Hypothesis 1: Female survival rate is higher than male survival rate")  # hypothesis statement
    print(f"   - Female survival probability: {p_female:.3f}")  # display female survival probability
    print(f"   - Male survival probability: {p_male:.3f}")  # display male survival probability
    print(f"   - Z-statistic: {z_gender:.2f}")  # display z-test result
    print("   Interpretation: The gender survival gap is large and likely statistically significant in this dataset.\n")  # interpretation

    class1_survival = df[df["Pclass"] == 1]["Survived"]  # survival values for first-class passengers
    class3_survival = df[df["Pclass"] == 3]["Survived"]  # survival values for third-class passengers
    p1 = class1_survival.mean()  # average survival probability for first-class
    p3 = class3_survival.mean()  # average survival probability for third-class
    n1 = len(class1_survival)  # number of first-class passengers
    n3 = len(class3_survival)  # number of third-class passengers
    pooled_class = (class1_survival.sum() + class3_survival.sum()) / (n1 + n3)  # pooled survival probability for class comparison
    se_class = np.sqrt(pooled_class * (1 - pooled_class) * (1 / n1 + 1 / n3))  # standard error for class proportion difference
    z_class = (p1 - p3) / se_class if se_class > 0 else np.nan  # z-score for class survival difference
    print("Hypothesis 2: First-class survival rate is higher than third-class survival rate")  # hypothesis statement
    print(f"   - Class 1 survival probability: {p1:.3f}")  # display first-class survival probability
    print(f"   - Class 3 survival probability: {p3:.3f}")  # display third-class survival probability
    print(f"   - Z-statistic: {z_class:.2f}")  # display z-test result
    print("   Interpretation: The class survival gap is clear and supports the hypothesis of higher survival for wealthier passengers.\n")  # interpretation


# Section 4: Data Visualization - Charts and Insights

def save_figure(fig, filename):  # helper function to save figures as PNG files
    """Save the current figure as a PNG and close it to prevent overlap."""
    fig.savefig(filename, dpi=200, bbox_inches="tight")  # save the figure with high resolution
    plt.close(fig)  # close the figure to free memory and avoid duplicate plotting
    print(f"Saved chart: {filename}")  # confirm the saved file in the console


def create_bar_chart(df):  # function to create a bar chart for survival by class
    """Create and save a bar chart showing survival rate by passenger class."""
    fig, ax = plt.subplots(figsize=(8, 5))  # create a new figure and axes for plotting
    survival_rates = df.groupby("Pclass")["Survived"].mean().sort_index()  # calculate survival rate for each class
    ax.bar(survival_rates.index.astype(str), survival_rates.values * 100, color=["#2E86AB", "#F6C85F", "#6A4C93"])  # plot the bar chart
    ax.set_title("Survival Rate by Passenger Class")  # set the chart title
    ax.set_xlabel("Passenger Class")  # set the x-axis label
    ax.set_ylabel("Survival Rate (%)")  # set the y-axis label
    ax.set_ylim(0, 100)  # set the y-axis limits from 0 to 100 percent
    ax.legend(["Survival Rate"], loc="upper right")  # add a legend for the single series
    save_figure(fig, "survival_by_class.png")  # save the chart as a PNG file


def create_histogram(df):  # function to create a histogram for age distribution
    """Create and save a histogram displaying the age distribution of passengers."""
    fig, ax = plt.subplots(figsize=(8, 5))  # create figure and axes for the histogram
    ages = df["Age"].dropna()  # remove missing Age values before plotting
    sns.histplot(ages, bins=20, kde=True, color="#3A7CA5", ax=ax)  # plot the age histogram with density curve
    ax.set_title("Age Distribution of Titanic Passengers")  # set the chart title
    ax.set_xlabel("Age")  # set the x-axis label
    ax.set_ylabel("Count")  # set the y-axis label
    ax.legend(["Age distribution"], loc="upper right")  # add legend to describe the histogram series
    save_figure(fig, "age_distribution_histogram.png")  # save the histogram as a PNG file


def create_heatmap(df):  # function to create a heatmap for numeric correlations
    """Create and save a heatmap of the numeric correlation matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))  # create a larger figure for readability
    numeric_df = df.select_dtypes(include=[np.number])  # select only numeric columns for correlation
    corr_matrix = numeric_df.corr()  # compute pairwise correlations for numeric features
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1, ax=ax)  # plot the heatmap with annotations
    ax.set_title("Correlation Matrix of Numeric Titanic Variables")  # set the heatmap title
    save_figure(fig, "correlation_heatmap.png")  # save the heatmap as a PNG file


def create_pie_chart(df):  # function to create a pie chart for embarkation distribution
    """Create and save a pie chart showing the distribution of embarkation ports."""
    fig, ax = plt.subplots(figsize=(7, 7))  # create a square figure for the pie chart
    embarked_counts = df["Embarked"].fillna("Unknown").value_counts()  # count passengers by embarkation port
    ax.pie(embarked_counts.values, labels=embarked_counts.index, autopct="%1.1f%%", startangle=140, colors=["#FF9999", "#66B3FF", "#99FF99", "#FFCC99"])  # plot the pie chart
    ax.set_title("Passenger Distribution by Embarkation Port")  # set the pie chart title
    ax.legend(title="Embarked", loc="upper right")  # add a legend for the selected ports
    save_figure(fig, "embarkation_distribution_pie.png")  # save the pie chart as a PNG file


def create_countplot(df):  # function to create a countplot for survival by sex
    """Create and save a countplot displaying survival counts by sex."""
    fig, ax = plt.subplots(figsize=(8, 5))  # create a figure and axes for the countplot
    sns.countplot(data=df, x="Survived", hue="Sex", palette="pastel", ax=ax)  # plot counts by survival and sex
    ax.set_title("Survival Count by Sex")  # set the countplot title
    ax.set_xlabel("Survived")  # set the x-axis label
    ax.set_ylabel("Passenger Count")  # set the y-axis label
    ax.set_xticks([0, 1])  # set x-axis tick positions for survival categories
    ax.set_xticklabels(["Did Not Survive", "Survived"])  # label the survival categories
    ax.legend(title="Sex", loc="upper right")  # add legend for the sex categories
    save_figure(fig, "survival_count_by_sex.png")  # save the countplot as a PNG file


# Section 5: Final Summary and Conclusions

def print_conclusions():  # function to print the final summary and conclusions
    """Print a concise, compelling data story summary to the console."""
    print("=== Section 5: Final Summary and Conclusions ===")  # final section header
    print("The Titanic data story shows clear survival patterns by gender, class, and age.")  # summary statement
    print("Women and first-class passengers had notably higher survival rates.")  # insight statement
    print("Missing values appear primarily in Age and Cabin, which should be addressed for deeper modeling.")  # data quality insight
    print("Visual outputs have been saved as PNG files in the current folder.")  # confirmation of saved visuals
    print("This polished analysis is complete and ready for presentation.\n")  # closing message


def main():  # main function that orchestrates the complete analysis workflow
    """Run the full Titanic EDA and visualization workflow top to bottom."""
    dataset_path = get_dataset_path()  # locate the Titanic dataset file
    if dataset_path is None:  # handle missing dataset gracefully
        print("ERROR: Could not find 'titanic.csv' or 'train.csv' in the current directory.")  # error explanation for the user
        print("Please place the Titanic training data in this folder as 'train.csv' or 'titanic.csv'.")  # instructions to resolve the issue
        sys.exit(1)  # exit with a non-zero status to indicate the dataset is missing

    additional_files = get_additional_files()  # find any supporting Titanic dataset files
    print(f"Using primary dataset: {dataset_path}")  # show which file is being used
    if additional_files:  # when extra Kaggle files are found
        print(f"Additional CSV files detected: {', '.join(additional_files)}")  # list the extra files
        print("These files are available for submission or extended analysis.")  # explain why they are listed
    print()  # blank line for readability

    titanic_df = load_titanic_data(dataset_path)  # load the dataset into a DataFrame
    print_dataset_intro(titanic_df)  # print initial dataset preview and metadata
    inspect_data_quality(titanic_df)  # inspect data quality issues and outliers
    ask_and_answer_questions(titanic_df)  # answer key EDA questions with insights
    perform_hypothesis_tests(titanic_df)  # run hypothesis tests for gender and class
    create_bar_chart(titanic_df)  # create and save the bar chart
    create_histogram(titanic_df)  # create and save the histogram
    create_heatmap(titanic_df)  # create and save the heatmap
    create_pie_chart(titanic_df)  # create and save the pie chart
    create_countplot(titanic_df)  # create and save the countplot
    print_conclusions()  # print the final summary and conclusions


if __name__ == "__main__":  # execute main only when the script is run directly
    main()  # invoke the main workflow function
