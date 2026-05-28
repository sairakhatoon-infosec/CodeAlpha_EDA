# Titanic EDA and Data Visualization
## CodeAlpha Data Analytics Internship

## 📌 Tasks Completed
- ✅ Task 2: Exploratory Data Analysis (EDA)
- ✅ Task 3: Data Visualization

## 📊 Dataset
- Source: Kaggle Titanic Dataset (train.csv)
- Records: 891 passengers, 12 columns
- Columns: PassengerId, Survived, Pclass, Name, Sex, 
  Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

## 🔍 Data Quality Findings
- Missing values: Age (177), Cabin (687), Embarked (2)
- Duplicate rows: 0
- Age outliers detected: 11 passengers
- Fare outliers detected: 116 passengers

## 📈 Key EDA Findings

### Question 1: Which gender had highest survival rate?
- Female survival rate: 74.2%
- Male survival rate: 18.9%
- Females had a clearly higher survival rate

### Question 2: How did passenger class affect survival?
- Class 1: 63.0% survived
- Class 2: 47.3% survived
- Class 3: 24.2% survived
- First class passengers had the best survival chances

### Question 3: Did children survive more than adults?
- Children (under 18): 54.0%
- Adults (18 and above): 38.1%
- Children survived at a higher rate than adults

## 📊 Statistical Hypothesis Testing

### Hypothesis 1: Female survival > Male survival
- Z-statistic: 16.22
- Result: Gender survival gap is statistically significant

### Hypothesis 2: Class 1 survival > Class 3 survival
- Z-statistic: 9.88
- Result: Class survival gap is statistically significant

## 📉 Charts Generated
| Chart | Description |
|-------|-------------|
| survival_by_class.png | Bar chart of survival rate by passenger class |
| age_distribution_histogram.png | Age distribution with KDE curve |
| correlation_heatmap.png | Correlation matrix of all numeric variables |
| embarkation_distribution_pie.png | Pie chart of embarkation ports |
| survival_count_by_sex.png | Survival count grouped by gender |

## 🛠️ Libraries Used
- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn

## 🚀 How To Run
1. Clone this repository
2. Install requirements:
