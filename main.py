import pandas as pd#fro analysis
import matplotlib.pyplot as plt#fro plotting points on graphs
import seaborn as sns#more statistics visuals
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split# For splitting data
from sklearn.preprocessing import StandardScaler# For feature scaling
from sklearn.ensemble import RandomForestClassifier# For the Random 

#load the dataset
df = pd.read_csv("winequality-red.csv", sep=';')#; is for dealing w CSV files
print(df.head())#show first 5 rows of data

# Data inspection
print(df.isnull().any()) # Check for missing values
df.info()# Info about data types and non-null counts
print(df.describe())# Summary statistics

# Distribution of wine quality# Distribution of wine quality
sns.histplot(df['quality'], kde=True)#kde=True is the line that goes on top of the brs and df['quality'] r the wine scores
plt.title("Distribution of Wine Quality")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,8))# set the figure size for better readability
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')#sets color and stuff
plt.title("Feature Correlation Heatmap")
plt.show()

# Alcohol content by wine quality
sns.boxplot(x='quality', y='alcohol', data=df)#shows sclc/quality corralatiopn
plt.title("Alcohol Content by Wine Quality")
plt.show()

# 4. Prepare features and target
X = df.drop('quality', axis=1)
y = df['quality']

#Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)# variebles labled as train are used for training, and the ones that are labled as test used to evaluate the model, test size 0.2 means that 20% of data willl be used for testeing adn teh test split is used to ensure that hte code produses the saME RESULTS EVERY TIUME

#Scale the features creatures
scaler = StandardScaler()#the watcher
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)#ensures that the trainiing set is asxaled the same way as the training set despite being different sizes

#Prepare features and target
X = df.drop('quality', axis=1)# Features: all columns except 'quality'
y = df['quality'] # Target: quality score

#Split the data into training and testing sets(do it again bc sosiety)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)  # 80% train, 20% test


# 4. Scale the features for better model performance
scaler = StandardScaler()                # Create a scaler object
X_train_scaled = scaler.fit_transform(X_train)  # Fit and transform training data
X_test_scaled = scaler.transform(X_test)        # Transform test data

# 5. Train a Random Forest Classifier
rf_model = RandomForestClassifier(random_state=42)  # Create model with fixed randomness
rf_model.fit(X_train_scaled, y_train)               # Train the model

# 6. Predict wine quality on the test set
y_pred = rf_model.predict(X_test_scaled)            # Predict test set labels

# 7. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)           # Calculate accuracy
print("Model Accuracy:", accuracy)                  # Print accuracy

print("Classification Report:")                     # Print detailed metrics
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")                          # Print confusion matrix
print(confusion_matrix(y_test, y_pred))

# 8. Visualize feature importance
importances = rf_model.feature_importances_         # Get feature importances
feature_names = X.columns                           # Get feature names
feat_importances = pd.Series(importances, index=feature_names)  # Create Series for plotting

plt.figure(figsize=(10, 6))                         # Set plot size
feat_importances.nlargest(10).plot(kind='barh')     # Plot top 10 features
plt.title("Top 10 Feature Importances for Wine Quality Prediction")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

# 9. User-friendly output/reporting
print("\n--- User-Friendly Summary ---")
print(f"The Random Forest model achieved an accuracy of {accuracy:.2%} in predicting wine quality.")
print("Key features influencing wine quality include:")
for feature in feat_importances.nlargest(3).index:
    print(f"- {feature}")

def count_high_alcohol_wines(alcohol_list, threshold):
    """
    Counts and labels wines as 'high' or 'low' alcohol based on a threshold.
    Argument:
        alcohol_list (list or pd.Series): List of alcohol values.
        threshold (float): The cutoff for high alcohol.
    Return:
        int: Number of high alcohol wines.
    """
    count = 0  # Sequencing: start count
    for alc in alcohol_list:  # Iteration: loop through alcohol values
        if alc > threshold:   # Selection: if statement
            print(f"{alc} is high alcohol")
            count += 1
        else:
            print(f"{alc} is low alcohol")
    return count

# Call the function with the alcohol column from your data and a threshold of 10
num_high = count_high_alcohol_wines(df['alcohol'], 10)
print(f"Number of high alcohol wines: {num_high}")
def categorize_quality_scores(quality_list):
    """
    Categorizes wine quality scores and counts each category.
    Parameters:
        quality_list (list or pd.Series): List of quality scores.
    Returns:
        tuple: Counts of (low, medium, high) quality wines.
    """
    low = 0
    medium = 0
    high = 0
    for score in quality_list:  # Iteration: loop through scores
        if score <= 4:          # Selection: if/elif/else
            print(f"Quality {score}: Low")
            low += 1
        elif score <= 6:
            print(f"Quality {score}: Medium")
            medium += 1
        else:
            print(f"Quality {score}: High")
            high += 1
    return low, medium, high

# Call the function with the quality column from your data
low, medium, high = categorize_quality_scores(df['quality'])
print(f"Low: {low}, Medium: {medium}, High: {high}") 