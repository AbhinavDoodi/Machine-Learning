### Training a Simple Machine Learning Model
This notebook demonstrates a complete end-to-end workflow to train, evaluate, and inspect a simple Decision Tree Classifier using `scikit-learn`.


# Data Loading: We loaded the classic Iris flower dataset and displayed its features and target categories (setosa, versicolor, and virginica).
# Data Splitting: We split our dataset into a training set (80% of the data) and a testing set (20% of the data).
# Model Training: We fit a DecisionTreeClassifier on the training data.
# # Evaluation: We evaluated the model using our test set. The classifier performed beautifully,
# achieving an accuracy of 100% (1.00) on the test samples, with flawless precision, recall, and F1-scores across all three categories.

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# 1. Load the dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("Features preview:")
display(X.head())
print("Target classes:", iris.target_names)

# 2. Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Initialize and train the classifier
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)
print("Model trained successfully!")

# 4. Make predictions and evaluate performance
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

