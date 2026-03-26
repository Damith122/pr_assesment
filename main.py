import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score


data = pd.read_csv('spambase.data', header=None)
print("Dataset loaded from local file!")

# Separate data into Features (X) and Target (y)
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Split data (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)

# Naive Bayes Model
nb = GaussianNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)

#results
print("\n--- Model Results ---")
print(f"KNN Accuracy: {accuracy_score(y_test, knn_pred) * 100:.2f}%")
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, nb_pred) * 100:.2f}%")