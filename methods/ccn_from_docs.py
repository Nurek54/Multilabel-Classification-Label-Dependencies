import numpy as np
from sklearn.model_selection import train_test_split

from ccnpy import CCN, generate_dataset
from ccnpy.metrics import hamming_accuracy

# Generate sample data: 3 predictors, 4 binary labels
X, Y = generate_dataset(n=1000, random_state=1)
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, random_state=1)

# Fit a classifier chain network
model = CCN(q=1.0, alpha=0.01, random_state=1).fit(X_train, Y_train)
model.summary()

# Predicted classes and probabilities
Y_hat = model.predict(X_test)
Y_proba = model.predict_proba(X_test)

print(f"Hamming accuracy: {hamming_accuracy(Y_test, Y_hat):.4f}")