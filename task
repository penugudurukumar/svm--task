# --------- IMPORTS ----------
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# ==========================================
# PART 1: KERNEL SELECTION (RING-SHAPED DATA)
# ==========================================

# Create circular (ring-shaped) data
X, y = make_circles(n_samples=200, noise=0.05, factor=0.4, random_state=1)

# Plot the data
plt.scatter(X[:, 0], X[:, 1], c=y)
plt.title("Ring-shaped Data")
plt.show()

# Train SVM using RBF kernel
svm_rbf = SVC(kernel="rbf")
svm_rbf.fit(X, y)

print("Part 1: RBF kernel trained successfully")

# ==========================================
# PART 2: EFFECT OF C PARAMETER
# ==========================================

# Linear SVM with C = 1.0
svm_c1 = SVC(kernel="linear", C=1.0)
svm_c1.fit(X, y)

# Linear SVM with C = 10.0
svm_c10 = SVC(kernel="linear", C=10.0)
svm_c10.fit(X, y)

print("\nPart 2:")
print("Support vectors with C=1.0:", len(svm_c1.support_vectors_))
print("Support vectors with C=10.0:", len(svm_c10.support_vectors_))

# ==========================================
# PART 3: SUPPORT VECTOR PROPERTY
# ==========================================

# Create simple data
X_base = np.random.randn(50, 2)
y_base = np.sign(X_base[:, 0])

# Add duplicate points far away
duplicates = np.array([[10, 10]] * 50)
dup_labels = np.ones(50)

X_full = np.vstack((X_base, duplicates))
y_full = np.hstack((y_base, dup_labels))

# Train SVM with duplicates
svm_full = SVC(kernel="linear")
svm_full.fit(X_full, y_full)

# Train SVM without duplicates
svm_reduced = SVC(kernel="linear")
svm_reduced.fit(X_base, y_base)

print("\nPart 3:")
print("Support vectors with duplicates:", len(svm_full.support_vectors_))
print("Support vectors without duplicates:", len(svm_reduced.support_vectors_))

# ==========================================
# PART 4: FEATURE SCALING IMPORTANCE
# ==========================================

# Data with different feature scales
X_unscaled = np.array([
    [0.1, 1000],
    [0.2, 2000],
    [0.15, 1500],
    [0.8, 9000],
    [0.9, 10000]
])
y_unscaled = [0, 0, 0, 1, 1]

# SVM without scaling
svm_no_scale = SVC(kernel="linear")
svm_no_scale.fit(X_unscaled, y_unscaled)

# Apply scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_unscaled)

# SVM with scaling
svm_scaled = SVC(kernel="linear")
svm_scaled.fit(X_scaled, y_unscaled)

print("\nPart 4:")
print("SVM trained with and without feature scaling")

# ==========================================
# PART 5: DECISION FUNCTION CALCULATION
# ==========================================

# Given values
w = np.array([0.5, -1.2])
b = -0.3
x = np.array([4, 3])

# Decision function
decision_value = np.dot(w, x) + b

print("\nPart 5:")
print("Decision function value:", decision_value)

if decision_value >= 0:
    print("Predicted class: Positive")
else:
    print("Predicted class: Negative")