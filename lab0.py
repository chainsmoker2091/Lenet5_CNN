import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.datasets import cifar10


(X_train, y_train), (X_test, y_test) = cifar10.load_data()
y_train = y_train.flatten()
y_test = y_test.flatten()

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)


X_train = X_train.reshape(len(X_train), -1)
X_test = X_test.reshape(len(X_test), -1)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42
)


k_list = [1, 3, 5, 7, 9]
val_acc = []

for k in k_list:
    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    knn.fit(X_tr, y_tr)
    pred_val = knn.predict(X_val)
    acc = accuracy_score(y_val, pred_val)
    val_acc.append(acc)
    print(f"k={k} → Validation Accuracy = {acc:.4f}")

best_k = k_list[np.argmax(val_acc)]
print(f"\nBest k based on validation: {best_k}")


kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = []

for k in k_list:
    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    scores = cross_val_score(knn, X_train, y_train, cv=kf, scoring='accuracy')
    cv_scores.append(scores)
    print(f"k={k} → {scores}")
    print(f"Mean: {scores.mean():.4f}, Std: {scores.std():.4f}\n")


mean_scores = [np.mean(s) for s in cv_scores]
std_scores = [np.std(s) for s in cv_scores]

plt.figure(figsize=(8,5))
plt.errorbar(k_list, mean_scores, yerr=std_scores, fmt='o-', capsize=4)
plt.title("5-Fold CV Accuracy vs k")
plt.xlabel("k (Number of Neighbors)")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()

final_knn = KNeighborsClassifier(n_neighbors=best_k, n_jobs=-1)
final_knn.fit(X_train, y_train)
y_pred = final_knn.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='macro')
rec = recall_score(y_test, y_pred, average='macro')
f1 = f1_score(y_test, y_pred, average='macro')

print("\nTest Results")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1-score : {f1:.4f}")
