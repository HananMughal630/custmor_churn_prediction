import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.metrics import AUC

# =====================
# 1. Load and Preprocess Data
# =====================
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Drop customerID (not useful)
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

# Encode categorical variables
df = pd.get_dummies(df, drop_first=True)

# Split features/target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================
# 2. Build Model
# =====================
model = Sequential([
    Dense(64, activation="relu", input_shape=(X_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy", AUC(name="auc")]
)

# =====================
# 3. Train Model
# =====================
history = model.fit(
    X_train_scaled, y_train,
    validation_data=(X_test_scaled, y_test),
    epochs=30,
    batch_size=32,
    verbose=1
)

# =====================
# 4. Evaluate Model
# =====================
loss, accuracy, test_auc = model.evaluate(X_test_scaled, y_test, verbose=0)
print(f"\nFinal Test Accuracy: {accuracy:.4f}, Test AUC: {test_auc:.4f}\n")

y_pred_probs = model.predict(X_test_scaled)
y_pred = (y_pred_probs > 0.5).astype("int32")

print("Classification Report:\n", classification_report(y_test, y_pred, digits=4))

# =====================
# 5. Visualization
# =====================
import os
os.makedirs("results/plots", exist_ok=True)

def plot_history(history):
    metrics = ["accuracy", "loss", "auc"]
    titles = {"accuracy": "Model Accuracy",
              "loss": "Model Loss",
              "auc": "Model AUC"}
    ylabels = {"accuracy": "Accuracy",
               "loss": "Loss",
               "auc": "AUC"}

    plt.figure(figsize=(15, 5))
    for i, metric in enumerate(metrics):
        plt.subplot(1, 3, i+1)
        plt.plot(history.history[metric], label=f"Train {metric.capitalize()}")
        plt.plot(history.history[f"val_{metric}"], label=f"Val {metric.capitalize()}")
        plt.title(titles[metric])
        plt.xlabel("Epochs")
        plt.ylabel(ylabels[metric])
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/plots/training_comparison.png")
    plt.show()

plot_history(history)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("results/plots/confusion_matrix.png")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.savefig("results/plots/roc_curve.png")
plt.show()

import pickle

# =====================
# 6. Save Model, History & Test Data
# =====================
os.makedirs("models", exist_ok=True)
os.makedirs("models/data", exist_ok=True)

# 1. Save entire model
model.save("models/churn_model.h5")
print("✅ Model saved to results/models/churn_model.h5")

# 2. Save training history
with open("models/data/training_history.pkl", "wb") as f:
    pickle.dump(history.history, f)
print("✅ Training history saved to results/data/training_history.pkl")

# 3. Save test data (scaled features and labels)
np.save("models/data/X_test.npy", X_test_scaled)
np.save("models/data/y_test.npy", y_test)
print("✅ Test data saved to results/data/")
