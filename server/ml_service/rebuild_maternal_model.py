"""
Rebuild maternal model with current numpy version
"""
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
import sys
import os

# Add the ML/mother directory to path so we can import custom_trees
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'ML', 'mother'))
from custom_trees import KLDecisionTree, TsallisDecisionTree

# Load dataset
print("Loading maternal health dataset...")
data_path = os.path.join(os.path.dirname(__file__), '..', '..', 'ML', 'mother', 'Maternal Health Risk Data Set.csv')
df = pd.read_csv(data_path)
print(f"Dataset loaded: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Prepare features and target
feature_cols = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']
target_col = 'RiskLevel'

X = df[feature_cols].values.astype(float)
y_text = df[target_col].values

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y_text)

print(f"\nFeatures: {feature_cols}")
print(f"Classes: {le.classes_}")
print(f"Class distribution: {np.bincount(y)}")

# Train boosted ensemble like the original
print("\n" + "="*60)
print("Training boosted ensemble...")
print("="*60)

n_estimators = 10
n_classes = len(le.classes_)

ensemble = []
weights = np.ones(len(X)) / len(X)

for i in range(n_estimators):
    print(f"\nTraining tree {i+1}/{n_estimators}...")
    
    # Sample with replacement based on weights
    indices = np.random.choice(len(X), size=len(X), replace=True, p=weights)
    X_sample = X[indices]
    y_sample = y[indices]
    
    # Train tree (alternate between KL and Tsallis)
    if i % 2 == 0:
        tree = KLDecisionTree(max_depth=4, min_samples_split=10, random_state=42+i)
    else:
        tree = TsallisDecisionTree(max_depth=5, min_samples_split=2, q=1.5)
    
    tree.fit(X_sample, y_sample)
    
    # Get predictions and calculate error
    preds = tree.predict(X)
    errors = (preds != y).astype(float)
    error = np.sum(weights * errors) / np.sum(weights)
    
    # Calculate alpha (tree weight)
    alpha = 0.5 * np.log((1 - error + 1e-10) / (error + 1e-10))
    
    # Update weights
    weights *= np.exp(alpha * errors)
    weights /= np.sum(weights)
    
    ensemble.append((tree, alpha))
    print(f"  Error: {error:.4f}, Alpha: {alpha:.4f}")

# Test ensemble
print("\n" + "="*60)
print("Testing ensemble...")
print("="*60)

votes = np.zeros((len(X), n_classes), dtype=float)
for tree, weight in ensemble:
    preds = tree.predict(X)
    for i, p in enumerate(preds):
        votes[i, int(p)] += float(weight)

final_preds = votes.argmax(axis=1)
accuracy = np.mean(final_preds == y)
print(f"Training accuracy: {accuracy:.4f}")

# Save the model
print("\n" + "="*60)
print("Saving model...")
print("="*60)

model_dict = {
    'ensemble': ensemble,
    'label_encoder': le,
    'n_classes': n_classes,
    'feature_cols': feature_cols
}

output_path = os.path.join(os.path.dirname(__file__), 'models', 'maternal_model.pkl')
with open(output_path, 'wb') as f:
    pickle.dump(model_dict, f)

print(f"✓ Model saved to: {output_path}")
print("\n" + "="*60)
print("Done!")
print("="*60)
