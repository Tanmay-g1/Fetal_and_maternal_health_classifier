"""
Quick script to test model loading and provide a workaround
"""
import pickle
import numpy as np
import os

# Import clean class definitions
from model_classes import ManualGaussianNB, KLDecisionTree, TsallisDecisionTree

FETAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'fetal_model.pkl')
MATERNAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'maternal_model.pkl')

# Custom unpickler
class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'ManualGaussianNB':
            return ManualGaussianNB
        elif name == 'KLDecisionTree':
            return KLDecisionTree
        elif name == 'TsallisDecisionTree':
            return TsallisDecisionTree
        return super().find_class(module, name)

def load_pickle(filepath):
    print(f"Loading model from {filepath}...")
    with open(filepath, 'rb') as f:
        model = SafeUnpickler(f).load()
    print(f"✓ Model loaded successfully: {type(model)}")
    return model

# Try to load models
print("=" * 60)
print("Testing Model Loading")
print("=" * 60)

try:
    print("\n1. Testing Maternal Model...")
    maternal_model = load_pickle(MATERNAL_MODEL_PATH)
    print(f"   Type: {type(maternal_model)}")
    if isinstance(maternal_model, dict):
        print(f"   Keys: {maternal_model.keys()}")
    print("   ✓ Maternal model loaded successfully")
except Exception as e:
    print(f"   ✗ Failed to load maternal model: {e}")
    import traceback
    traceback.print_exc()

try:
    print("\n2. Testing Fetal Model...")
    fetal_model = load_pickle(FETAL_MODEL_PATH)
    print(f"   Type: {type(fetal_model)}")
    if isinstance(fetal_model, dict):
        print(f"   Keys: {fetal_model.keys()}")
    print("   ✓ Fetal model loaded successfully")
except Exception as e:
    print(f"   ✗ Failed to load fetal model: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("Done")
print("=" * 60)
