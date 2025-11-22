import pickle
import sys
sys.path.insert(0, '.')
from model_classes import ManualGaussianNB, KLDecisionTree, TsallisDecisionTree

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == 'ManualGaussianNB':
            return ManualGaussianNB
        elif name == 'KLDecisionTree':
            return KLDecisionTree
        elif name == 'TsallisDecisionTree':
            return TsallisDecisionTree
        return super().find_class(module, name)

print("=== Testing Maternal Model ===")
with open('models/maternal_model.pkl', 'rb') as f:
    maternal = SafeUnpickler(f).load()
    print(f"Type: {type(maternal)}")
    print(f"Is dict: {isinstance(maternal, dict)}")
    if isinstance(maternal, dict):
        print(f"Keys: {list(maternal.keys())}")
    else:
        print(f"Has predict: {hasattr(maternal, 'predict')}")

print("\n=== Testing Fetal Model ===")
with open('models/fetal_model.pkl', 'rb') as f:
    fetal = SafeUnpickler(f).load()
    print(f"Type: {type(fetal)}")
    print(f"Is dict: {isinstance(fetal, dict)}")
    if isinstance(fetal, dict):
        print(f"Keys: {list(fetal.keys())}")
    else:
        print(f"Has predict: {hasattr(fetal, 'predict')}")
