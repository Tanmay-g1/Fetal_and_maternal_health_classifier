from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os
import sys

# Import clean class definitions (no dataset loading)
print("Importing model class definitions...")
from model_classes import ManualGaussianNB, KLDecisionTree, TsallisDecisionTree
print("✓ Successfully imported all model classes")

app = Flask(__name__)
CORS(app)

FETAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'fetal_model.pkl')
MATERNAL_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'maternal_model.pkl')

# Define feature orders
MATERNAL_FEATURES = ['Age', 'SystolicBP', 'DiastolicBP', 'BS', 'BodyTemp', 'HeartRate']

# Custom unpickler to resolve custom classes
class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Map custom classes from any module to our definitions
        if name == 'ManualGaussianNB':
            return ManualGaussianNB
        elif name == 'KLDecisionTree':
            return KLDecisionTree
        elif name == 'TsallisDecisionTree':
            return TsallisDecisionTree
        # Otherwise use default behavior
        return super().find_class(module, name)

def load_pickle(filepath):
    """Load pickle file using custom unpickler"""
    print(f"Loading model from {filepath}...")
    with open(filepath, 'rb') as f:
        model = SafeUnpickler(f).load()
    print(f"✓ Model loaded successfully: {type(model)}")
    return model

def normalize_input(data, feature_order):
    """
    Accepts either a list/tuple of values (in correct order) or a dict mapping feature names -> values.
    Returns a 2D numpy array [[v1, v2, ...]] ready for model.predict.
    """
    if isinstance(data, (list, tuple)):
        return np.array([list(map(float, data))])
    
    if isinstance(data, dict):
        # Try to match keys case-insensitively
        lowered = {k.lower(): v for k, v in data.items()}
        row = []
        for feat in feature_order:
            v = None
            # Prefer exact key
            if feat in data:
                v = data[feat]
            else:
                v = lowered.get(feat.lower())
            if v is None:
                raise ValueError(f"Missing feature '{feat}' in input data")
            row.append(float(v))
        return np.array([row])
    
    raise ValueError('Input data must be a list or an object/dict')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        body = request.get_json(force=True)
        model_type = body.get('model')
        data = body.get('data')
        
        print(f"\n=== Prediction Request ===")
        print(f"Model type: {model_type}")
        print(f"Data: {data}")

        if model_type not in ('fetal', 'maternal'):
            return jsonify({'error': 'model must be "fetal" or "maternal"'}), 400

        if model_type == 'maternal':
            # Load maternal model (it's a dict with 'ensemble', 'label_encoder', 'n_classes')
            model_dict = load_pickle(MATERNAL_MODEL_PATH)
            X = normalize_input(data, MATERNAL_FEATURES)
            
            print(f"Input array shape: {X.shape}")
            print(f"Input values: {X}")
            
            # Handle ensemble model format
            if isinstance(model_dict, dict) and 'ensemble' in model_dict:
                # Ensemble model format - boosted trees
                ens = model_dict.get('ensemble', [])
                n_classes = int(model_dict.get('n_classes', 3))
                votes = np.zeros((len(X), n_classes), dtype=float)
                
                print(f"Using ensemble with {len(ens)} trees, {n_classes} classes")
                
                for tree, weight in ens:
                    preds = tree.predict(X)
                    for i, p in enumerate(preds):
                        votes[i, int(p)] += float(weight)
                
                final = votes.argmax(axis=1)
                le = model_dict.get('label_encoder')
                
                if le is not None:
                    try:
                        labels = le.inverse_transform(final)
                        label = labels[0]
                    except Exception as e:
                        print(f"Label encoding failed: {e}")
                        label = str(int(final[0]))
                else:
                    label = str(int(final[0]))
                
                print(f"✓ Prediction: {label} (level: {int(final[0])})")
                return jsonify({'riskLabel': str(label), 'riskLevel': int(final[0])})
            else:
                # Direct model format (fallback)
                pred = model_dict.predict(X)
                label = pred[0]
                print(f"✓ Prediction: {label}")
                return jsonify({'riskLabel': str(label), 'riskLevel': int(label)})

        else:  # fetal
            # Load fetal model (it's a dict with 'model', 'feature_cols', etc.)
            model_dict = load_pickle(FETAL_MODEL_PATH)
            
            # Extract the actual model and feature order
            if isinstance(model_dict, dict) and 'model' in model_dict:
                actual_model = model_dict['model']
                feature_order = model_dict.get('feature_cols', [])
                print(f"Using feature order from pickle: {len(feature_order)} features")
            else:
                # Fallback if structure is different
                actual_model = model_dict
                feature_order = [
                    'baseline_value', 'accelerations', 'fetal_movement', 
                    'uterine_contractions', 'light_decelerations', 'severe_decelerations',
                    'prolongued_decelerations', 'abnormal_short_term_variability',
                    'mean_value_of_short_term_variability',
                    'percentage_of_time_with_abnormal_long_term_variability',
                    'mean_value_of_long_term_variability', 'histogram_width',
                    'histogram_min', 'histogram_max', 'histogram_number_of_peaks',
                    'histogram_number_of_zeroes', 'histogram_mode', 'histogram_mean',
                    'histogram_median', 'histogram_variance', 'histogram_tendency'
                ]
            
            X = normalize_input(data, feature_order)
            print(f"Input array shape: {X.shape}")
            print(f"Input values: {X}")
            
            pred = actual_model.predict(X)
            label = int(pred[0])
            
            # Map numeric labels to text
            label_map = {1: 'Normal', 2: 'Suspect', 3: 'Pathological'}
            text = label_map.get(label, str(label))
            
            print(f"✓ Prediction: {text} (level: {label})")
            return jsonify({'riskLabel': text, 'riskLevel': label})

    except Exception as e:
        print(f"✗ Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'Prediction failed', 'details': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'ML Prediction Service'})

if __name__ == '__main__':
    print("\n" + "="*50)
    print("Starting ML Prediction Service on port 5000")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)
