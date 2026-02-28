import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix

MODEL_PATH = 'models/heart_model.pkl'
REPORT_DIR = 'reports'

if not os.path.exists('models'): os.makedirs('models')
if not os.path.exists(REPORT_DIR): os.makedirs(REPORT_DIR)

class HeartAI:
    def load_model(self):
        if os.path.exists(MODEL_PATH):
            try: return joblib.load(MODEL_PATH)
            except: return None
        return None

    def train(self, data_path):
        try:
            df = pd.read_csv(data_path, na_values=['?', ''], low_memory=False)
            
            if 'target' not in df.columns:
                 try:
                     df = pd.read_csv(data_path, names=['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'], na_values=['?', ''])
                 except: pass

            if 'target' not in df.columns:
                return False, "Error: 'target' column not found.", None

            df = df.dropna(subset=['target'])
            df['target'] = pd.to_numeric(df['target'], errors='coerce')
            df = df.dropna(subset=['target'])
            df['target'] = df['target'].apply(lambda x: 1 if float(x) > 0 else 0)
            
            X = df.drop('target', axis=1)
            y = df['target']

            # Auto text-to-number
            for col in X.columns:
                X[col] = pd.to_numeric(X[col], errors='coerce')
                X[col] = X[col].fillna(0)
            
            pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('model', RandomForestClassifier(n_estimators=100, random_state=42))
            ])

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            pipeline.fit(X_train, y_train)
            
            y_pred = pipeline.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            
            # Plot English
            plt.figure(figsize=(5, 4))
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Accuracy: {acc*100:.2f}%')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.tight_layout()
            cm_path = os.path.join(REPORT_DIR, 'confusion_matrix.png')
            plt.savefig(cm_path)
            plt.close()
            
            joblib.dump(pipeline, MODEL_PATH)
            return True, acc, cm_path

        except Exception as e:
            return False, str(e), None

    def predict_patient(self, input_df):
        model = self.load_model()
        if not model: return None, None, "Model not found."
        
        try:
             pred = model.predict(input_df)[0]
             prob = model.predict_proba(input_df)[0]
        except:
             return None, None, "Data Mismatch."

        shap_path = None
        try:
            explainer = shap.TreeExplainer(model.named_steps['model'])
            input_trans = model.named_steps['imputer'].transform(input_df)
            shap_values = explainer.shap_values(input_trans)
            
            if isinstance(shap_values, list):
                vals = shap_values[1]
                base = explainer.expected_value[1]
            else:
                vals = shap_values[:,:,1] if len(shap_values.shape) == 3 else shap_values
                base = explainer.expected_value[1]
            
            plt.figure(figsize=(10, 3))
            shap.force_plot(base, vals[0,:], input_df.iloc[0,:], matplotlib=True, show=False)
            shap_path = os.path.join(REPORT_DIR, 'shap_result.png')
            plt.savefig(shap_path, bbox_inches='tight')
            plt.close()
        except: pass
        
        return pred, prob, shap_path