import os
import pandas as pd
from config import MODEL_SAVE_DIR

def get_model_path(test_fold, train_fold, training_run="training20250414183643"):
    """Generate path for specific cross-validation model"""
    model_dir = os.path.join(MODEL_SAVE_DIR, training_run)
    return os.path.join(model_dir, f"model_test_fold_{test_fold}_train_fold_{train_fold}.model")

def get_test_data_path(fold_num):
    """Generate path for test data"""
    from config import DATA_DIR
    return os.path.join(DATA_DIR, f"test_data_fold_{fold_num}.p")
def load_labels():
    return pd.read_csv("./datasets/labels.csv")
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)