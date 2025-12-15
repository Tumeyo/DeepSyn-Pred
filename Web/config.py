import os
import sys
import torch

# Path configuration
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

# Application configuration
MODEL_PATH = os.path.join(BASE_DIR, "saves", "training20250414183643")
TEST_DATA_PATHS = [os.path.join(BASE_DIR, "datasets", f"test_data_fold_{i}.p") for i in range(5)]
LABELS_CSV = os.path.join(BASE_DIR, "datasets", "labels.csv")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")