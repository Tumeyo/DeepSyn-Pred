import pickle
import pandas as pd
import streamlit as st
from typing import Any

def load_pickle(path: str) -> Any:
    """Пикл файлыг аюулгүй ачаалах, алдааг шалгах."""
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"{path} ачаалахад алдаа гарлаа: {str(e)}")
        st.stop()

def load_labels():
    """Load and prepare labels data."""
    from config import LABELS_CSV
    
    return pd.read_csv(LABELS_CSV).rename(columns={
        'drug_a_name': 'drugA',
        'drug_b_name': 'drugB', 
        'synergy': 'true_synergy'
    })