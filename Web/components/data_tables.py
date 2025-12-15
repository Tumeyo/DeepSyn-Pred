import streamlit as st
import pandas as pd

def display_results_table(df):
    """Display the main results table with formatting."""
    # Dynamically select columns based on presence of 'Эсийн бүлэг'
    columns = ['Drug Pair', 'cell_line', 'predicted_synergy']
    rename_dict = {
        'Drug Pair': 'Эмийн хослол',
        'cell_line': 'Эсийн төрөл',
        'predicted_synergy': 'Синерги оноо'
    }
    if 'Эсийн бүлэг' in df.columns:
        columns.insert(2, 'Эсийн бүлэг')
        rename_dict['Эсийн бүлэг'] = 'Эсийн бүлэг'

    return st.dataframe(
        df[columns]
        .sort_values('predicted_synergy', ascending=False)
        .rename(columns=rename_dict)
        .style.format({'Синерги оноо': '{:.4f}'})
        .map(
            lambda x: f'background-color: rgba(0, 128, 0, {min(1, max(0, x/30))})' 
            if isinstance(x, (int, float)) and x > 0 else 
            (f'background-color: rgba(255, 0, 0, {min(1, max(0, abs(x)/30))})' 
            if isinstance(x, (int, float)) and x < 0 else ''),
            subset=['Синерги оноо']
        ),
        use_container_width=True,
        height=600,
        hide_index=True
    )