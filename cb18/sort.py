import pandas as pd
from sklearn.model_selection import StratifiedKFold

input_file = './datasets/summary_v_1_5.csv'
output_file = 'labels.csv'
chunksize = 100_000

filtered_chunks = []

for chunk in pd.read_csv(input_file, chunksize=chunksize, low_memory=False):
    
    filtered = chunk[chunk['study_name'].str.lower() == "oneil"]

    if not filtered.empty:
        filtered_small = pd.DataFrame({
            'drug_a_name': filtered['drug_row'],
            'drug_b_name': filtered['drug_col'],
            'cell_line': filtered['cell_line_name'],
            'synergy': filtered['synergy_zip']
        })

   
        filtered_small['drug_a_b_cell_line'] = (
            filtered_small['drug_a_name'].astype(str) + '_' +
            filtered_small['drug_b_name'].astype(str) + '_' +
            filtered_small['cell_line'].astype(str)
        )

        filtered_chunks.append(filtered_small)

if filtered_chunks:
    result_df = pd.concat(filtered_chunks, ignore_index=True)

   
    unique_keys = result_df['drug_a_b_cell_line'].unique()
    keys_df = pd.DataFrame({'drug_a_b_cell_line': unique_keys})
    
   
    keys_df['fold'] = keys_df['drug_a_b_cell_line'].apply(lambda x: hash(x) % 5)


    result_df = result_df.merge(keys_df, on='drug_a_b_cell_line', how='left')

    result_df = result_df[[
        'drug_a_b_cell_line', 'drug_a_name', 'drug_b_name',
        'cell_line', 'synergy', 'fold'
    ]]

    result_df.to_csv(output_file, index=False)
    print(f"✅ Saved filtered data with consistent folds to: {output_file}")
else:
    print("❌ No data found for study 'O'Neil'")
