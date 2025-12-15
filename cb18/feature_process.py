import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
import gzip
import pickle

# Эх өгөгдлийг ачаалах
drug_features = pd.read_csv("drug_features.csv", index_col=0)  # индекс: эмийн ID
cell_features = pd.read_csv("cell_line_features.csv", index_col=0)  # индекс: эсийн шугамын ID
label_df = pd.read_csv("labels.csv", index_col=0)  # баганууд: drug1, drug2, cell_line, synergy, fold

# PCA бууруулалт хийх
pca_drug = TruncatedSVD(n_components=300, random_state=0)
pca_cell = TruncatedSVD(n_components=300, random_state=0)

reduced_drugs = pca_drug.fit_transform(drug_features)
reduced_cells = pca_cell.fit_transform(cell_features)

# ID-тайгаа тааруулахын тулд DataFrame рүү буцаах
reduced_drugs_df = pd.DataFrame(reduced_drugs, index=drug_features.index)
reduced_cells_df = pd.DataFrame(reduced_cells, index=cell_features.index)

# Стандартад нийцүүлэх (нормализаци хийх)
scaler = StandardScaler()
reduced_drugs_df.loc[:, :] = scaler.fit_transform(reduced_drugs_df)
reduced_cells_df.loc[:, :] = scaler.fit_transform(reduced_cells_df)

# X матриц үүсгэх
X_list = []
for idx, row in label_df.iterrows():
    d1 = reduced_drugs_df.loc[row['drug1']].values
    d2 = reduced_drugs_df.loc[row['drug2']].values
    cl = reduced_cells_df.loc[row['cell_line']].values
    x_vec = np.concatenate([d1, d2, cl])
    X_list.append(x_vec)

X = np.array(X_list)

# X.p.gz файлд хадгалах
with gzip.open("X.p.gz", "wb") as f:
    pickle.dump(X, f)
