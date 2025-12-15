import pickle
import gzip
import torch
import pandas as pd
import numpy as np

input_features_load_path = "./datasets/X.p.gz"
output_data_load_path    = "./datasets/labels.csv"

test_data_save_path      = ["./datasets/test_data_fold_%d.p" % i for i in range(5)]
train_data_save_path     = ["./datasets/train_data_fold_%d.p" % i for i in range(5)]

## Оролтын өгөгдлийг ачаалах
print("Оролтын шинж чанаруудыг ачаалж байна ... ", end='')
with gzip.open(input_features_load_path) as loadFile:
    X = pickle.load(loadFile)
    X = torch.from_numpy(X)
    X = X.float()
print("Дууслаа.")

## Гаралтын өгөгдлийг ачаалах
print("Шошгыг ачаалж байна ... ", end='')
labels = pd.read_csv(output_data_load_path, index_col=0)
labels = pd.concat([labels, labels])
print("Дууслаа!")

# Синерги оноог авах
synergy_scores = labels.values[:,3].astype('float')
synergy_scores = torch.from_numpy(synergy_scores)
synergy_scores = synergy_scores.float()

# Preuer нарын өгсөн эвхлэгээр өгөгдлийг хуваах
print("Өгөгдлийг эвхлэгээр хувааж байна ... ")
fold_index = labels.values[:, 4].astype('int')

# 5 эвхлэгийн тест болон сургалтын өгөгдлийг үүсгэх
for i_test_fold in range(5):
    # Тест өгөгдлийг салгаж, эцсийн үнэлгээнд хадгалах
    test_idx    = np.where(fold_index == i_test_fold)

    X_test  = X[test_idx]
    y_test  = synergy_scores[test_idx]

    print("Тест өгөгдлийг хадгалж байна, эвхлэг %d ... " % i_test_fold, end='')
    with open(test_data_save_path[i_test_fold], 'wb') as saveFile:
        pickle.dump((X_test, y_test), saveFile)
    print("Дууслаа.")

    # Сургалтын өгөгдлийг салгаж, дараа сургалтанд хадгалах
    train_idx = np.where(fold_index != i_test_fold)

    X_train = X[train_idx]
    y_train = synergy_scores[train_idx]

    print("Сургалтын өгөгдлийг хадгалж байна, эвхлэг %d ... " % i_test_fold, end='')
    with open(train_data_save_path[i_test_fold], 'wb') as saveFile:
        pickle.dump((X_train, y_train), saveFile)
    print("Дууслаа.")

