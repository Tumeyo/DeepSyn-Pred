import torch
from cb18.model import SynergyNetwork
from cb18.solver import Solver
from torch.utils.data.sampler import SubsetRandomSampler
import pickle
from cb18.utils import Dataset
import cb18.utils as utils
import datetime
import os
import yaml
import numpy as np
import pandas as pd

# PyTorch-ийн тохиргоо
torch.set_num_threads(4)  # CPU дээр ашиглах утасны тоог 4 болгож тохируулах
torch.backends.cudnn.benchmark = True  # CUDNN-ийн гүйцэтгэлийг сайжруулах

# Бүх тест эвхлэгүүдэд зориулж модель сургах
train_data_path = ["./datasets/train_data_fold_%d.p" % i for i in range(5)]
svd_load_paths = ["./datasets/svd_fold_%d.p" % i for i in range(5)]
fold_index_path = "./datasets/labels.csv"

save_path = './saves'  # Модел болон solver-ийг хадгалах зам

# ---- M1 MacBook-д зориулсан оновчтой сургалтын параметрүүд ----
max_train_time_s = 3600  # Нэг моделд 1 цагийн дээд хугацаа
num_epochs = 1000  # Эпохийн тоог 1000 болгож бууруулах
n_train_folds = 5  # Сургалтын эвхлэгийн тоог 5 болгож бууруулах
num_eigenvectors = 50  # Хэмжээсийг бууруулахын тулд eigenvector-ийн тоог 50 болгох
patience = 20  # Эрчимтэй зогсолтын тэвчээрийг 20 болгож бууруулах
batch_norm = True
use_given_folds = True  # Урьдчилан тодорхойлсон эвхлэгүүдийг ашиглах

# Оновчтой сургалтын хадгалах санг үүсгэх
save_path = os.path.join(save_path, 'optimized_' + datetime.datetime.now().strftime("%Y%m%d%H%M%S"))
os.makedirs(save_path)

# Сургалтыг хурдан болгохын тулд зөвхөн эхний 2 эвхлэг дээр ажиллах
for i_test_fold in range(2):  # 5-аас 2 болгож бууруулах

    print(f"Тест эвхлэг {i_test_fold}-ийн сургалтын өгөгдлийг ачаалж байна ... ", end='')
    with open(train_data_path[i_test_fold], 'rb') as file:
        X, y = pickle.load(file)
    print("Дууслаа.")

    print(f"Тест эвхлэг {i_test_fold}-ийн V матрицыг ачаалж байна ... ", end='')
    with open(svd_load_paths[i_test_fold], 'rb') as file:
        _, V = pickle.load(file)
        V = V[:, :num_eigenvectors]  # Eigenvector-ийн тоог багасгах
    print("Дууслаа.")

    if use_given_folds:
        labels = pd.read_csv(fold_index_path, index_col=0)
        labels = pd.concat([labels, labels])
        fold_indices = labels.values[:, 4].astype('int')
        fold_indices = fold_indices[np.where(fold_indices != i_test_fold)]
    else:
        np.random.seed(0)
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        fold_indices = np.array_split(indices, n_train_folds)

    # M1 MacBook-д зориулсан оновчтой параметрүүд
    batch_size = 256  # Багцын хэмжээг 256 болгож бууруулах
    n_hidden_1 = 256  # Нэгдүгээр давхаргын хэмжээг 256 болгох
    n_hidden_2 = 128  # Хоёрдугаар давхаргын хэмжээг 128 болгох
    learning_rate = 0.001
    dropout = 0.3
    lr_decay = 0.95  # Суралцах хурдыг бага зэрэг бууруулах
    lr_decay_interval = 1000  # Суралцах хурдыг бууруулах интервал

    # Тохиргоог хадгалах
    with open(os.path.join(save_path, 'config.txt'), 'w') as file:
        yaml.dump({
            'num_eigenvectors': num_eigenvectors, 
            'n_hidden_1': n_hidden_1, 
            'n_hidden_2': n_hidden_2, 
            'batch_norm': batch_norm,
            'dropout': dropout, 
            'batch_size': batch_size, 
            'learning_rate': learning_rate,
            'lr_decay': lr_decay, 
            'lr_decay_interval': lr_decay_interval
        }, file)

    cum_val_loss = 0
    n_folds = 0

    # Сургалт болон cross-validation хийх
    for i_train_fold in range(n_train_folds):
        if use_given_folds:
            if i_train_fold == i_test_fold:
                continue
            else:
                train_idx = np.where(fold_indices != i_train_fold)
                val_idx = np.where(fold_indices == i_train_fold)
        else:
            train_idx = np.delete(indices, np.where(np.isin(indices, fold_indices[i_train_fold])))
            val_idx = fold_indices[i_train_fold]

        n_folds += 1

        X_train = X[train_idx].clone().detach()
        y_train = y[train_idx]
        X_val = X[val_idx].clone().detach()
        y_val = y[val_idx]

        # PyTorch төхөөрөмжийг автоматаар сонгох
        device = torch.device("cpu") 
        
        # Өгөгдлийг төхөөрөмж рүү шилжүүлэх
        X_train = X_train.to(device)
        y_train = y_train.to(device) 
        X_val = X_val.to(device)
        y_val = y_val.to(device)

        print(f"Тест эвхлэг {i_test_fold} сургалтын эвхлэг {i_train_fold}-ийн өгөгдлийг нормалчилж байна ... ")
        X_train, means, std_devs = utils.normalize(X_train, tanh=False)
        print("Дууслаа.")

        print(f"Сургалтын өгөгдлийг проекц хийж байна: {i_train_fold} ... ", end='')
        V_tensor = torch.tensor(V, dtype=torch.float32, device=device)
        X_train = torch.matmul(X_train, V_tensor)   
        print("Дууслаа.")

        train_set = Dataset(X_train, y_train)
        val_set = Dataset(X_val, y_val)

        # Санах ойг хэмнэхийн тулд validation-д бага багцын хэмжээ ашиглах
        train_data_loader = torch.utils.data.DataLoader(
            dataset=train_set, 
            batch_size=batch_size,
            sampler=SubsetRandomSampler(range(len(train_set))),
            pin_memory=False  # M1-д pin_memory-г идэвхгүй болгох
        )
        
        val_data_loader = torch.utils.data.DataLoader(
            dataset=val_set, 
            batch_size=batch_size, 
            sampler=SubsetRandomSampler(range(len(val_set))),
            pin_memory=False  # M1-д pin_memory-г идэвхгүй болгох
        )

        model = SynergyNetwork([n_hidden_1, n_hidden_2], X_train.shape[1], batch_norm, dropout, means, std_devs, V)
        model = model.to(device)
        
        solver = Solver(optim_args={"lr": learning_rate})
        start_epoch = 1

        model_save_path = os.path.join(save_path, f"model_test_fold_{i_test_fold}_train_fold_{i_train_fold}.model")
        history_save_path = os.path.join(save_path, f"history_test_fold_{i_test_fold}_train_fold_{i_train_fold}.p")

        val_loss = solver.train(
            lr_decay=lr_decay,
            start_epoch=start_epoch,
            model=model,
            train_loader=train_data_loader,
            val_loader=val_data_loader,
            num_epochs=num_epochs,
            log_after_iters=None,
            save_after_epochs=None,
            lr_decay_interval=lr_decay_interval,
            model_save_path=model_save_path,
            history_save_path=history_save_path,
            patience=patience,
            max_train_time_s=max_train_time_s
        )

        cum_val_loss += val_loss
        print(f"Cross-validation дундаж алдаа {i_train_fold}-ийн дараа: {cum_val_loss / n_folds:.4f}\n")

        # Санах ойг чөлөөлөх
        del model
        del solver
        del X_train
        del X_val
        del y_train
        del y_val
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        import gc
        gc.collect()