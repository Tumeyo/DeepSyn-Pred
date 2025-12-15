import torch
from cb18.model import SynergyNetwork
from cb18.solver import Solver
from cb18.utils import Dataset, normalize
from torch.utils.data.sampler import SubsetRandomSampler
import pickle
import os
import datetime
import yaml
import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization, UtilityFunction
from bayes_opt.event import Events
from bayes_opt.logger import JSONLogger
import gc  # Шаардлагагүй санах ой цэвэрлэх

# Замуудыг тодорхойлох
train_data_path = "./datasets/train_data_fold_0.p"
svd_load_path = "./datasets/svd_fold_0.p"
fold_index_path = "./datasets/labels.csv"
save_path = './saves'

# Өгөгдөл ачаалах
print("Сургалтын өгөгдлийг ачаалж байна ... ", end='')
with open(train_data_path, 'rb') as file:
    X, y = pickle.load(file)
print("Дууслаа.")

# V матриц ачаалах
print("V матрицыг ачаалж байна ... ", end='')
with open(svd_load_path, 'rb') as file:
    _, V = pickle.load(file)
    print("V ачаалсны дараах хэлбэр:", V.shape)  # Дебаг
    # V = V[:100, :].T  # Энэ мөр асуудал үүсгэж байсан
    
    # V-г X-ийн хэмжээтэй тааруулах
    if V.shape[1] != X.shape[1]:
        print(f"Анхаар: V-ийн хэмжээ ({V.shape}) X-ийн шинж чанартай ({X.shape[1]}) таарахгүй байна")
        # Хэрвээ шаардлагатай бол V-г тайрах эсвэл нэмэх
        if V.shape[0] > 100:
            V = V[:100, :]  # Эхний 100 eigenvector авах
    
    # V (n_components, n_features) хэлбэртэй байх ёстой
    print("V хэлбэрийг тохируулсны дараа:", V.shape)
print("Дууслаа.")

# Сургалтын параметрүүд
num_runs = 50   # Нийт гүйлтийн тоог багасгах
num_epochs = 50  # Эпохын тоог багасгах
max_train_time_s = 7200  # Нэг моделд 2 цагийн дээд хугацаа
patience = 10  # Эрчимтэй эрт зогсоох
batch_norm = True
log_interval = None
save_interval = None

# Хадгалах зам
save_path = os.path.join(save_path, 'hypersearch' + datetime.datetime.now().strftime("%Y%m%d%H%M%S"))
os.makedirs(save_path)

# Байесийн оптимизатор тохируулах
optimizer = BayesianOptimization(
    f='',
    pbounds={
        'batch_size': (0, 2),
        'n_hidden_1': (0, 3),  # Дотоод давхаргын хэмжээ багасгах
        'n_hidden_2': (0, 3),
        'learning_rate': (0, 1),
        'dropout': (0.05, 0.5),
        'lr_decay': (1, 1),
        'lr_decay_interval': (50, 50)  
    },
    verbose=0,
    random_state=5
)

utility = UtilityFunction(kind="ucb", kappa=2.5, xi=0)
logger = JSONLogger(path=os.path.join(save_path, 'logs.json'))
optimizer.subscribe(Events.OPTIMIZATION_STEP, logger)

# Шошгыг ачаалах
labels = pd.read_csv(fold_index_path, index_col=0)
labels = pd.concat([labels, labels])
fold_indices = labels.values[:, 4].astype(int)
fold_indices = fold_indices[fold_indices != 0]

for i_run in range(num_runs):
    print(f"Гиперпараметрийн тохиргоо #{i_run + 1}-г туршиж байна")

    next_params = optimizer.suggest(utility)

    batch_size = 64 if next_params['batch_size'] < 1 else 128  # Багцын хэмжээ
    n_hidden_1 = 2 ** (5 + int(next_params['n_hidden_1']))  # 32–128
    n_hidden_2 = 2 ** (5 + int(next_params['n_hidden_2']))  # 32–128

    lr_min = 1e-6
    lr_max = 1e-5
    learning_rate = (2 ** float(next_params['learning_rate']) - 1) * (lr_max - lr_min) + lr_min

    dropout = float(next_params['dropout'])
    lr_decay = float(next_params['lr_decay'])
    lr_decay_interval = int(next_params['lr_decay_interval'])

    print(yaml.dump({
        'n_hidden_1': n_hidden_1,
        'n_hidden_2': n_hidden_2,
        'dropout': dropout,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'lr_decay': lr_decay,
        'lr_decay_interval': lr_decay_interval
    }))

    cum_val_loss = 0
    n_folds = 0

    for i_train_fold in range(1, 5):
        n_folds += 1

        train_idx = np.where(fold_indices != i_train_fold)
        val_idx = np.where(fold_indices == i_train_fold)

        X_train = X[train_idx].clone().detach()
        y_train = y[train_idx]
        X_val = X[val_idx].clone().detach()
        y_val = y[val_idx]

        print(f"{i_train_fold} дугаар эвхлэгийг нормалчилж, проекц хийж байна ... ", end='')

        # Сургалтын болон баталгаажуулалтын өгөгдлийг нормалчлах
        X_train, means, std_devs = normalize(X_train)
        X_val = (X_val - means) / std_devs  # Баталгаажуулалтад ижил means/std ашиглах

        # Загвар инициализад ашиглах дундаж ба стандарт хазайлтыг тооцох
        means = X_train.mean(dim=0, keepdim=True)
        std_devs = X_train.std(dim=0, keepdim=True)

        # V-г зөв хэмжээтэй болгох
        V_tensor = torch.tensor(V, dtype=X_train.dtype, device=X_train.device)

        # Өгөгдлийг V матриц руу проекц хийх
        X_train = torch.matmul(X_train, V_tensor)
        X_val = torch.matmul(X_val, V_tensor)

        print("Дууслаа.")

        # means, std_devs-ийг SynergyNetwork-д дамжуулах
        model = SynergyNetwork(
            [n_hidden_1, n_hidden_2], 
            X_train.shape[1], 
            batch_norm, 
            dropout, 
            V, 
            means=means.numpy() if isinstance(means, torch.Tensor) else means,   
            std_devs=std_devs.numpy() if isinstance(std_devs, torch.Tensor) else std_devs
        )

        # Dataset болон DataLoader үүсгэх
        train_set = Dataset(X_train, y_train)
        val_set = Dataset(X_val, y_val)

        train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, sampler=SubsetRandomSampler(range(len(train_set))))
        val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size, sampler=SubsetRandomSampler(range(len(val_set))))

        # Solver-ийг инициализад хийж сургалт эхлүүлэх
        solver = Solver(optim_args={"lr": learning_rate})

        val_loss = solver.train(
            lr_decay=lr_decay,
            start_epoch=1,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=num_epochs,
            log_after_iters=log_interval,
            save_after_epochs=save_interval,
            lr_decay_interval=lr_decay_interval,
            model_save_path="",
            history_save_path="",
            patience=patience,
            max_train_time_s=max_train_time_s
        )

        cum_val_loss += val_loss

        # Эвхлэг бүрийн дараа цэвэрлэгээ хийх
        del model, solver, X_train, X_val, y_train, y_val, train_loader, val_loader
        torch.cuda.empty_cache()
        gc.collect()

        print(f"{i_train_fold} дугаар эвхлэгийн дараах cross-validation loss: {cum_val_loss / n_folds:.6f}")

    # Үр дүнг бүртгэх
    optimizer.register(params=next_params, target=-(cum_val_loss / n_folds))
    print("Одоогийн хамгийн сайн:", optimizer.max)

print("Гиперпараметрийн хайлт дууслаа.")
