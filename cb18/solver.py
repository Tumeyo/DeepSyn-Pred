import datetime
import torch
import os
import pickle
import time
import numpy as np

class Solver(object):
    default_adam_args = {"lr": 1e-4,
                         "betas": (0.9, 0.999),
                         "eps": 1e-8,
                         "weight_decay": 0.0}

    def __init__(self, optim=torch.optim.Adam, optim_args={}, loss_func=torch.nn.MSELoss()):
        # Optimizer-ийн тохиргоог нэгтгэх
        optim_args_merged = self.default_adam_args.copy()
        optim_args_merged.update(optim_args)
        self.optim_args = optim_args_merged
        self.optim = optim
        self.loss_func = loss_func

        self.lr = self.optim_args['lr']

        # Сургалтын түүх хадгалах
        self.history = {'train_loss_history': [],
                        'val_loss_history': [],
                        'lr_history': []
                        }

        self.stop_reason = ""
        self.training_time_s = 0

    def train(self, model, train_loader, val_loader, num_epochs=None, log_after_iters=None, save_after_epochs=None,
              start_epoch=1, lr_decay=1, lr_decay_interval=1, model_save_path=None, history_save_path=None, patience=None,
              max_train_time_s=None, scheduler=None):  # Scheduler нэмсэн

        if num_epochs is None: print("Эпохийн тоо тодорхойлогдоогүй байна.")
        if model_save_path is None: print("Модел хадгалах зам тодорхойлогдоогүй байна.")
        if history_save_path is None: print("Түүх хадгалах зам тодорхойлогдоогүй байна.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Ашиглаж буй төхөөрөмж: " + device.type)

        model.to(device)

        optim = self.optim(model.parameters(), **self.optim_args)

        iter_per_epoch = len(train_loader)

        # Экспоненциал шүүлтүүртэй алдаанууд
        train_loss_avg = 0
        best_val_loss  = 0
        patience_counter = 0
        val_loss_avg = 0

        # Нийт минибагцын тоог тооцоолох
        n_iters = num_epochs * iter_per_epoch
        i_iter = 0

        t_start_training = time.time()

        print('СУРГАЛТ ЭХЭЛЛЭЭ.')

        # Сургалтын үндсэн хэсэг
        for i_epoch in range(num_epochs):
            t_start_epoch = time.time()

            i_epoch += start_epoch

            # Моделийг сургалтын горимд тохируулах
            model.train()

            for i_iter_in_epoch, batch in enumerate(train_loader):
                t_start_iter = time.time()

                i_iter += 1

                X = batch['x']
                y = batch['y']

                # Минибагцыг GPU рүү шилжүүлэх (боломжтой бол)
                X = X.to(device)
                y = y.to(device)

                # Урагш дамжуулалт
                pred = model(X)

                # Алдаа тооцоолох
                criterion = self.loss_func
                loss = criterion(pred[:, 0], y)

                # Буцах дамжуулалт ба жинг шинэчлэх
                model.zero_grad()
                loss.backward()
                optim.step()

                # Алдааг түүхэнд хадгалах
                smooth_window_train = 100

                self.history['train_loss_history'].append(loss.item())
                train_loss_avg = (smooth_window_train - 1) / smooth_window_train * train_loss_avg + 1 / smooth_window_train * loss.item()

                if log_after_iters is not None and (i_iter % log_after_iters == 0):
                    print(f"Итераци {i_iter}/{n_iters}   Сургалтын алдаа: {loss.item():.3f}   Дундаж: {train_loss_avg:.3f} - {int((time.time() - t_start_iter) * 1000)}мс")

            # Модел болон solver-ийг хадгалах
            if save_after_epochs is not None and (i_epoch % save_after_epochs == 0):
                model.save(model_save_path)
                self.save(history_save_path)
                model.to(device)

            # Моделийг үнэлгээний горимд тохируулах
            model.eval()

            num_val_batches = 0
            val_loss = 0

            # Баталгаажуулалтын өгөгдөл байгаа эсэхийг шалгах
            if len(val_loader) == 0:
                print("Баталгаажуулалтын өгөгдөл хоосон байна.")
                return float('inf')

            for i, batch in enumerate(val_loader):
                num_val_batches += 1

                X = batch['x']
                y = batch['y']

                # Минибагцыг GPU рүү шилжүүлэх (боломжтой бол)
                X = X.to(device)
                y = y.to(device)

                # Урагш дамжуулалт
                pred = model(X)

                # Алдаа тооцоолох
                criterion = self.loss_func
                loss = criterion(pred[:, 0], y)

                val_loss += loss.item()

            # Баталгаажуулалтын багц байгаа эсэхийг шалгах
            if num_val_batches > 0:
                val_loss /= num_val_batches
            else:
                print("Баталгаажуулалтын багц боловсруулагдаагүй.")
                val_loss = float('inf')

            self.history['val_loss_history'].append(val_loss)

            smooth_window_val = 10

            if val_loss_avg == 0:
                val_loss_avg = val_loss
            else:
                val_loss_avg = (smooth_window_val - 1) / smooth_window_val * val_loss_avg + 1 / smooth_window_val * val_loss

            print(f"Эпох {i_epoch}/{num_epochs:.3f} Сургалтын алдаа: {train_loss_avg:.3f}   Баталгаажуулалтын алдаа: {val_loss:.3f}   - Дундаж: {val_loss_avg:.3f} - {int((time.time() - t_start_epoch) * 1000)}мс")

            self.history['lr_history'].append(self.lr)

            # Scheduler ашиглан суралцах хурдыг шинэчлэх (хэрэв өгөгдсөн бол)
            if scheduler is not None:
                scheduler.step()  # Scheduler ашиглан суралцах хурдыг шинэчлэх
                print(f"Суралцах хурд: {scheduler.get_last_lr()}")  # Одоогийн суралцах хурдыг хэвлэх

            # Эрчимтэй зогсолт
            if patience is not None:
                if best_val_loss == 0 or val_loss_avg < best_val_loss:
                    best_val_loss = val_loss_avg
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter > patience:
                    print(f"Эрт зогсолт: {i_epoch} эпохийн дараа.")
                    self.stop_reason = "Эрт зогсолт."
                    break

            # Сургалтын хугацаа дууссан бол зогсоох
            if max_train_time_s is not None and (time.time() - t_start_training > max_train_time_s):
                print("Сургалтын хугацаа дууслаа.")
                self.stop_reason = "Сургалтын хугацаа дууссан."
                break

        if self.stop_reason == "":
            self.stop_reason = "Тодорхойлсон эпохийн тоонд хүрсэн."
        self.training_time_s = time.time() - t_start_training

        # Сургалтын дараа модел болон solver-ийг хадгалах
        if model_save_path != '':
            model.save(model_save_path)
        if history_save_path != '':
            self.save(history_save_path)

        print('ДУУСЛАА.\n')

        # Сүүлчийн дундажлагдсан баталгаажуулалтын алдааг буцаах
        return val_loss_avg

    def save(self, path):
        print(f'Түүх хадгалж байна ... {path}', end='')
        with open(path, 'wb') as file:
            pickle.dump((self.history, self.stop_reason, self.training_time_s), file)
        print("Дууслаа.")
