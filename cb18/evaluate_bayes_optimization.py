from bayes_opt import BayesianOptimization
from bayes_opt import UtilityFunction
from bayes_opt.util import load_logs
import os
import torch
import pickle
from cb18.utils import Dataset
import numpy as np
import matplotlib as mp
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import scipy.interpolate

log_path = './saves/hypersearch20250425170433/logs.json'
train_data_path = './datasets/train_data_fold_0.p'
model_dir_path  = './saves/hypersearch20250425170433'


model_paths = []
for dirpath, dirnames, filenames in os.walk(model_dir_path):
    for filename in filenames:
        if 'model' in filename and filename.endswith('.pt'):  # Checking for model .pt files
            model_paths.append(os.path.join(dirpath, filename))

# Sort the models (optional, but good to keep the order consistent)
model_paths = sorted(model_paths, key=str.lower)

# Check the found models
if len(model_paths) == 0:
    print("No model files found. Exiting.")
    exit()
else:
    print(f"Found {len(model_paths)} model(s).")
    for path in model_paths:
        print(path)



optimizer = BayesianOptimization(
    f='',  # placeholder function
    pbounds={
        'batch_size': (0, 1),
        'n_hidden_1': (32, 4096),
        'n_hidden_2': (32, 4096),
        'learning_rate': (1e-5, 1e-3),
        'dropout': (0, 1),
        'lr_decay': (0.5, 1.0),  # ADD this
        'lr_decay_interval': (1, 20),  # ADD this
    },
    verbose=0,
    random_state=5
)


if os.path.isfile(log_path) and os.path.getsize(log_path) > 0:
    try:
        with open(log_path, 'r') as f:
            first_char = f.read(1)
            if first_char == '[':  # JSON array format
                f.seek(0)
                load_logs(optimizer, logs=[log_path])
                print("Log loaded.")
            else:
                print(f"Invalid format in log file: {log_path}")
    except Exception as e:
        print(f"Failed to load log file: {e}")
else:
    print(f"Log file {log_path} is missing or empty. Starting fresh.")
    # Optionally, restart optimization or skip loading the log


print("Number of models:", len(model_paths))
print("Number of optimization targets:", optimizer.space.target.shape[0])


# If they don't match, raise a warning
if len(model_paths) != optimizer.space.target.shape[0]:
    print("Warning: The number of models does not match the optimization history!")



print("Loading train dataset ... ", end='')
with open(train_data_path, 'rb') as train_data_file:
    X, y = pickle.load(train_data_file)
    dataset = Dataset(X, y)
print("Done.")

print("Splitting dataset ... ", end='')
num_train = int(len(dataset)*0.8)
num_val = len(dataset)-num_train
torch.manual_seed(123)
[train_set, val_set] = torch.utils.data.random_split(dataset, (num_train, num_val))

X_train = X[train_set.indices]
y_train = y[train_set.indices]
X_val   = X[val_set.indices]
y_val   = y[val_set.indices]
print("Done.")

#plt.figure()
#plt.scatter(optimizer.space.params[:,0], optimizer.space.target, label='batch_size', alpha=0.7)
#plt.scatter(optimizer.space.params[:,1], optimizer.space.target, label='n_hidden_1', alpha=0.7)
#plt.xlabel("Hyperparameter value")
#plt.ylabel("Model performance (e.g. MSE)")
#plt.title("Bayesian Optimization Results")
#plt.legend()
#plt.grid(True)
#plt.show()


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
# Initialize n1 and n2 based on the parameters in optimizer
n1_raw = optimizer.space.params[:, 3]  # for 'lr_decay'
n2_raw = optimizer.space.params[:, 4]  # for 'lr_decay_interval'

if n1_raw.size == 0 or n2_raw.size == 0:
    print("Error: One or more parameter arrays are empty. Cannot plot 3D surface.")
else:
    # Create ranges for plotting
    n1 = np.linspace(min(n1_raw), max(n1_raw), 100)  # Adjust number of points if needed
    n2 = np.linspace(min(n2_raw), max(n2_raw), 100)  # Adjust number of points if needed

    n1m, n2m = np.meshgrid(n1, n2)

    t = scipy.interpolate.griddata(
        np.concatenate(
            (np.expand_dims(optimizer.space.params[:, 3], 1), np.expand_dims(optimizer.space.params[:, 4], 1)), axis=1),
        optimizer.space.target, (n1m, n2m), method='nearest')

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(n1m, n2m, t, cmap=mp.cm.coolwarm)
    plt.show()


sorted_idx = optimizer.space.target.argsort()

n_best_models = 92
n_best_models = min(n_best_models, len(model_paths), len(sorted_idx))

overall_pred_scores = None
n_overall_pred_scores = 0
overall_mse = 0
mse_combined_history = []
mse_history = []

# Initialize mse_history and mse_combined_history to avoid the 'NameError'
mse_history = []
mse_combined_history = []

# Continue with the rest of your script...
if mse_history:
    plt.plot(mse_history)
    plt.show()
else:
    print("No MSE data to plot.")


for i in range(n_best_models):
    path = model_paths[sorted_idx[i]]

    # Load model
    model = torch.load(path)
    model.eval()

    # Evaluate model
    pred_scores = model(X_val)
    del model
    pred_scores = pred_scores.detach()

    if overall_pred_scores is None:
        overall_pred_scores = torch.t(pred_scores)
        n_overall_pred_scores = 1
    else:
        overall_pred_scores = n_overall_pred_scores/(n_overall_pred_scores+1)*overall_pred_scores + torch.t(pred_scores)/(n_overall_pred_scores+1)
        n_overall_pred_scores += 1
        # overall_pred_scores = torch.cat((overall_pred_scores, torch.t(pred_scores)), 0)

    mse = pred_scores[:, 0] - y_val
    mse = mse.pow(2)
    mse = mse.sum() / len(mse)

    mse_history.append(mse.item())


    mse_combined = overall_pred_scores.mean(dim=0) - y_val
    mse_combined = mse_combined.pow(2)
    mse_combined = mse_combined.sum()/ len(mse_combined)

    mse_combined_history.append(mse_combined.item())

    print("Val score this model: " + "{0:.3f}".format(mse.item()) + "  Combined: " + "{0:.3f}".format(mse_combined.item()))
print("Params shape:", optimizer.space.params.shape)
print("Target shape:", optimizer.space.target.shape)
print("Model paths found:", len(model_paths))


plt.plot(mse_history)
plt.plot(mse_combined_history)
plt.show()

with open("./doc/single_vs_ensemble.p", 'wb') as file:
    pickle.dump((mse_history, mse_combined_history), file)

print("Done.")