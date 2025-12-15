import cb18.utils as utils
from cb18.model import SynergyNetwork
import pickle
import torch
import os
import matplotlib
matplotlib.use('Agg')  # Use a non-GUI backend for matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score, cohen_kappa_score, roc_curve, precision_recall_curve, auc, r2_score
from scipy.stats import pearsonr
import matplotlib.image as mpimg
import pandas as pd

# SynergyNetwork классыг PyTorch-ийн аюулгүй globals-д нэмэх
torch.serialization.add_safe_globals([SynergyNetwork])

# Тест өгөгдөл болон моделийн замуудыг тохируулах
data_dir = './datasets'
model_dir = './saves/training20250414183643'

# Замууд байгаа эсэхийг шалгах
if not os.path.exists(data_dir):
    print(f"Өгөгдлийн сангийн зам олдсонгүй: {data_dir}")
    exit(1)
    
if not os.path.exists(model_dir):
    print(f"Моделийн сангийн зам олдсонгүй: {model_dir}")
    exit(1)

# Моделийн файлуудыг авах
# Моделийн файлуудыг авах
model_files = [f for f in os.listdir(model_dir) if f.endswith('.model')]
print(f"{model_dir} сангаас {len(model_files)} модель файл олдлоо")

def create_all_folds_visualization(all_fold_labels, 
all_fold_preds, fold_numbers):
    if not all_fold_labels or not all_fold_preds:
        print("No fold data available for overall visualization")
        return

    plt.figure(figsize=(18, 10))
    colors = ['blue', 'red', 'green', 'purple', 'orange']
    threshold = 30

    # 1. ROC Curves for all folds - Top left subplot
    plt.subplot(2, 2, 1)
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
    mean_fpr = np.linspace(0, 1, 100)
    all_tprs = []
    all_aucs = []
    for i, (y, preds, fold) in enumerate(zip(all_fold_labels, all_fold_preds, fold_numbers)):
        binary_true = (y > threshold).astype(int)
        fpr, tpr, _ = roc_curve(binary_true, preds)
        roc_auc = auc(fpr, tpr)
        all_aucs.append(roc_auc)
        plt.plot(fpr, tpr, lw=2, color=colors[i % len(colors)], label=f'Fold {fold} (AUC = {roc_auc:.3f})')
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0
        all_tprs.append(interp_tpr)
    mean_tpr = np.mean(all_tprs, axis=0)
    mean_tpr[-1] = 1.0
    mean_auc = auc(mean_fpr, mean_tpr)
    plt.plot(mean_fpr, mean_tpr, color='black', lw=2, linestyle='-.', label=f'Mean ROC (AUC = {mean_auc:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Хуурамч эерэгийн хувь', fontsize=10)
    plt.ylabel('Зөв эерэг хувь', fontsize=10)
    plt.title('ROC муруй (Бүх Folds)', fontsize=12)
    plt.legend(loc="lower right", fontsize=8)
    plt.grid(alpha=0.3)

    # 2. PR Curves for all folds - Top right subplot
    plt.subplot(2, 2, 2)
    all_precisions = []
    all_recalls = []
    all_pr_aucs = []
    for i, (y, preds, fold) in enumerate(zip(all_fold_labels, all_fold_preds, fold_numbers)):
        binary_true = (y > threshold).astype(int)
        precision, recall, _ = precision_recall_curve(binary_true, preds)
        pr_auc = average_precision_score(binary_true, preds)
        all_pr_aucs.append(pr_auc)
        precision = precision[::-1]
        recall = recall[::-1]
        plt.plot(recall, precision, lw=2, color=colors[i % len(colors)], label=f'Fold {fold} (AP = {pr_auc:.3f})')
    avg_baseline = np.mean([sum((y > threshold).astype(int)) / len(y) for y in all_fold_labels])
    plt.axhline(y=avg_baseline, color='gray', linestyle='--', label=f'Дундаж ({avg_baseline:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall (Мэдрэмтгий чанар) ', fontsize=10)
    plt.ylabel('Precision (Нарийвчлал)', fontsize=10)
    plt.title('Precision-Recall муруй (Бүх Folds)', fontsize=12)
    plt.legend(loc="lower left", fontsize=8)
    plt.grid(alpha=0.3)

    # 3. Combined prediction scatter plot - Bottom left subplot
    plt.subplot(2, 2, 3)
    for i, (y, preds, fold) in enumerate(zip(all_fold_labels, all_fold_preds, fold_numbers)):
        plt.scatter(y, preds, alpha=0.4, s=20, color=colors[i % len(colors)], label=f'Fold {fold}')
    all_values = np.concatenate(all_fold_labels + all_fold_preds)
    min_val = np.min(all_values)
    max_val = np.max(all_values)
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='y=x')
    plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5)
    plt.axvline(x=threshold, color='r', linestyle='--', alpha=0.5, label=f'Босго = {threshold}')
    plt.xlabel('Бодит утга', fontsize=10)
    plt.ylabel('Таамагласан утга', fontsize=10)
    plt.title('Таамагласан ба бодит утгууд(Бүх Folds)', fontsize=12)
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)

    # 4. Synergy Score Distribution - Bottom right subplot
    plt.subplot(2, 2, 4)
    all_y = np.concatenate(all_fold_labels)
    all_preds = np.concatenate(all_fold_preds)
    bins = np.linspace(min(np.min(all_y), np.min(all_preds)) - 10, max(np.max(all_y), np.max(all_preds)) + 10, 60)
    plt.hist(all_y, bins=bins, alpha=0.6, color='blue', label='Бодит синергийн оноо')
    plt.hist(all_preds, bins=bins, alpha=0.6, color='red', label='Таамагласан синергийн оноо')
    plt.axvline(x=threshold, color='green', linestyle='--', label=f'Босго (= {threshold})')
    plt.xlabel('Синергийн оноо', fontsize=10)
    plt.ylabel('Давтамж', fontsize=10)
    plt.title('Синергийн онооны тархалт (Бүх Folds)', fontsize=12)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)

    plt.figtext(
        0.5, 0.01,
        "Ерөнхий дундаж үзүүлэлтүүд | "
        f"AUC: {mean_auc:.3f} | "
        f"MSE: {((all_preds - all_y) ** 2).mean():.3f} | "
        f"Нарийвчлал: {np.mean([m['accuracy'] for m in all_fold_metrics if 'accuracy' in m]):.3f} | "
        f"Тэнцвэртэй нарийвчлал: {np.mean([m['balanced_accuracy'] for m in all_fold_metrics if 'balanced_accuracy' in m]):.3f}\n"
        f"Үнэн зөв байдал: {np.mean([m['precision'] for m in all_fold_metrics if 'precision' in m]):.3f} | "
        f"Мэдрэмж: {np.mean([m['sensitivity'] for m in all_fold_metrics if 'sensitivity' in m]):.3f} | "
        f"Тусгайлаг чанар: {np.mean([m['specificity'] for m in all_fold_metrics if 'specificity' in m]):.3f}\n",
        ha='center', bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=10
    )

    plt.suptitle('Бүх нэгтгэсэн графууд (Бүх Folds)', fontsize=16)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    output_file = "results/all_folds_combined.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Combined all folds plot saved: {output_file}")

# Add this after your imports and before the main loop
def create_combined_visualization(i_test_fold, y, pred_scores_mean, threshold=30):
    plt.figure(figsize=(18, 10))
    
    # Convert data to numpy arrays if they aren't already
    y_np = y.numpy() if hasattr(y, 'numpy') else y
    pred_np = pred_scores_mean.numpy() if hasattr(pred_scores_mean, 'numpy') else pred_scores_mean
    
    # Create binary labels using the threshold
    binary_true = (y_np > threshold).astype(int)
    
    # ROC Curve - Top left subplot
    plt.subplot(2, 2, 1)
    fpr, tpr, _ = roc_curve(binary_true, pred_np)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC муруй (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('1 - Хуурамч эерэгийн хувь (False Positive Rate)', fontsize=10)
    plt.ylabel('Зөв эерэг чанар (True Positive Rate)', fontsize=10)
    plt.title(f'ROC муруй', fontsize=12)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    # PR Curve - Top right subplot
    plt.subplot(2, 2, 2)
    precision, recall, _ = precision_recall_curve(binary_true, pred_np)
    pr_auc = average_precision_score(binary_true, pred_np)
    
    # Calculate baseline (No skill line - prevalence of positive class)
    baseline = sum(binary_true) / len(binary_true)
    
    plt.plot(recall, precision, color='red', lw=2, label=f'PR муруй (AP = {pr_auc:.3f})')
    plt.axhline(y=baseline, color='gray', linestyle='--', label=f'Baseline ({baseline:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Мэдрэмтгий чанар (Recall)', fontsize=10)
    plt.ylabel('Нарийвчлал (Precision)', fontsize=10)
    plt.title(f'Нарийвчлал-Мэдрэмтгий чанар муруй', fontsize=12)
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    
    # Synergy Score Distribution - Bottom subplot (full width)
    plt.subplot(2, 1, 2)
    
    # Create bins for the histogram
    bins = np.linspace(min(np.min(y_np), np.min(pred_np)) - 10, 
                       max(np.max(y_np), np.max(pred_np)) + 10, 80)
    
    # True synergy score distribution
    plt.hist(y_np, bins=bins, alpha=0.6, color='blue', label='Бодит синергийн оноо')
    
    # Predicted synergy score distribution
    plt.hist(pred_np, bins=bins, alpha=0.6, color='red', label='Таамагласан синергийн оноо')
    
    # Add vertical line at threshold
    plt.axvline(x=threshold, color='green', linestyle='--', 
              label=f'Босго (= {threshold})')
    
    plt.xlabel('Синергийн оноо', fontsize=12)
    plt.ylabel('Давтамж', fontsize=12)
    plt.title(f'Бодит ба таамагласан синергийн оноонуудын тархалт', fontsize=14)
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Calculate performance metrics for the information block
    accuracy = accuracy_score(binary_true, (pred_np > threshold).astype(int))
    balanced_acc = balanced_accuracy_score(binary_true, (pred_np > threshold).astype(int))
    precision_val = precision_score(binary_true, (pred_np > threshold).astype(int), zero_division=0)
    sensitivity = recall_score(binary_true, (pred_np > threshold).astype(int), zero_division=0)
    specificity = recall_score((y_np <= threshold).astype(int), (pred_np <= threshold).astype(int), zero_division=0)
    mse = ((pred_np - y_np) ** 2).mean()
    
    # Add explanatory text on the figure
    plt.figtext(0.5, 0.02,
               f"Тест Fold {i_test_fold} | ROC AUC: {roc_auc:.3f} | PR AUC: {pr_auc:.3f} | MSE: {mse:.3f}\n"
               f"Нарийвчлал: {accuracy:.3f} | Тэнцвэртэй нарийвчлал: {balanced_acc:.3f} | "
               f"Мэдрэмж: {sensitivity:.3f} | Тусгайлаг чанар: {specificity:.3f}\n"
               "Тайлбар: Синергийн оноо > 0 нь синергист нөлөө үзүүлнэ, > 30 нь өндөр синергитэй (дээд 10%)",
               ha='center', bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=10)
    
    # Overall title
    plt.suptitle(f'Синергийн таамаглалын дүн шинжилгээ - Тест Fold {i_test_fold}', fontsize=16)
    
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    
    # Save the figure
    output_file = f"results/combined_auc_synergy_fold_{i_test_fold}.png"
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Нэгтгэсэн AUC ба синергийн тархалтын зургийг хадгаллаа: {output_file}")

def create_overall_visualization(all_fold_labels, all_fold_preds):
    if not all_fold_labels or not all_fold_preds:
        print("No fold data available for overall visualization")
        return
        
    # Concatenate data from all folds
    all_y = np.concatenate(all_fold_labels)
    all_preds = np.concatenate(all_fold_preds)
    
    # Create the combined visualization using fold -1 to indicate this is overall
    create_combined_visualization(-1, all_y, all_preds)
    print("Overall visualization created: results/combined_auc_synergy_fold_-1.png")
# Файлуудын нэр дэх дугаарыг гаргах функц
def extract_model_number(filename):
    # Файлын нэр дэх моделийн дугаарыг гаргах
    try:
        parts = filename.split('_')
        for part in parts:
            if part.startswith('model'):
                return int(part[5:])
    except:
        return 999  # Дугаар олдохгүй бол хамгийн сүүлд байрлуулах
    return 999

all_fold_preds = []
all_fold_labels = []
all_fold_metrics = []

# Зураг хадгалах санг үүсгэх
os.makedirs("results", exist_ok=True)

# Тест эвхлэг бүрийг боловсруулах
for i_test_fold in range(5):  # 0-4 тест эвхлэгүүдийг шалгах
    print(f"\nТест Folds {i_test_fold}-г боловсруулах")
    
    # Тест өгөгдлийн файлыг олох
    test_data_path = os.path.join(data_dir, f"test_data_fold_{i_test_fold}.p")
    
    if not os.path.exists(test_data_path):
        print(f"Тест өгөгдлийн файл олдсонгүй: {test_data_path}")
        continue
        
    print(f"Тест өгөгдлийг ачаалж байна: {test_data_path}")
    
    # Тест өгөгдлийг ачаалах
    try:
        with open(test_data_path, 'rb') as file:
            X, y = pickle.load(file)
            print(f"{len(X)} дээжтэй тест өгөгдлийг амжилттай ачааллаа")
    except Exception as e:
        print(f"Тест өгөгдөл ачаалахад алдаа гарлаа: {e}")
        continue
    
    # Энэ тест эвхлэгт тохирох моделийн замуудыг олох
    fold_model_paths = [f for f in model_files if f"test_fold_{i_test_fold}" in f]
    print(f"Тест Fold {i_test_fold}-д зориулсан {len(fold_model_paths)} модель олдлоо")
    
    if not fold_model_paths:
        print(f"Тест Fold {i_test_fold}-д зориулсан модель олдсонгүй, алгасаж байна...")
        continue
    
    # Моделийн файлуудыг сургалтын дугаараар эрэмбэлэх
    fold_model_paths.sort(key=extract_model_number)
    
    # Моделийг үнэлэх
    overall_pred_scores = None
    all_model_predictions = []  # Store predictions from each model separately
    individual_mse_values = []  # Store individual MSE values
    mse_combined_history = []
    mse_history = []
    model_names = []  # Store model names for better debugging
    
    print(f"\nНийт {len(fold_model_paths)} модель файл олдлоо:")
    for i, model_file in enumerate(fold_model_paths):
        print(f"  {i+1}. {model_file}")
    
    # Моделийн файлуудыг сорт хийх (нэрээр нь)
    fold_model_paths.sort()
    
    for model_file in fold_model_paths:
        model_path = os.path.join(model_dir, model_file)
        print(f"\nМоделийг үнэлж байна: {model_file}")
        try:
            model = torch.load(model_path, weights_only=False)
            model.eval()
            
            # Save model name for reference
            model_names.append(model_file)
            
            # Get predictions from this model
            with torch.no_grad():  # Prevent gradient calculation for evaluation
                pred_scores = model(X)
                pred_scores = pred_scores.detach()
            
            # Store this model's predictions
            all_model_predictions.append(pred_scores.clone())
            
            # Calculate individual model MSE
            mse = ((pred_scores[:, 0] - y) ** 2).mean()
            individual_mse_values.append(mse.item())
            mse_history.append(mse.item())
            
            print(f"Модель дугаар {len(all_model_predictions)}, MSE: {mse.item():.4f}")
            
            # Update ensemble predictions with simple averaging
            if overall_pred_scores is None:
                overall_pred_scores = pred_scores.clone()
            else:
                # Use proper ensemble averaging (simple mean of all predictions)
                ensemble_preds = torch.stack([p[:, 0] for p in all_model_predictions], dim=0)
                overall_mean = ensemble_preds.mean(dim=0).unsqueeze(1)
                overall_pred_scores = overall_mean
            
            # Calculate ensemble MSE after adding this model
            mse_combined = ((overall_pred_scores[:, 0] - y) ** 2).mean()
            mse_combined_history.append(mse_combined.item())
            
            print(f"Тус модел MSE: {mse.item():.4f}")
            print(f"Ансамбль MSE (нэмсний дараа): {mse_combined.item():.4f}")
            
            # Compare best individual model vs ensemble
            best_individual_idx = np.argmin(individual_mse_values)
            best_individual_mse = individual_mse_values[best_individual_idx]
            print(f"Хамгийн сайн тус модел ({model_names[best_individual_idx]}): MSE = {best_individual_mse:.4f}")
            
            del model
            
        except Exception as e:
            print(f"Моделийн алдаа {model_file}: {e}")
            import traceback
            traceback.print_exc()
            
        except Exception as e:
            print(f"Моделийн алдаа {model_file}: {e}")
    
    # Хэрвээ таамаглал байгаа бол үр дүнг дүрслэх
    if overall_pred_scores is not None:
        # Таамаглалын босго
        threshold = 30
        pred_scores_mean = overall_pred_scores[:, 0]  # Шууд хэмжээсийг ашиглах
        predicted_labels = (pred_scores_mean > threshold).int()
                # Calculate R² and Pearson r
        r2 = r2_score(y.numpy(), pred_scores_mean.numpy())
        r_pearson, _ = pearsonr(y.numpy(), pred_scores_mean.numpy())

        # Ангиллын хэмжүүрүүдийг тооцоолох
        try:
            roc_auc = roc_auc_score((y > threshold).int(), pred_scores_mean)
            pr_auc = average_precision_score((y > threshold).int(), pred_scores_mean)
            acc = accuracy_score((y > threshold).int(), predicted_labels)
            bacc = balanced_accuracy_score((y > threshold).int(), predicted_labels)
            precision = precision_score((y > threshold).int(), predicted_labels, zero_division=0)
            sensitivity = recall_score((y > threshold).int(), predicted_labels, zero_division=0)
            specificity = recall_score((y <= threshold).int(), (pred_scores_mean <= threshold).int(), zero_division=0)
            kappa = cohen_kappa_score((y > threshold).int(), predicted_labels)

            print("\nГүйцэтгэлийн хэмжүүрүүд:")
            print(f"ROC AUC: {roc_auc:.4f}")
            print(f"PR AUC: {pr_auc:.4f}")
            print(f"Нарийвчлал: {acc:.4f}")
            print(f"Тэнцвэртэй нарийвчлал: {bacc:.4f}")
            print(f"Үнэн зөв байдал: {precision:.4f}")
            print(f"Мэдрэмж (TPR): {sensitivity:.4f}")
            print(f"Тусгай байдал (TNR): {specificity:.4f}")
            print(f"Cohen-ийн Kappa: {kappa:.4f}")
            
            # Метрикуудыг хадгалах
            fold_metrics = {
                'fold': i_test_fold,
                'roc_auc': roc_auc,
                'pr_auc': pr_auc,
                'accuracy': acc,
                'balanced_accuracy': bacc,
                'precision': precision,
                'sensitivity': sensitivity,
                'specificity': specificity,
                'kappa': kappa,
                'mse': mse_combined.item()  
            }
            all_fold_metrics.append(fold_metrics)
        
        except Exception as e:
            print(f"Метрик тооцоолоход алдаа гарлаа: {e}")
            fold_metrics = {
                'fold': i_test_fold,
                'mse': mse_combined.item() if mse_combined_history else float('nan')
            }
            all_fold_metrics.append(fold_metrics)

        # 1. Prediction scatter plot - Тусдаа зураг
        plt.figure(figsize=(10, 8))
        plt.scatter(y.numpy(), pred_scores_mean.numpy(), alpha=0.7, color='royalblue')
        plt.xlabel('Бодит утгууд', fontsize=12)
        plt.ylabel('Таамагласан утгууд', fontsize=12)
        plt.title(f'Тест Fold {i_test_fold}-ийн таамаглал', fontsize=14)
        plt.grid(True, alpha=0.3)

        # Identity line (y=x)
        min_val = min(min(y.numpy()), min(pred_scores_mean.numpy()))
        max_val = max(max(y.numpy()), max(pred_scores_mean.numpy()))
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='y=x')

        # Босго шугамуудыг нэмэх
        plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5, label=f'Босго = {threshold}')
        plt.axvline(x=threshold, color='r', linestyle='--', alpha=0.5)

        # Метрикийн текстийг зураг дээр нэмэх (right-bottom)
        metrics_text = f"R²: {r2:.4f}\nPearson r: {r_pearson:.4f}"
        plt.legend()
        plt.gcf().text(0.98, 0.05, metrics_text, fontsize=10, bbox=dict(facecolor='white', alpha=0.8), ha='right', va='bottom')

        # Зургийг хадгалах
        output_file = f"results/predictions_fold_{i_test_fold}.png"
        plt.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Таамаглалын зургийг хадгаллаа: {output_file}")
        
    # Modified section for creating reversed MSE graph
    # This should replace the "2. MSE history - Тусдаа зураг" section in your code

    # 2. MSE history - Тусдаа зураг (Better visualization approach)
    if mse_history:
        plt.figure(figsize=(12, 8))
        
        # First, gather the performance data
        model_performances = []
        for i, (mse_i, model_name) in enumerate(zip(mse_history, model_names)):
            model_performances.append({
                'index': i+1,  # Original model index (for reference)
                'mse': mse_i,
                'model_name': model_name
            })
        
        # Sort models by performance (from worst to best - highest MSE to lowest)
        model_performances.sort(key=lambda x: x['mse'], reverse=True)
        
        # Create new arrays for plotting
        sorted_indices = [p['index'] for p in model_performances]
        sorted_mse = [p['mse'] for p in model_performances]
        
        # Calculate cumulative ensemble MSE (starting with worst model)
        
        cumulative_mse = []
        current_ensemble = []
        
        
        for i, perf in enumerate(model_performances):
            original_idx = perf['index'] - 1  # Convert to 0-indexed
            current_ensemble.append(all_model_predictions[original_idx])
            
            # Calculate ensemble prediction (average of all models so far)
            ensemble_preds = torch.stack([p[:, 0] for p in current_ensemble], dim=0)
            ensemble_mean = ensemble_preds.mean(dim=0)
            
            # Calculate MSE for this ensemble
            ensemble_mse = ((ensemble_mean - y) ** 2).mean().item()
            cumulative_mse.append(ensemble_mse)
        
        # Plot individual model MSE values (sorted from worst to best)
        x_values = range(1, len(sorted_mse) + 1)
        plt.plot(x_values, sorted_mse, 'o-', label='Тус тусдаа модел', color='blue', linewidth=2)
        
        # Plot ensemble MSE values (showing improvement as better models are added)
        plt.plot(x_values, cumulative_mse, 'o-', label='Ансамбль', color='red', linewidth=2)
        
        # Highlight best individual model
        best_model_idx = len(sorted_mse) - 1  # Last model in sorted array is best
        best_model_mse = sorted_mse[best_model_idx]
        plt.axhline(y=best_model_mse, color='green', linestyle='--', 
                label=f'Шилдэг модел (#{model_performances[best_model_idx]["index"]}, MSE={best_model_mse:.2f})')
        
        # Highlight best model with star marker
        plt.plot(best_model_idx+1, best_model_mse, 'g*', markersize=15)
        
        # Annotate each point with original model index and MSE value
        for i, (mse_i, mse_c) in enumerate(zip(sorted_mse, cumulative_mse)):
            original_index = model_performances[i]['index']
            plt.annotate(f'{original_index}: {mse_i:.1f}', 
                    xy=(i+1, mse_i), 
                    xytext=(0, 10),
                    textcoords='offset points',
                    ha='center')
            plt.annotate(f'{i+1}: {mse_c:.1f}', 
                    xy=(i+1, mse_c), 
                    xytext=(0, -20),
                    textcoords='offset points',
                    ha='center')
        
        plt.legend(fontsize=12, loc='best')
        plt.title(f'Tест Fold {i_test_fold}-ийн MSE харьцуулалт (Сайжруулсан)', fontsize=14)
        plt.xlabel('Загварын дугаар (MSE-ээр эрэмбэлсэн)', fontsize=12)
        plt.ylabel('MSE (Алдааны дундаж квадрат)', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(x_values)
        
        # Add visual indicator of model order (worst to best)
        plt.figtext(0.5, 0.95, 'Муу загвараас → Сайн загвар руу', ha='center', 
                bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=12)
        
        # Add suggestions and analysis as text
        analysis_text = []
        
        # Check if ensemble is better than best individual
        if cumulative_mse[-1] < best_model_mse:
            analysis_text.append("✓ Ансамбль нь шилдэг тус моделиос илүү үр дүнтэй байна")
        else:
            analysis_text.append("✗ Ансамбль нь шилдэг тус моделиас үр дүнгүй байна")
        
        # Call the combined visualization function
        create_combined_visualization(i_test_fold, y, pred_scores_mean)
        
        # Find best ensemble configuration
        best_ensemble_idx = np.argmin(cumulative_mse)
        best_ensemble_models = [model_performances[i]['index'] for i in range(best_ensemble_idx+1)]
        analysis_text.append(f"→ Шилдэг ансамбль: {best_ensemble_models} моделийг ашиглах")
        
        plt.figtext(0.5, 0.01, '\n'.join(analysis_text), ha='center', 
                bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=11)
        
        output_file = f"results/mse_sorted_fold_{i_test_fold}.png"
        plt.savefig(output_file, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"Сайжруулсан MSE зургийг хадгаллаа: {output_file}")
        if overall_pred_scores is not None:
            # Create binary labels using the threshold (30)
            threshold = 30  # Based on paper: synergy scores > 30 are highly synergistic (top 10%)
            binary_true = (y > threshold).int().numpy()
            pred_scores_for_curves = pred_scores_mean.numpy()
            
            plt.figure(figsize=(15, 7))
            
            # ROC Curve - Left subplot
            plt.subplot(1, 2, 1)
            fpr, tpr, _ = roc_curve(binary_true, pred_scores_for_curves)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('1 - Тусгайлаг чанар (False Positive Rate)', fontsize=10)
            plt.ylabel('Мэдрэмтгий чанар (True Positive Rate)', fontsize=10)
            plt.title(f'ROC муруй - Тест Fold {i_test_fold}', fontsize=12)
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            
            # PR Curve - Right subplot
            plt.subplot(1, 2, 2)
            precision, recall, _ = precision_recall_curve(binary_true, pred_scores_for_curves)
            pr_auc = average_precision_score(binary_true, pred_scores_for_curves)
            
            # Calculate baseline (No skill line - prevalence of positive class)
            baseline = sum(binary_true) / len(binary_true)
            
            plt.plot(recall, precision, color='red', lw=2, label=f'PR curve (AP = {pr_auc:.3f})')
            plt.axhline(y=baseline, color='gray', linestyle='--', label=f'Baseline ({baseline:.3f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Мэдрэмтгий чанар (Recall)', fontsize=10)
            plt.ylabel('Нарийвчлал (Precision)', fontsize=10)
            plt.title(f'Нарийвчлал-Мэдрэмтгий чанар муруй - Тест Fold {i_test_fold}', fontsize=12)
            plt.legend(loc="lower left")
            plt.grid(alpha=0.3)
            
            # Add statistical context to interpret the curves
            plt.figtext(0.5, 0.01, 
                    f"Тайлбар: AUC = 1.0 бол төгс таамаглал, AUC = 0.5 бол санамсаргүй таамаглал\n"
                    f"Эерэг ангилал (Өндөр синерги): Синергийн оноо > {threshold}\n"
                    f"Эерэг дээжийн хувь: {baseline:.1%}", 
                    ha='center', bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=10)
            
            plt.tight_layout(rect=[0, 0.05, 1, 0.95])
            
            # Save the figure
            output_file = f"results/auc_curves_fold_{i_test_fold}.png"
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"AUC зургийг хадгаллаа: {output_file}")

            # Synergy Score Distribution Visualization
            plt.figure(figsize=(12, 8))
            
            # Create bins for the histogram
            bins = np.linspace(-100, 200, 100)  # Adjust range based on your actual data
            
            # True synergy score distribution
            plt.hist(y.numpy(), bins=bins, alpha=0.6, color='blue', label='Бодит синергийн оноо')
            
            # Predicted synergy score distribution
            plt.hist(pred_scores_mean.numpy(), bins=bins, alpha=0.6, color='red', label='Таамагласан синергийн оноо')
            
            # Add vertical line at threshold
            plt.axvline(x=threshold, color='green', linestyle='--', 
                    label=f'Босго (= {threshold})')
            
            plt.xlabel('Синергийн оноо', fontsize=12)
            plt.ylabel('Давтамж', fontsize=12)
            plt.title(f'Бодит ба таамагласан синергийн оноонуудын тархалт - Тест Fold {i_test_fold}', fontsize=14)
            plt.legend()
            plt.grid(alpha=0.3)
            
            # Add notes about synergy scores
            plt.figtext(0.5, 0.01,
                    "Тайлбар: Синергийн оноо > 0 нь синергист нөлөө үзүүлнэ\n"
                    f"Синергийн оноо > {threshold} нь өндөр синергитэй (дээд 10%)\n"
                    "Сөрөг оноо нь антагонист эсвэл нэмэх нөлөөтэй",
                    ha='center', bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=10)
            
            plt.tight_layout(rect=[0, 0.05, 1, 0.95])
            
            # Save the figure
            output_file = f"results/synergy_distribution_fold_{i_test_fold}.png"
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"Синергийн тархалтын зургийг хадгаллаа: {output_file}")
        # 3. Combined visualization (prediction & MSE) - Нэгтгэсэн зураг
        if mse_history:
            plt.figure(figsize=(16, 10))
            
            # Дэд зураг 1: Таамаглал
            plt.subplot(1, 2, 1)
            plt.scatter(y.numpy(), pred_scores_mean.numpy(), alpha=0.7, color='royalblue')
            plt.xlabel('Бодит утгууд', fontsize=12)
            plt.ylabel('Таамагласан утгууд', fontsize=12)
            plt.title(f'Таамаглал', fontsize=14)
            plt.grid(True, alpha=0.3)
            
            # Identity line
            plt.plot([min_val, max_val], [min_val, max_val], 'k--')
            
            # Босго шугамууд
            plt.axhline(y=threshold, color='r', linestyle='--', alpha=0.5)
            plt.axvline(x=threshold, color='r', linestyle='--', alpha=0.5)
            
            # Дэд зураг 2: MSE явц
            plt.subplot(1, 2, 2)
            x_values = range(1, len(mse_history) + 1)
            
            plt.plot(x_values, mse_history, 'o-', label='Тус тусдаа модел', color='blue')
            plt.plot(x_values, mse_combined_history, 'o-', label='Ансамбль', color='red')
            
            plt.legend(fontsize=10)
            plt.title(f'MSE явц', fontsize=14)
            plt.xlabel('Нэмэгдсэн моделийн тоо', fontsize=12)
            plt.ylabel('MSE', fontsize=12)
            plt.grid(True, alpha=0.3)
            plt.xticks(x_values)
            
            # Ерөнхий гарчиг
            plt.suptitle(f'Тест Fold {i_test_fold} - Таамаглал ба MSE явц', fontsize=16)
            
            # Метрикийн текстийг зураг дээр нэмэх
            plt.figtext(0.5, 0.01, metrics_text, fontsize=10, ha='center', 
                      bbox=dict(facecolor='white', alpha=0.8))
            
            plt.tight_layout(rect=[0, 0.05, 1, 0.95])
            
            # Нэгтгэсэн зургийг хадгалдах
            output_file = f"results/combined_fold_{i_test_fold}.png"
            plt.savefig(output_file, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"Нэгтгэсэн зургийг хадгаллаа: {output_file}")

        # Таамаглал ба жинхэнэ утгуудыг хадгалах
        all_fold_preds.append(pred_scores_mean.numpy())
        all_fold_labels.append(y.numpy())

# === Utility to load cell line names from labels.csv ===
def get_cell_lines_for_fold(fold_idx, data_dir):
    """
    Returns the cell line names for the given test fold.
    Assumes labels.csv has a 'cell_line' column and is in data_dir.
    """
    labels_path = os.path.join(data_dir, "labels.csv")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"labels.csv not found in {data_dir}")
    labels_df = pd.read_csv(labels_path)
    # If your test_data_fold_{i}.p files store indices, you can use those to select rows
    test_data_path = os.path.join(data_dir, f"test_data_fold_{fold_idx}.p")
    with open(test_data_path, 'rb') as file:
        X, y = pickle.load(file)
    # If X is a numpy array or torch tensor, assume order matches labels.csv after splitting
    # If you have indices saved, use them. Otherwise, you may need to adapt this logic.
    # Here, we assume labels.csv is in the same order as test_data_fold_{i}.p
    # and that each row in X/y corresponds to a row in labels.csv.
    # If not, you must adapt this to your split logic.
    # If labels.csv has more rows than X, you may need to use indices.
    # For now, just take the first len(X) rows for this fold.
    cell_lines = labels_df['cell_line'].values[:len(X)]
    return cell_lines

# --- Collect all cell lines for all folds ---
all_fold_cell_lines = []
for i_test_fold in range(5):
    try:
        cell_lines = get_cell_lines_for_fold(i_test_fold, data_dir)
        all_fold_cell_lines.append(cell_lines)
    except Exception as e:
        print(f"Cell line нэрсийг ачаалахад алдаа гарлаа (fold {i_test_fold}): {e}")
        all_fold_cell_lines.append(np.array(["Unknown"] * len(all_fold_labels[i_test_fold])) if i_test_fold < len(all_fold_labels) else np.array([]))

# After all_fold_labels and all_fold_preds are filled, add:
all_cell_lines = np.concatenate(all_fold_cell_lines)
# Now the Pearson r by cell line code will work as intended.

# Final summary section - Add this at the end of the script
print("\n\n===== ХУРААНГУЙ ДҮГНЭЛТ =====")

if all_fold_metrics:
    # Calculate overall metrics across folds
    avg_metrics = {key: [] for key in all_fold_metrics[0].keys() if key != 'fold'}
    
    for metrics in all_fold_metrics:
        for key in avg_metrics.keys():
            if key in metrics and not np.isnan(metrics[key]):
                avg_metrics[key].append(metrics[key])
    
    # Print average metrics
    print("\nБүх Fold -уудын дундаж метрикууд:")
    for key, values in avg_metrics.items():
        if values:  # Check if the list is not empty
            avg_value = sum(values) / len(values)
            print(f"{key}: {avg_value:.4f}")
    
    # Create a final summary visualization
    plt.figure(figsize=(15, 10))
    
    # MSE across folds
    plt.subplot(2, 2, 1)
    fold_numbers = [m['fold'] for m in all_fold_metrics]
    mse_values = [m.get('mse', float('nan')) for m in all_fold_metrics]
    mse_values = [m for m in mse_values if not np.isnan(m)]

    if mse_values:
        plt.bar(fold_numbers, mse_values, color='lightblue')
        plt.axhline(y=sum(mse_values)/len(mse_values), color='red', linestyle='--', 
                  label=f'Дундаж MSE: {sum(mse_values)/len(mse_values):.2f}')
        plt.xlabel('Test Fold')
        plt.ylabel('MSE')
        plt.title('Fold MSE харьцуулалт')
        plt.legend()
        plt.grid(alpha=0.3)
    
    # ROC AUC across folds
    plt.subplot(2, 2, 2)
    roc_values = [m.get('roc_auc', float('nan')) for m in all_fold_metrics]
    roc_values = [r for r in roc_values if not np.isnan(r)]

    if roc_values:
        plt.bar(fold_numbers, roc_values, color='lightgreen')
        plt.axhline(y=sum(roc_values)/len(roc_values), color='red', linestyle='--', 
                  label=f'Дундаж ROC AUC: {sum(roc_values)/len(roc_values):.2f}')
        plt.xlabel('Test Fold')
        plt.ylabel('ROC AUC')
        plt.title('Fold ROC AUC харьцуулалт')
        plt.legend()
        plt.grid(alpha=0.3)
    
    # Combined metrics
    plt.subplot(2, 1, 2)
    metrics_to_plot = ['accuracy', 'balanced_accuracy', 'precision', 'sensitivity', 'specificity']
    metric_values = {metric: [] for metric in metrics_to_plot}
    
    # Collect values for each metric
    for fold in fold_numbers:
        for metric in metrics_to_plot:
            fold_metrics = next((m for m in all_fold_metrics if m['fold'] == fold), None)
            if fold_metrics and metric in fold_metrics and not np.isnan(fold_metrics[metric]):
                metric_values[metric].append(fold_metrics[metric])
            else:
                metric_values[metric].append(0)
    
    # Plot combined metrics
    bar_width = 0.15
    index = np.arange(len(fold_numbers))
    colors = ['blue', 'green', 'orange', 'purple', 'brown']
    
    for i, (metric, values) in enumerate(metric_values.items()):
        if values:
            plt.bar(index + i*bar_width, values, bar_width, 
                  label=metric, color=colors[i % len(colors)])
    
    plt.xlabel('Test fold')
    plt.ylabel('Метрикийн утга')
    plt.title('Fold ангиллын метрикууд')
    plt.xticks(index + bar_width*2, fold_numbers)
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("results/overall_summary.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("Ерөнхий хураангуй зургийг хадгаллаа: results/overall_summary.png")

# Plot final analysis of ensemble vs individual models
if len(all_fold_preds) > 0:
    plt.figure(figsize=(10, 8))
    
    # Calculate average MSE for each fold
    fold_avg_mses = []
    best_models = []
    
    for fold_metrics in all_fold_metrics:
        fold = fold_metrics['fold']
        mse = fold_metrics.get('mse', float('nan'))
        if not np.isnan(mse):
            fold_avg_mses.append((fold, mse))
    
    if fold_avg_mses:
        # Sort folds by performance
        fold_avg_mses.sort(key=lambda x: x[1])
        
        # Plot sorted MSE values
        folds = [f[0] for f in fold_avg_mses]
        mses = [f[1] for f in fold_avg_mses]
        
        plt.bar(folds, mses, color='skyblue')
        plt.axhline(y=sum(mses)/len(mses), color='red', linestyle='--', 
                  label=f'Дундаж MSE: {sum(mses)/len(mses):.2f}')
        
        plt.xlabel('Тест Fold', fontsize=12)
        plt.ylabel('MSE', fontsize=12)
        plt.title('Fold -уудын эцсийн MSE', fontsize=14)
        plt.legend()
        plt.grid(alpha=0.3)
        
        # Add recommendations
        best_fold = fold_avg_mses[0][0]
        worst_fold = fold_avg_mses[-1][0]
        
        message = [
            f"Хамгийн сайн Fold: {best_fold} (MSE: {fold_avg_mses[0][1]:.2f})",
            f"Хамгийн муу Fold: {worst_fold} (MSE: {fold_avg_mses[-1][1]:.2f})",
            f"Ерөнхий ажиглалт: "
        ]
        
        # Check if there's high variance between folds
        mse_std = np.std(mses)
        mse_mean = np.mean(mses)
        if mse_std / mse_mean > 0.2:  # High variance if CV > 20%
            message.append("✗ Өндөр хэлбэлзэл: Fold хооронд их ялгаа байна")
        else:
            message.append("✓ Тогтвортой: Fold хооронд их ялгаа байхгүй")
        
        # Check if ensemble is beneficial
        ensemble_better_count = sum(1 for metrics in all_fold_metrics 
                                   if metrics.get('ensemble_better', False))
        
        if ensemble_better_count > len(all_fold_metrics) / 2:
            message.append("✓ Ансамбль нь ашигтай: Ихэнх Fold ансамбль нь дангаар сайн ажиллаж байна")
        else:
            message.append("✗ Ансамбль нь ашиггүй: Ихэнх Fold дангаар нь сайн ажиллаж байна")
        
        plt.figtext(0.5, 0.01, '\n'.join(message), ha='center', 
                  bbox=dict(facecolor='lightyellow', alpha=0.8), fontsize=11)
        
        plt.savefig("results/final_fold_comparison.png", dpi=200, bbox_inches='tight')
        plt.close()
        print("Эцсийн харьцуулалт зургийг хадгаллаа: results/final_fold_comparison.png")
    
    # At the end of your script, right before the final print statement:
if all_fold_labels and all_fold_preds:
    create_all_folds_visualization(all_fold_labels, all_fold_preds, [m['fold'] for m in all_fold_metrics])
    # Create an overall visualization with data from all folds
if all_fold_labels and all_fold_preds:
    create_overall_visualization(all_fold_labels, all_fold_preds)
print("\nМоделийн үнэлгээ дууслаа!")

# --- NEW: 6-in-1 summary of per-fold MSE plots and integrated MSE history (all line plots) ---
plt.figure(figsize=(18, 12))

# 1-5: Load and show each fold's MSE plot
for i in range(5):
    img_path = f"results/mse_sorted_fold_{i}.png"
    plt.subplot(2, 3, i+1)
    img = mpimg.imread(img_path)
    plt.imshow(img)
    plt.axis('off')
    plt.title(f'Fold {i} MSE')

# 6: Show the integrated MSE history line plot

plt.tight_layout()
plt.savefig("results/mse_sorted_all_folds_6in1.png", dpi=200)
plt.close()
print("6-in-1 MSE summary saved: results/mse_sorted_all_folds_6in1.png")

# --- Pearson r by Cell Line (Эд эсийн төрөл, Cell Line) ---

# Use exact cell line names as in your list, and robust tissue mapping
cell_line_to_tissue = {
    # Арьс
    "A2058": "Арьс", "A375": "Арьс", "HT-144": "Арьс", "RPMI-7951": "Арьс", "SK-MEL-30": "Арьс", "UACC-62": "Арьс",
    # Өндгөвч
    "A2780": "Өндгөвч", "CAOV-3": "Өндгөвч", "ES-2": "Өндгөвч", "OV-90": "Өндгөвч", "OVCAR-3": "Өндгөвч",
    "PA-1": "Өндгөвч", "SK-OV-3": "Өндгөвч", "UWB1_289": "Өндгөвч", "UWB1_289_BRCA1": "Өндгөвч",
    # Уушги
    "A427": "Уушги", "NCI-H1650": "Уушги", "NCI-H2122": "Уушги", "NCI-H23": "Уушги", "NCI-H460": "Уушги",
    "NCI-H520": "Уушги", "SK-MES-1": "Уушги",
    # Их гэдэс
    "COLO-320-DM": "Их гэдэс", "DLD-1": "Их гэдэс", "HCT-116": "Их гэдэс", "HT-29": "Их гэдэс", "LOVO": "Их гэдэс",
    "RKO": "Их гэдэс", "SW620": "Их гэдэс", "SW837": "Их гэдэс",
    # Хөх
    "EFM-192B": "Хөх", "KPL-1": "Хөх", "MDA-MB-436": "Хөх", "OCUB-M": "Хөх", "T47D": "Хөх", "ZR-75-1": "Хөх",
    # Түрүү булчирхай
    "VCAP": "Түрүү булчирхай", "LNCAP": "Түрүү булчирхай",
    # Хавирганы хальс
    "MSTO-211H": "Хавирганы хальс"
}

tissue_types = [
    "Арьс", "Өндгөвч", "Уушги", "Их гэдэс", "Хөх", "Түрүү булчирхай", "Хавирганы хальс"
]
color_palette = list(plt.cm.tab20.colors)
color_map = {t: color_palette[i] for i, t in enumerate(tissue_types)}
# Show "Хавирганы хальс" (MSTO-211H) as gray
color_map["Хавирганы хальс"] = "#888888"

if 'all_cell_lines' in locals() or 'all_cell_lines' in globals():
    all_y = np.concatenate(all_fold_labels)
    all_preds = np.concatenate(all_fold_preds)
    unique_cell_lines = []
    seen = set()
    for cl in all_cell_lines:
        if cl not in seen:
            unique_cell_lines.append(cl)
            seen.add(cl)

    pearson_r_by_cell = []
    for cell_line in unique_cell_lines:
        # Robust mapping: try direct, else try with -/_ replaced, else lower-case, else tissue = "Unknown"
        tissue = cell_line_to_tissue.get(cell_line)
        if tissue is None:
            # Try with - replaced by _, _ replaced by -, and lower-case
            alt_names = [
                cell_line.replace("-", "_"),
                cell_line.replace("_", "-"),
                cell_line.upper(),
                cell_line.lower()
            ]
            for alt in alt_names:
                tissue = cell_line_to_tissue.get(alt)
                if tissue:
                    break
            # Try ignoring case and all -/_ differences
            if tissue is None:
                for k in cell_line_to_tissue:
                    if k.replace("-", "").replace("_", "").lower() == cell_line.replace("-", "").replace("_", "").lower():
                        tissue = cell_line_to_tissue[k]
                        break
            if tissue is None:
                tissue = "Unknown"
        idx = np.where(np.array(all_cell_lines) == cell_line)[0]
        if len(idx) > 1:
            r, _ = pearsonr(all_y[idx], all_preds[idx])
            pearson_r_by_cell.append((cell_line, r, tissue))
        elif len(idx) == 1:
            pearson_r_by_cell.append((cell_line, np.nan, tissue))
        else:
            pearson_r_by_cell.append((cell_line, np.nan, tissue))

    # Color by tissue group, unknowns get gray
    bar_colors = [color_map.get(t, "#888888") for _, _, t in pearson_r_by_cell]

    plt.figure(figsize=(max(12, len(pearson_r_by_cell) * 0.5), 8))
    cell_names = [x[0] for x in pearson_r_by_cell]
    r_values = [x[1] for x in pearson_r_by_cell]
    tissues = [x[2] for x in pearson_r_by_cell]

    bars = plt.bar(cell_names, r_values, color=bar_colors)
    plt.ylabel("Пирсоны r", fontsize=14)
    plt.xlabel("Cell Line (Эсийн нэр)", fontsize=14)
    plt.title("Cell Line бүрээр Пирсоны r (Эд эсийн төрөлөөр)", fontsize=16)
    plt.xticks(rotation=90, fontsize=10)
    plt.ylim(-1, 1)
    # Legend: show gray for "Хавирганы хальс"
    handles = []
    for t in tissue_types:
        if t == "Хавирганы хальс":
            handles.append(plt.Rectangle((0,0),1,1, color="#888888"))
        else:
            handles.append(plt.Rectangle((0,0),1,1, color=color_map[t]))
    plt.legend(handles, tissue_types, title="Эд эсийн төрөл", bbox_to_anchor=(1.01, 1), loc='upper left')

    plt.tight_layout()
    plt.savefig("results/pearsonr_by_cell_line.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("Cell line бүрийн Пирсоны r-г хадгаллаа: results/pearsonr_by_cell_line.png")
else:
    print("all_cell_lines мэдээлэл байхгүй тул cell line бүрийн Пирсоны r-г зурж чадсангүй.")
# --- END ---