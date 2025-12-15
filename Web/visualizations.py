# visualizations.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import io

def create_heatmap(df):
    # Эмийн A болон эмийн B-ийн синерги оноогоор матриц үүсгэх
    pivot_df = df.pivot_table(
        values='predicted_synergy', 
        index='drugA', 
        columns='drugB', 
        aggfunc='mean'
    )
    # Давхардсангүй бүх эмийн нэрсийг авах
    unique_drugs = set(df['drugA'].unique()) | set(df['drugB'].unique())
    unique_drugs = sorted(list(unique_drugs))
    
    # Хоосон матриц үүсгэх
    synergy_matrix = pd.DataFrame(index=unique_drugs, columns=unique_drugs, dtype=float)
    synergy_matrix = synergy_matrix.fillna(0.0)  # Бүх утгыг 0-ээр эхлүүлэх
    
    # Матрицыг синерги оноогоор дүүргэх
    for _, row in df.iterrows():
        drug_a, drug_b = row['drugA'], row['drugB']
        # Тоон төрөлд хөрвүүлэх
        score = float(row['predicted_synergy'])
        synergy_matrix.loc[drug_a, drug_b] = score
        synergy_matrix.loc[drug_b, drug_a] = score  # Матрицыг тольдох
    
    # Дулааны зураг үүсгэх
    plt.figure(figsize=(12, 10))
    
    # Хоосон утгуудын маск үүсгэх (fillna хийсэн тул байх ёсгүй)
    mask = synergy_matrix.isnull()
    
    # Өнгөний палитр (хөх: сөрөг, улаан: эерэг)
    cmap = sns.diverging_palette(10, 220, as_cmap=True)
    
    # Тоон өгөгдөлд хөрвүүлэх
    numeric_matrix = synergy_matrix.astype(float)
    
    # Тоон өгөгдлөөр дулааны зураг үүсгэх
    sns.heatmap(numeric_matrix, mask=mask, cmap=cmap, center=0,
                vmin=-50, vmax=50, square=True, linewidths=.5, annot=False)
    
    plt.title("Эмийн хослолын синерги")
    plt.tight_layout()
    
    # Зургийг санах ойд хадгалах
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()
    
    return buf

def create_distribution_plot(df, cell_line_label="Бүгд"):
    """
    Синерги онооны тархалтын зураг үүсгэх.
    
    Параметрүүд:
        df: predicted_synergy багана агуулсан DataFrame
        cell_line_label: Эсийн өсгөврийн нэр (текст)
    
    Буцаах:
        Тархалтын зургийг агуулсан BytesIO buffer
    """
    plt.figure(figsize=(10, 6))
    
    # Тархалтын зураг (kdeplot) үүсгэх
    sns.kdeplot(df['predicted_synergy'], color='red', linewidth=2)
    
    # x-тэнхлэгийн хязгаарыг тохируулах
    plt.xlim(-300, 200)
    
    # Гарчигт эсийн өсгөврийн мэдээлэл нэмэх
    title = "Синерги оноогийн тархалт"
    if cell_line_label != "Бүгд":
        title += f" - {cell_line_label} эсийн өсгөвөр"
    
    plt.title(title)
    plt.xlabel("Bliss синерги оноо")
    plt.ylabel("Нягт")
    plt.grid(True)
    
    # x=0 дээр босоо шугам нэмэх
    plt.axvline(x=0, color='gray', linestyle='--')
    
    # Зургийг санах ойд хадгалах
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()
    
    return buf