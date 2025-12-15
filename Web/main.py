import asyncio
import nest_asyncio

# Patch the event loop for Streamlit
try:
    nest_asyncio.apply()
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())
    # Now import your other modules

import streamlit as st
import pandas as pd
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
import io 
from config import *
from data_loader import load_pickle, load_labels
from model_handler import load_model, safe_tensor_conversion
from visualizations import create_heatmap, create_distribution_plot
from components.data_tables import display_results_table
from components.plots import plot_top_synergies

# 1. Define cell line group mapping
CELL_LINE_GROUPS = {
    # Арьс
    "A2058": "Арьс", "A375": "Арьс", "HT144": "Арьс", "RPMI7951": "Арьс", "SKMEL30": "Арьс", "UACC62": "Арьс",
    # Өндгөвч
    "A2780": "Өндгөвч", "CAOV3": "Өндгөвч", "ES2": "Өндгөвч", "OV90": "Өндгөвч", "OVCAR3": "Өндгөвч",
    "PA1": "Өндгөвч", "SKOV3": "Өндгөвч", "UWB1289": "Өндгөвч", "UWB1289BRCA1": "Өндгөвч",
    # Уушги
    "A427": "Уушги", "NCI-H1650": "Уушги", "NCIH2122": "Уушги", "NCIH23": "Уушги", "NCIH460": "Уушги",
    "NCIH520": "Уушги", "SKMES1": "Уушги",
    # Их гэдэс
    "COLO320DM": "Бүдүүн гэдэс", "DLD1": "Бүдүүн гэдэс", "HCT116": "Бүдүүн гэдэс", "HT29": "Бүдүүн гэдэс", "LOVO": "Бүдүүн гэдэс",
    "RKO": "Бүдүүн гэдэс", "SW620": "Бүдүүн гэдэс", "SW837": "Бүдүүн гэдэс",
    # Хөх
    "EFM192B": "Хөх", "KPL1": "Хөх", "MDAMB436": "Хөх", "OCUBM": "Хөх", "T47D": "Хөх", "ZR751": "Хөх",
    # Түрүү булчирхай
    "LNCAP": "Түрүү булчирхай", "VCAP": "Түрүү булчирхай",
    # Хавирганы хальс (Pleura)
    "MSTO211H": "Хавирганы хальс (Pleura)",
    "MSTO-211H": "Хавирганы хальс (Pleura)"
}

@st.cache_data(show_spinner="Таамаглал гүйцэтгэж байна...")
def run_predictions():
    """Бүх тест эвхлэг дээр таамаглал гүйцэтгэх."""
    try:
        labels_df = load_labels()
        all_results = []
        
        for fold in range(5):
            test_data = load_pickle(TEST_DATA_PATHS[fold])
            model_file = os.path.join(MODEL_PATH, f"model_test_fold_{fold}.model")
            model = load_model(model_file)
            
            inputs = safe_tensor_conversion(test_data[0])
            
            with torch.no_grad():
                raw_preds = model(inputs).detach().cpu().numpy().flatten()
            
            fold_labels = labels_df[labels_df['fold'] == fold].copy()
            
            if len(raw_preds) != len(fold_labels):
                raw_preds = raw_preds[:len(fold_labels)]
                if len(raw_preds) != len(fold_labels):
                    st.warning(f"Таамаглалын тооны зөрүү {fold} эвхлэгт байна")
                    continue
            
            fold_labels['predicted_synergy'] = raw_preds
            all_results.append(fold_labels)
        
        return pd.concat(all_results, ignore_index=True)
    
    except Exception as e:
        st.error(f"Таамаглал бүтэлгүйтэв: {str(e)}")
        st.stop()

def main():
    st.set_page_config(
        page_title="DNN: Таамаглалын Хяналтын Самбар", 
        layout="wide",
        page_icon=""
    )
    
    # Гарчиг болон тайлбар
    st.title("DNN: Эмийн хослол таамааглах")
    st.markdown("""
    Гүн сургалт ашиглан хорт хавдрын эсрэг эмийн хослолуудын синергетик оноог урьдчилан таамагласан.
    Хорт хавдрын 39 эсийн өсгөвөр, 38 эмийн 22,000 гаруй дээж дээр сургалт явуулсан.
    """)
    
    # Таамаглал гүйцэтгэх
    df = run_predictions()
    
    # 2. Normalize cell_line for mapping and add group column
    def map_cell_group(cell_line):
        # Normalize: remove dashes, underscores, and uppercase for robust matching
        norm = cell_line.replace('-', '').replace('_', '').upper()
        for key in CELL_LINE_GROUPS:
            key_norm = key.replace('-', '').replace('_', '').upper()
            if norm == key_norm:
                return CELL_LINE_GROUPS[key]
        return "Бусад"
    df['cell_group'] = df['cell_line'].apply(map_cell_group)
    
    # Эмийн хослол багана үүсгэх
    df['Drug Pair'] = df['drugA'] + " + " + df['drugB']
    
    # Өгөгдлийн бүтцийг шалгах
    required_cols = {'drugA', 'drugB', 'true_synergy', 'predicted_synergy', 'cell_line'}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        st.error(f"Байхгүй багана: {missing}")
        st.stop()
    
    # Хажуугийн самбарын шүүлтүүрүүд үүсгэх
    st.sidebar.header("Шүүлтүүр")
    drug_names = sorted(set(df['drugA'].unique()) | set(df['drugB'].unique()))
    cell_lines = df['cell_line'].unique().tolist()
    
    # Сонголтын утгуудыг хэвлэх дебаг
    selected_cell_line = st.sidebar.selectbox(
        "Эсийн төрөл", 
        ["Бүгд"] + cell_lines
    )
    

    selected_drug = st.sidebar.selectbox(
        "Эм", 
        ["Бүгд"] + drug_names
    )
    
    
    # Шүүлтүүрүүдийг хэрэгжүүлэх
    filtered_df = df.copy()
    if selected_cell_line != "Бүгд":
        filtered_df = filtered_df[filtered_df['cell_line'] == selected_cell_line]
    if selected_drug != "Бүгд":
        filtered_df = filtered_df[
            (filtered_df['drugA'] == selected_drug) | 
            (filtered_df['drugB'] == selected_drug)
        ]
    
    # Тодорхой хослолын таамаглал
    st.subheader("Хайх")
    col1, col2 = st.columns(2)

    with col1:
        cell_line_options = sorted(df['cell_line'].unique())
        selected_cell = st.selectbox("Хорт хавдрын эсийн төрөл", cell_line_options)
        
    with col2:
        drug_options = sorted(set(df['drugA'].unique()) | set(df['drugB'].unique()))
        drug_a = st.selectbox("Эм А", drug_options)
        drug_b = st.selectbox("Эм Б", drug_options)

    if st.button("Синерги таамаглах"):
        # Үр дүнгээс тодорхой хослолыг хайх
        specific_combo = df[
            (df['cell_line'] == selected_cell) & 
            ((df['drugA'] == drug_a) & (df['drugB'] == drug_b) | 
             (df['drugA'] == drug_b) & (df['drugB'] == drug_a))
        ]
        
        if not specific_combo.empty:
            synergy_score = specific_combo['predicted_synergy'].iloc[0]
            st.metric("Таамагласан Синерги Оноо", f"{synergy_score:.4f}")
            
            # Тайлбар өгөх
            if synergy_score > 30:
                st.success("Хүчтэй синергетик нөлөө таамагласан")
            elif synergy_score > 10:
                st.info("Дунд зэргийн синергетик нөлөө таамагласан")
            elif synergy_score > 0:
                st.info("Сул синергетик нөлөө таамагласан") 
            else:
                st.warning("Синергетик нөлөө таамаглагдаагүй")
        else:
            st.error("Энэ тодорхой хослол өгөгдлийн сан дээр байхгүй байна")
    
    # Таамаглалын үр дүнг харуулах
    st.header("Таамаглалын үр дүн")
    
    # Богино статистик
    col1, col2, col3 = st.columns(3)
    # Always use only the first 22,737 rows for stats and table
    filtered_limited = filtered_df.head(22737)
    col1.metric("Нийт хослол", len(filtered_limited))
    col2.metric("Дундаж Синерги", f"{filtered_limited['predicted_synergy'].mean():.3f}")
    col3.metric("Шилдэг хослол", 
               f"{filtered_limited['predicted_synergy'].max():.3f}",
               help="Хамгийн өндөр таамагласан синерги оноо")
    
    # Үр дүнгийн хүснэгтийг харуулах
    # Add 'cell_group' (tissue/cancer type) as a visible column with a clear label
    display_results_table(
        filtered_limited.assign(
            cell_group=filtered_limited['cell_line'].apply(map_cell_group)
        ).rename(
            columns={'cell_group': 'Эсийн бүлэг'}
        )[
            ['Drug Pair', 'drugA', 'drugB', 'cell_line', 'Эсийн бүлэг', 'true_synergy', 'predicted_synergy']
        ]
    )
    
    # Татах товч
    st.download_button(
        "Бүрэн үр дүнг татах",
        data=filtered_limited.assign(
            cell_group=filtered_limited['cell_line'].apply(map_cell_group)
        )[
            ['Drug Pair', 'drugA', 'drugB', 'cell_line', 'cell_group', 'true_synergy', 'predicted_synergy']
        ].to_csv(index=False),
        file_name="синерги_таамаглал.csv",
        mime="text/csv"
    )
    
    # Дүрслэлийн табууд
    st.header("Өгөгдлийн дүрслэл")

    if not filtered_df.empty:
        tab1, tab2, tab3, tab4 = st.tabs(["Шилдэг синерги", "Хамгийн муу синерги", "Тархалт", "Корреляцийн зураг"])
        
        with tab1:
            top_n = st.slider("Харуулах шилдэг үр дүнгийн тоо", 5, 50, 10)
            top_df = filtered_df.nlargest(top_n, 'predicted_synergy')
            
            # Шилдэг хослолуудын хүснэгтийг харуулах
            st.write(f"### Шилдэг {top_n} эмийн хослол")
            st.dataframe(
                top_df[['Drug Pair', 'cell_line', 'cell_group', 'predicted_synergy']]
                .rename(columns={
                    'Drug Pair': 'Эмийн хослол',
                    'cell_line': 'Эсийн төрөл',
                    'cell_group': 'Бүлэг',
                    'predicted_synergy': 'Синерги оноо'
                })
                .style.format({'Синерги оноо': '{:.4f}'})
                .map(
                    lambda x: f'background-color: rgba(0, 128, 0, {min(1, max(0, x/30))})' 
                    if isinstance(x, (int, float)) else '',
                    subset=['Синерги оноо']
                ),
                hide_index=True
            )
            
            # Шилдэг синергиудын график үүсгэх, харуулах
            fig = plot_top_synergies(filtered_df, top_n)
            st.pyplot(fig)
            
            # Тайлбар нэмэх
            st.markdown("""
            **Синерги оноо тайлбар:**
            - **Хүчтэй синерги (★★★)**: 30-с дээш оноо нь өндөр синергитэй эмийн хослолыг илэрхийлнэ
            - **Дунд зэрэг синерги (★★)**: 10-30 хооронд оноо нь дунд зэргийн синергийг харуулна
            - **Сул синерги (★)**: 0-10 хооронд оноо нь бага зэргийн синерги боломжтойг илтгэнэ
            - **Синерги байхгүй**: 0 болон түүнээс доош оноо эмүүдийн хооронд ашигтай харилцан үйлчлэл байхгүйг харуулна
            """)
        
        # Бусад табуудын үргэлжлэл...
        with tab2:
            worst_n = st.slider("Харуулах муу үр дүнгийн тоо", 5, 50, 10)
            worst_df = filtered_df.nsmallest(worst_n, 'predicted_synergy')
            
            # Эсийн төрлийг оруулсан илүү мэдээлэлтэй шошго үүсгэх
            worst_df['Display_Label'] = worst_df['Drug Pair'] + " (" + worst_df['cell_line'] + ")"
            
            # Муу хослолуудыг харуулах
            st.write(f"### Хамгийн муу {worst_n} эмийн хослол")
            st.dataframe(
                worst_df[['Drug Pair', 'cell_line', 'cell_group', 'predicted_synergy']]
                .rename(columns={
                    'Drug Pair': 'Эмийн хослол',
                    'cell_line': 'Эсийн төрөл',
                    'cell_group': 'Бүлэг',
                    'predicted_synergy': 'Синерги оноо'
                })
                .style.format({'Синерги оноо': '{:.4f}'})
                .map(
                    lambda x: f'background-color: rgba(255, 0, 0, {min(1, max(0, abs(x)/30))})' 
                    if isinstance(x, (int, float)) and x < 0 else '',
                    subset=['Синерги оноо']
                ),
                hide_index=True
            )
            
            # Зураглалын хяналтын тулд зураг үүсгэх
            fig, ax = plt.subplots(figsize=(12, max(6, int(worst_n/2))))
            
            # Синерги оноогоор эрэмбэлэх, бага утгаас их утга руу
            plot_df = worst_df.sort_values('predicted_synergy', ascending=False)
            
            # Тусгай форматтай хэвтээ диаграмм үүсгэх
            bars = ax.barh(plot_df['Display_Label'], plot_df['predicted_synergy'], color='#DC4B4B')
            
            # Баганын төгсгөлд утга нэмэх
            for i, bar in enumerate(bars):
                value = plot_df['predicted_synergy'].iloc[i]
                ax.text(
                    value - 0.01 if value < 0 else value + 0.01,  # Бага зэрэг зөрүүтэй
                    bar.get_y() + bar.get_height()/2, 
                    f"{value:.4f}",
                    va='center',
                    fontweight='bold',
                    color='black',
                    ha='right' if value < 0 else 'left'
                )
                
                # Синерги утгад үндэслэн өнгөний индикатор нэмэх
                if value < -30:
                    ax.text(value + 0.5 if value < 0 else value - 0.5, 
                           bar.get_y() + bar.get_height()/2, 
                           "✖✖✖", va='center', ha='left' if value < 0 else 'right', color='black')
                elif value < -10:
                    ax.text(value + 0.5 if value < 0 else value - 0.5, 
                           bar.get_y() + bar.get_height()/2, 
                           "✖✖", va='center', ha='left' if value < 0 else 'right', color='black')
                elif value < 0:
                    ax.text(value + 0.5 if value < 0 else value - 0.5, 
                           bar.get_y() + bar.get_height()/2, 
                           "✖", va='center', ha='left' if value < 0 else 'right', color='black')
            
            # Од заагчийн тайлбар нэмэх
            ax.text(0.02, 0.02, "✖✖✖ Хүчтэй антагонизм (<-30)\n✖✖ Дунд зэрэг антагонизм (<-10)\n✖ Сул антагонизм (<0)", 
                    transform=ax.transAxes, bbox=dict(facecolor='white', alpha=0.8), fontsize=9)
            
            # Нэр болон гарчиг нэмэх
            ax.set_xlabel('Синерги оноо')
            ax.set_title(f'Хамгийн муу {worst_n} эмийн хослол')
            ax.grid(axis='x', linestyle='--', alpha=0.7)
            
            # 0 цэгт босоо шугам нэмэх
            ax.axvline(x=0, color='black', linestyle='-', alpha=0.5)
            
            # Байрлалыг тохируулах
            plt.tight_layout()
            
            # Зургийг харуулах
            st.pyplot(fig)
            
            # Тайлбар нэмэх
            st.markdown("""
            **Сөрөг синерги оноо тайлбар:**
            - **Хүчтэй антагонизм (✖✖✖)**: -30-с доош оноо нь өндөр антагонистик үйлчлэлтэй хослолыг илэрхийлнэ
            - **Дунд зэрэг антагонизм (✖✖)**: -10-аас -30 хооронд оноо нь дунд зэргийн антагонизмыг харуулна
            - **Сул антагонизм (✖)**: 0-аас -10 хооронд оноо нь бага зэргийн антагонизмыг илтгэнэ
            - **Антагонизм байхгүй**: 0 болон түүнээс дээш оноо эмүүдийн хооронд сөрөг харилцан үйлчлэл байхгүйг харуулна
            """)
        
        with tab3:
            # Тархалтын зураг үүсгэж харуулах
            dist_plot = create_distribution_plot(filtered_df, selected_cell_line)
            st.image(dist_plot, use_container_width=True)
            
            # Статистик үзүүлэлтүүдийг харуулах
            st.write(f"Дундаж: {filtered_df['predicted_synergy'].mean():.4f}")
            st.write(f"Голч: {filtered_df['predicted_synergy'].median():.4f}")
            # Тархалт табын үргэлжлэл
            st.write(f"Стандарт хазайлт: {filtered_df['predicted_synergy'].std():.4f}")
            st.write(f"Хамгийн бага: {filtered_df['predicted_synergy'].min():.4f}")
            st.write(f"Хамгийн их: {filtered_df['predicted_synergy'].max():.4f}")
            
            # Квантилын утгууд
            q1 = filtered_df['predicted_synergy'].quantile(0.25)
            q3 = filtered_df['predicted_synergy'].quantile(0.75)
            st.write(f"25-р персентиль: {q1:.4f}")
            st.write(f"75-р персентиль: {q3:.4f}")
            
            # Эерэг болон сөрөг синерги оноотой хослолын тоо
            positive_count = (filtered_df['predicted_synergy'] > 0).sum()   
            negative_count = (filtered_df['predicted_synergy'] < 0).sum()
            st.write(f"Эерэг синергитэй хослол: {positive_count} ({positive_count/len(filtered_df)*100:.1f}%)")
            st.write(f"Сөрөг синергитэй хослол: {negative_count} ({negative_count/len(filtered_df)*100:.1f}%)")
        
        with tab4:
            try:
                # Дулааны зураг үүсгэхэд хангалттай өгөгдөл байгаа эсэхийг шалгах
                if len(filtered_df) > 0:
                    # Дебаг мэдээлэл
                    st.write(f"Debug: Filtered өгөгдлийн мөрийн тоо: {len(filtered_df)}")
                    st.write(f"Debug: Filtered өгөгдлийн баганууд: {filtered_df.columns.tolist()}")
                    
                    # Эсийн өсгөвөр тус бүрийн дулааны зураг үүсгэх
                    if selected_cell_line != "Бүгд":
                        heatmap_df = filtered_df.copy()
                        st.markdown(f"### {selected_cell_line} эсийн өсгөвөр дэх эмийн хослолын синерги")
                        
                        # predicted_synergy-г тоон төрөлд хөрвүүлэх
                        heatmap_df['predicted_synergy'] = pd.to_numeric(heatmap_df['predicted_synergy'], errors='coerce')
                        
                        # NaN мөрүүдийг хасах
                        heatmap_df = heatmap_df.dropna(subset=['predicted_synergy'])
                        
                        # Дулааны зураг үүсгэх
                        try:
                            heatmap_buf = create_heatmap(heatmap_df)
                            st.image(heatmap_buf, use_container_width=True)
                            
                            # Тайлбар нэмэх
                            st.markdown("""
                            **Корреляцийн зургийн тайлбар:**
                            - **Цэнхэр өнгө**: Эерэг синергитэй хослол (илүү гүн цэнхэр = илүү хүчтэй синерги)
                            - **Цагаан өнгө**: Бараг синерги байхгүй (оноо 0-д ойр)
                            - **Улаан өнгө**: Сөрөг синергитэй хослол (илүү гүн улаан = илүү хүчтэй антагонизм)
                            """)
                        except Exception as e:
                            st.error(f"Корреляцийн зураг үүсгэхэд алдаа гарлаа: {str(e)}")
                            st.write("Алдааны дэлгэрэнгүй:", e)
                            import traceback
                            st.code(traceback.format_exc())
                    else:
                        st.markdown("Тодорхой эсийн өсгөврийн корреляцийн зураг харахын тулд зүүн талын шүүлтүүрээс эсийн төрөл сонгоно уу.")
                        
                        # Шилдэг синергитэй эмүүдийг харуулах
                        st.subheader("Шилдэг синергетик эмүүд")
                        drug_synergy = {}
                        
                        # Эмийн дундаж синерги оноог тооцоолох
                        for drug in drug_names:
                            drug_df = filtered_df[(filtered_df['drugA'] == drug) | (filtered_df['drugB'] == drug)]
                            if len(drug_df) > 0:
                                drug_synergy[drug] = pd.to_numeric(drug_df['predicted_synergy'], errors='coerce').mean()
                        
                        # Шилдэг эмүүдийн багана диаграмм үүсгэх, харуулах
                        if drug_synergy:
                            drug_synergy_df = pd.DataFrame({
                                'Drug': list(drug_synergy.keys()),
                                'Average Synergy': list(drug_synergy.values())
                            }).sort_values('Average Synergy', ascending=False).head(10)
                            
                            fig, ax = plt.subplots(figsize=(10, 6))
                            sns.barplot(x='Average Synergy', y='Drug', data=drug_synergy_df, ax=ax)
                            ax.set_title('Хамгийн өндөр дундаж синерги оноотой 10 эм')
                            ax.set_xlabel('Дундаж синерги оноо')
                            ax.set_ylabel('Эмийн нэр')
                            
                            # Уншихад хялбар болгохын тулд торон шугам нэмэх
                            ax.grid(axis='x', linestyle='--', alpha=0.7)
                            
                            # x=0 дээр босоо шугам нэмэх
                            ax.axvline(x=0, color='black', linestyle='-', alpha=0.5)
                            
                            plt.tight_layout()
                            st.pyplot(fig)
                        
                        # Дебаг мэдээлэл
                        st.write(f"Debug: Одоогийн сонгосон эсийн төрөл: '{selected_cell_line}'")
                else:
                    st.warning("Корреляцийн зураг үүсгэхэд хангалттай өгөгдөл байхгүй байна.")
                    st.write(f"Debug: Filtered dataframe is empty")
            except Exception as e:
                st.error(f"Tab4 rendering error: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    
    # --- Drug reference data ---
    experimental_drugs = [
        "ABT-888 (Veliparib)", "AZD1775", "BEZ-235", "DINACICLIB", "GELDANAMYCIN",
        "L778123", "MK-2206", "MK-4541", "MK-4827", "MK-5108", "MK-8669", "MK-8776",
        "MRK-003", "PD325901"
    ]
    approved_drugs = [
        # (Code, Real/Trade Name)
        ("BORTEZOMIB", "Velcade"),
        ("DASATINIB", "Sprycel"),
        ("ERLOTINIB", "Tarceva"),
        ("LAPATINIB", "Tykerb"),
        ("SORAFENIB", "Nexavar"),
        ("SUNITINIB", "Sutent"),
        ("TEMOZOLOMIDE", "Temodar"),
        ("ZOLINZA", "Vorinostat"),
        ("5-FU", "Fluorouracil"),
        ("CARBOPLATIN", "Paraplatin"),
        ("CYCLOPHOSPHAMIDE", "Cytoxan"),
        ("DEXAMETHASONE", "Decadron"),
        ("DOXORUBICIN", "Adriamycin"),
        ("ETOPOSIDE", "VePesid"),
        ("GEMCITABINE", "Gemzar"),
        ("METFORMIN", "Glucophage"),
        ("METHOTREXATE", "Rheumatrex"),
        ("PACLITAXEL", "Taxol"),
        ("TOPOTECAN", "Hycamtin"),
        ("VINBLASTINE", "Velban"),
        ("VINORELBINE", "Navelbine"),
        ("MITOMYCIN", ""),  # No common trade name
        ("OXALIPLATIN", ""),
        ("SN-38", "")
    ]

    # --- Sidebar drug search ---
    with st.sidebar.expander("💊 Эмийн лавлах / Drug Reference"):
        st.markdown("**ТУРШИЛТЫН ЭМ (одоогоор хүмүүст хэрэглэхгүй):**")
        st.markdown(", ".join(experimental_drugs))
        st.markdown("**ЗӨВШӨӨРӨГДСӨН ЭМ (арилжааны нэртэй):**")
        st.markdown(
            "\n".join(
                f"- {code} → {real if real else 'Жинхэнэ нэр байхгүй'}"
                for code, real in approved_drugs
            )
        )
        # Search box
        drug_search = st.text_input("Эм хайх (код эсвэл нэрээр):")
        if drug_search:
            found = []
            # Search in approved
            for code, real in approved_drugs:
                if drug_search.lower() in code.lower() or (real and drug_search.lower() in real.lower()):
                    found.append(f"{code} → {real if real else 'Жинхэнэ нэр байхгүй'}")
            # Search in experimental
            for drug in experimental_drugs:
                if drug_search.lower() in drug.lower():
                    found.append(f"{drug} (туршилтын эм)")
            if found:
                st.success("Хайлтын үр дүн:\n" + "\n".join(found))
            else:
                st.info("Илэрц олдсонгүй.")

    # --- Main page drug info section ---
    st.header("Эмийн лавлах")
    st.markdown("**ТУРШИЛТЫН ЭМ (одоогоор хүмүүст хэрэглэхгүй):**")
    st.markdown(", ".join(experimental_drugs))
    st.markdown("**ЗӨВШӨӨРӨГДСӨН ЭМ (арилжааны нэртэй):**")
    st.markdown(
        "\n".join(
            f"- {code} → {real if real else 'Жинхэнэ нэр байхгүй'}"
            for code, real in approved_drugs
        )
    )
    st.markdown(
        "*Тэмдэглэл: MITOMYCIN, OXALIPLATIN, SN-38 нь эмнэлэгт хэрэглэдэг боловч нийтлэг арилжааны нэргүй, химийн нэрээрээ дамждаг.*"
    )

    # Төслийн тухай мэдээлэл
    st.header("Төслийн тухай")
    st.markdown("""
    ### Синергийн тухай
    
    Эмийн синерги гэдэг нь хоёр эм хамт хэрэглэхэд тус тусдаа хэрэглэснээс илүү үр дүнтэй байх үзэгдэл юм. Энэ нь ялангуяа хорт хавдрын эмчилгээнд чухал ач холбогдолтой бөгөөд дараах давуу талуудтай:
    
    - Эмчилгээний үр дүнг нэмэгдүүлэх
    - Эмийн тунг бууруулах боломжтой тул гаж нөлөө багасах
    - Дасал үүсэх эрсдлийг бууруулах
    
    ### Аргачлал
    
    Энэхүү төсөлд гүн сургалтын загварыг ашиглан эмийн хослолын синергийн оноог таамаглах аргыг хэрэгжүүлсэн. Загвар нь гүн сургалтын нейрон сүлжээн дээр суурилсан бөгөөд дараах өгөгдлүүдийг ашигласан:
    
    - Эмийн молекулын бүтэц
    - Эсийн генетик профайл
    - Эмийн зорилтот уургийн мэдээлэл
    """)

if __name__ == "__main__":
    main()