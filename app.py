import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt 
import seaborn as sns
import re

# =========================================
# 1. การตั้งค่าหน้าจอและโหลดโมเดล
# =========================================
st.set_page_config(page_title="Bank Churn Predictor", layout="wide")

@st.cache_resource
def load_model():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, 'Model_artifacts', 'bank_churn_pipeline.pkl')
    return joblib.load(model_path)

pipeline = load_model()

# --- ฟังก์ชันสำหรับแสดง Feature Importance (โบนัส 2 คะแนน) ---
def plot_feature_importance(model, feature_names):
    """
    ดึงค่า Feature Importance และชื่อฟีเจอร์จริงมาพลอตกราฟเป็นภาษาอังกฤษ
    """
    try:
        # 1. ดึงชื่อฟีเจอร์จาก Pipeline (ไม่รวมขั้นตอน Classifier สุดท้าย)
        try:
            # พยายามดึงชื่ออัตโนมัติจาก Preprocessor
            feature_names_transformed = model[:-1].get_feature_names_out()
        except:
            # ถ้าดึงไม่ได้ ให้ใช้ชื่อที่เราส่งมา (features_transformed)
            feature_names_transformed = feature_names

        # 2. ดึงตัว Model (XGBoost) ออกมาเพื่อเอาค่า Importance
        if hasattr(model, 'steps'):
            final_model = model.steps[-1][1]
        else:
            final_model = model

        importances = final_model.feature_importances_
        
        # ตรวจสอบความยาวให้เท่ากัน
        if len(importances) != len(feature_names_transformed):
            feature_names_transformed = [f"Feature_{i}" for i in range(len(importances))]
        # ลบ prefix และเปลี่ยน _ เป็นช่องว่าง
        feature_names_transformed = [name.split('__')[-1].replace('_', ' ') for name in feature_names_transformed]
        # เติมช่องว่างหน้าตัวพิมพ์ใหญ่ (เช่น NumOfProducts -> Num Of Products)
        feature_names_transformed = [re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', name) for name in feature_names_transformed]
        # 3. สร้าง DataFrame และเรียงลำดับ
        feat_imp_df = pd.DataFrame({
            'Feature': feature_names_transformed,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)

        # 4. พลอตกราฟ (Top 10)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(x='Importance', y='Feature', data=feat_imp_df.head(10), ax=ax, palette='viridis', hue='Feature', legend=False)
        
        # ลบคำนำหน้า prefix ออกให้อ่านง่ายขึ้น (เช่น remainder__Age -> Age)
        clean_labels = [label.split('__')[-1] for label in feat_imp_df.head(10)['Feature']]
        ax.set_yticks(range(len(clean_labels)))
        ax.set_yticklabels(clean_labels)

        # ตั้งค่าภาษาอังกฤษตามที่ต้องการ
        ax.set_title('Top 10 Key Factors Affecting Model Decision', fontsize=16)
        ax.set_xlabel('Importance Score', fontsize=12)
        ax.set_ylabel('Key Features', fontsize=12)
        plt.tight_layout()
        
        return fig
        
    except Exception as e:
        st.error(f"Error drawing graph: {e}")
        return None

# =========================================
# 2. ส่วนหัวของแอป
# =========================================
st.title("🏦 ระบบวิเคราะห์ความเสี่ยงการรักษาฐานลูกค้า")
st.markdown("""
แอปพลิเคชันนี้ใช้โมเดล **XGBoost** ในการพยากรณ์โอกาสที่ลูกค้าจะย้ายธนาคาร (Churn Prediction) 
เพื่อช่วยให้ฝ่ายลูกค้าสัมพันธ์ (CRM) สามารถวางแผนรักษาลูกค้าได้อย่างแม่นยำ
""")

# =========================================
# 3. ส่วนรับข้อมูลจากผู้ใช้ (Input Section)
# =========================================
with st.form("customer_analysis_form"):
    st.subheader("📋 ข้อมูลพื้นฐานของลูกค้า")
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("อายุ (Age)", min_value=18, max_value=100, value=35)
        balance = st.number_input("ยอดเงินฝาก (Balance - USD)", min_value=0.0, step=500.0, value=10000.0)
        salary = st.number_input("รายได้โดยประมาณ (Estimated Salary - USD)", min_value=0.0, step=500.0, value=50000.0)
        tenure = st.slider("ระยะเวลาที่เป็นลูกค้า (Tenure - Years)", 0, 10, 5)
        
    with col2:
        credit_score = st.number_input("คะแนนเครดิต (Credit Score)", min_value=300, max_value=850, value=650)
        num_products = st.selectbox("จำนวนผลิตภัณฑ์ที่ใช้", [1, 2, 3, 4])
        has_crcard = st.radio("มีบัตรเครดิตหรือไม่?", [1, 0], format_func=lambda x: "มี" if x==1 else "ไม่มี", horizontal=True)
        is_active = st.radio("สถานะสมาชิก (Active Member)?", [1, 0], format_func=lambda x: "Active" if x==1 else "Inactive", horizontal=True)
        geography = st.selectbox("ประเทศที่อาศัย", ['France', 'Germany', 'Spain'])
        gender = st.selectbox("เพศ", ['Female', 'Male'])
        
    submitted = st.form_submit_button("🔍 เริ่มการวิเคราะห์ความเสี่ยง")

# =========================================
# 4. ส่วนการประมวลผลและการแสดงผล (Output Section)
# =========================================

# ลำดับคอลัมน์ดั้งเดิมสำหรับ Input
features_order = [
    'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 
    'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 
    'Balance_Salary_Ratio', 'Tenure_Age_Ratio', 'Product_Wealth_Score'
]

# ลำดับคอลัมน์ที่ถูกแปลงแล้วสำหรับทำ Feature Importance
features_transformed = [
    'remainder__CreditScore', 'onehot__Geography_France', 'onehot__Geography_Germany', 
    'onehot__Geography_Spain', 'onehot__Gender_Female', 'onehot__Gender_Male', 
    'remainder__Age', 'remainder__Tenure', 'remainder__Balance', 
    'remainder__NumOfProducts', 'remainder__HasCrCard', 'remainder__IsActiveMember', 
    'remainder__EstimatedSalary', 'remainder__Balance_Salary_Ratio', 
    'remainder__Tenure_Age_Ratio', 'remainder__Product_Wealth_Score'
]

if submitted:
    # เตรียมข้อมูล (ต้องใช้ชื่อคอลัมน์ดั้งเดิม)
    input_data = pd.DataFrame([{
        'CreditScore': credit_score,
        'Geography': geography,
        'Gender': gender,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_crcard,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary,
        'Balance_Salary_Ratio': balance / (salary + 1),
        'Tenure_Age_Ratio': tenure / (age + 1),
        'Product_Wealth_Score': num_products * (balance + 1)
    }])
    input_data = input_data[features_order]

    with st.spinner('กำลังวิเคราะห์ข้อมูล...'):
        prob = pipeline.predict_proba(input_data)[0][1]
    
    st.divider()
    st.subheader("📊 ผลการวิเคราะห์เชิงลึก")
    
    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric(label="โอกาสการลาออก (Churn Probability)", value=f"{prob:.2%}")
        
    with res_col2:
        if prob > 0.5:
            st.error("🚨 ระดับความเสี่ยง: สูง (High Risk)")
        else:
            st.success("✅ ระดับความเสี่ยง: ต่ำ (Low Risk)")

    # --- ส่วนแสดง Feature Importance ---
    st.divider()
    st.subheader("📊 วิเคราะห์เจาะลึก: ปัจจัยหลักที่ส่งผลต่อโมเดล")
    st.markdown("This chart shows the top 10 factors that influenced this specific prediction.")
    
    fig_imp = plot_feature_importance(pipeline, features_transformed)
    if fig_imp:
        st.pyplot(fig_imp)

with st.expander("ℹ️ ข้อมูลทางเทคนิค (Technical Metadata)"):
    st.info("- **Model:** XGBoost Classifier (Tuned)\n- **Deployment:** Live on Streamlit Cloud")