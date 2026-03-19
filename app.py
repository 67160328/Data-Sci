import streamlit as st
import pandas as pd
import joblib
import os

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

# =========================================
# 2. ส่วนหัวของแอป (Header & Business Context)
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
        age = st.number_input("อายุ (Age)", min_value=18, max_value=100, value=35, help="ระบุอายุของลูกค้า (18-100 ปี)")
        balance = st.number_input("ยอดเงินฝาก (Balance - USD)", min_value=0.0, step=500.0, value=10000.0)
        salary = st.number_input("รายได้โดยประมาณ (Estimated Salary - USD)", min_value=0.0, step=500.0, value=50000.0)
        tenure = st.slider("ระยะเวลาที่เป็นลูกค้า (Tenure - Years)", 0, 10, 5)
        
    with col2:
        credit_score = st.number_input("คะแนนเครดิต (Credit Score)", min_value=300, max_value=850, value=650)
        num_products = st.selectbox("จำนวนผลิตภัณฑ์ที่ใช้ (Num of Products)", [1, 2, 3, 4], help="ลูกค้าต้องมีอย่างน้อย 1 ผลิตภัณฑ์")
        has_crcard = st.radio("มีบัตรเครดิตหรือไม่?", [1, 0], format_func=lambda x: "มี" if x==1 else "ไม่มี", horizontal=True)
        is_active = st.radio("สถานะสมาชิกที่มีความเคลื่อนไหว (Active Member)?", [1, 0], format_func=lambda x: "Active" if x==1 else "Inactive", horizontal=True)
        geography = st.selectbox("ประเทศที่อาศัย (Geography)", ['France', 'Germany', 'Spain'])
        gender = st.selectbox("เพศ (Gender)", ['Female', 'Male'])
        
    submitted = st.form_submit_button("🔍 เริ่มการวิเคราะห์ความเสี่ยง")

# =========================================
# 4. ส่วนการประมวลผลและการแสดงผล (Output Section)
# =========================================
if submitted:
    # ⚠️ Feature Engineering: ต้องคำนวณตามสูตรเดียวกับใน Notebook เป๊ะๆ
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

    # 📏 Feature Alignment: ลำดับคอลัมน์สำคัญมากสำหรับโมเดลบางประเภท
    # (เรียงลำดับตาม X_train.columns ใน Notebook ของคุณ)
    features_order = [
        'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 
        'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 
        'Balance_Salary_Ratio', 'Tenure_Age_Ratio', 'Product_Wealth_Score'
    ]
    input_data = input_data[features_order]

    # พยากรณ์ผล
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
            st.write("**คำแนะนำเชิงกลยุทธ์:**")
            st.write("- ฝ่าย CRM ควรติดต่อภายใน 24 ชม.")
            st.write("- พิจารณาข้อเสนอ Retention Bonus หรือลดค่าธรรมเนียมรายปี")
        else:
            st.success("✅ ระดับความเสี่ยง: ต่ำ (Low Risk)")
            st.write("**คำแนะนำเชิงกลยุทธ์:**")
            st.write("- รักษาความสัมพันธ์ผ่านสิทธิพิเศษตามปกติ")
            st.write("- แนะนำผลิตภัณฑ์ทางการเงินใหม่ (Cross-sell) ได้ตามความเหมาะสม")

with st.expander("ℹ️ ข้อมูลทางเทคนิค (Technical Metadata)"):
    st.info("""
    - **Model:** XGBoost Classifier (Tuned)
    - **Key Metrics Focused:** Recall & F1-Score
    - **Custom Features:** วิเคราะห์ผ่านอัตราส่วนเงินฝากต่อรายได้ และคะแนนความมั่งคั่งของผลิตภัณฑ์
    """)