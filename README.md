# 🏦 Bank Customer Churn Prediction System
ระบบพยากรณ์ความเสี่ยงที่ลูกค้าจะย้ายธนาคาร โดยใช้เทคนิค Machine Learning และแสดงผลผ่าน Web Application

## 🌟 ภาพรวมโปรเจกต์ (Project Overview)
โปรเจกต์นี้มีวัตถุประสงค์เพื่อวิเคราะห์พฤติกรรมลูกค้าธนาคารและพยากรณ์โอกาสที่ลูกค้าจะยกเลิกการใช้บริการ (Churn) เพื่อช่วยให้ฝ่ายลูกค้าสัมพันธ์ (CRM) สามารถวางแผนรักษาลูกค้า (Retention Strategy) ได้อย่างทันท่วงที

## 📊 ฟีเจอร์หลัก (Key Features)
- **Machine Learning Model:** ใช้ XGBoost Classifier ที่ผ่านการจูน Hyperparameters แล้ว
- **Custom Features:** มีการทำ Feature Engineering เช่น อัตราส่วนเงินฝากต่อรายได้ (Balance/Salary Ratio)
- **Interactive Web App:** ใช้งานง่ายผ่าน Streamlit รองรับการกรอกข้อมูลและวิเคราะห์ผลแบบ Real-time
- **Business Insight:** แสดงระดับความเสี่ยง (Low/High) พร้อมคำแนะนำเชิงกลยุทธ์

## 🏗️ โครงสร้างไฟล์ (Project Structure)
```text
Data-Sci/
├── Model_artifacts/        # ไฟล์โมเดลและ Metadata
├── app.py                  # ไฟล์หลักของ Web Application
├── requirements.txt        # รายชื่อ Library ที่ต้องใช้
├── .gitignore              # ไฟล์ยกเว้นที่ไม่ให้นำขึ้น Git (เช่น venv)
└── Project_DataSci.ipynb   # Notebook สำหรับการวิเคราะห์และเทรนโมเดล
