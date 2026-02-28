import tkinter as tk
from tkinter import filedialog, messagebox
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from PIL import Image, ImageTk, ImageDraw, ImageFont
import pandas as pd
import os
import datetime
import textwrap

try:
    from data_processor import append_new_data, init_master_file, get_dataset_info, MASTER_FILE
    from ai_backend import HeartAI
    from ocr_reader import extract_data_from_image
except ImportError as e:
    messagebox.showerror("System Error", f"Missing critical file: {e}")
    exit()

class HeartApp(ttk.Window):
    def __init__(self):
        super().__init__(themename="cosmo") 
        self.title("AI CARDIOLOGIST - PROFESSIONAL EDITION")
        self.geometry("1450x950")
        
        self.ai = HeartAI()
        init_master_file()
        
        if not os.path.exists('reports'): os.makedirs('reports')

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill=BOTH, expand=True, padx=10, pady=10)

        self.tab_home = ttk.Frame(self.tabs)
        self.tab_train = ttk.Frame(self.tabs)
        self.tab_predict = ttk.Frame(self.tabs)
        
        self.tabs.add(self.tab_home, text="DASHBOARD")
        self.tabs.add(self.tab_train, text="DATA & TRAINING")
        self.tabs.add(self.tab_predict, text="DIAGNOSIS & ADVICE")
        
        self.setup_home()
        self.setup_train()
        self.setup_predict_pro()

    def setup_home(self):
        f = ttk.Frame(self.tab_home, padding=30)
        f.pack(fill=BOTH, expand=True)
        ttk.Label(f, text="INTELLIGENT HEART CARE SYSTEM", font=("Helvetica", 28, "bold"), foreground="#007bff").pack(pady=30)
        self.lbl_count = ttk.Label(f, text=f"Knowledge Base: {get_dataset_info()} Patient Records", font=("Helvetica", 16))
        self.lbl_count.pack(pady=10)
        ttk.Button(f, text="📂 Import New Data", command=self.action_add_data, bootstyle="info", width=30).pack(pady=20)
        status = "READY TO SERVE" if self.ai.load_model() else "TRAINING REQUIRED"
        color = "success" if self.ai.load_model() else "danger"
        self.lbl_status = ttk.Label(f, text=f"AI Brain Status: {status}", font=("Helvetica", 18, "bold"), bootstyle=color)
        self.lbl_status.pack(pady=40)

    def setup_train(self):
        f = ttk.Frame(self.tab_train, padding=30)
        f.pack(fill=BOTH, expand=True)
        
        left = ttk.Labelframe(f, text="Data Management", padding=20)
        left.pack(side=LEFT, fill=BOTH, expand=True, padx=10)
        ttk.Button(left, text="➕ Merge New File (Smart Fix)", command=self.action_add_data, bootstyle="success").pack(pady=20, fill=X)
        self.lbl_train_info = ttk.Label(left, text=f"Total Records: {get_dataset_info()}")
        self.lbl_train_info.pack()

        right = ttk.Labelframe(f, text="AI Training Center", padding=20)
        right.pack(side=RIGHT, fill=BOTH, expand=True, padx=10)
        ttk.Button(right, text="🚀 Retrain System", command=self.action_train, bootstyle="danger").pack(pady=20, fill=X)
        self.train_log = ttk.Label(right, text="System Idle...")
        self.train_log.pack()
        self.train_img = ttk.Label(right)
        self.train_img.pack(pady=10)
    def setup_predict_pro(self):
        container = ttk.Frame(self.tab_predict, padding=10)
        container.pack(fill=BOTH, expand=True)
        left_pane = ttk.Frame(container, width=400)
        left_pane.pack(side=LEFT, fill=Y, padx=10)
        
        tools = ttk.Frame(left_pane)
        tools.pack(fill=X, pady=10)
        ttk.Button(tools, text="📷 OCR Scan", command=self.load_image_ocr, bootstyle="warning", width=15).pack(side=LEFT, padx=2)
        ttk.Button(tools, text="📂 Load CSV", command=self.load_csv_patient, bootstyle="secondary", width=15).pack(side=LEFT, padx=2)
        ttk.Button(tools, text="🔄 Reset", command=self.clear_input_fields, bootstyle="light", width=8).pack(side=LEFT, padx=2)

        input_frame = ttk.Labelframe(left_pane, text="Patient Health Data", bootstyle="primary")
        input_frame.pack(fill=BOTH, expand=True, padx=5, pady=5)

        self.entries = {}
        fields = [
            ("Age", "age"), ("Sex (1:M, 0:F)", "sex"), ("Chest Pain (1-4)", "cp"),
            ("BP (mm Hg)", "trestbps"), ("Cholesterol", "chol"), ("Fasting BS(1/0)", "fbs"),
            ("ECG (0-2)", "restecg"), ("Max HR", "thalach"), ("Ex Angina (1/0)", "exang"),
            ("Oldpeak", "oldpeak"), ("Slope (1-3)", "slope"), ("Major Vessels", "ca"), ("Thal (3,6,7)", "thal")
        ]
        
        for i, (lbl, key) in enumerate(fields):
            row = ttk.Frame(input_frame)
            row.pack(fill=X, pady=4, padx=5)
            ttk.Label(row, text=lbl, width=20, anchor="w", font=("Segoe UI", 9)).pack(side=LEFT)
            e = ttk.Entry(row, width=15)
            e.insert(0, "0")
            e.pack(side=RIGHT)
            self.entries[key] = e

        ttk.Button(left_pane, text="⚡ ANALYZE HEALTH", command=self.run_predict, bootstyle="danger").pack(pady=15, fill=X)

        # Right: Result & Advice
        right_pane = ttk.Frame(container)
        right_pane.pack(side=RIGHT, fill=BOTH, expand=True, padx=10)
        
        # Result Header
        res_frame = ttk.Labelframe(right_pane, text="Analysis Conclusion", padding=15, bootstyle="primary")
        res_frame.pack(fill=X, pady=(0, 10))
        
        self.meter_risk = ttk.Meter(
            master=res_frame,
            metersize=160,
            amounttotal=100,
            amountused=0,
            metertype="semi",
            subtext="Risk Level",
            bootstyle="secondary",
            interactive=False,
            textright="%"
        )
        self.meter_risk.pack(side=LEFT, padx=20)

        info_frame = ttk.Frame(res_frame)
        info_frame.pack(side=LEFT, fill=X, expand=True)
        
        self.lbl_result = ttk.Label(info_frame, text="Ready to Analyze", font=("Segoe UI", 22, "bold"), foreground="gray")
        self.lbl_result.pack(anchor="w")
        
        self.lbl_explanation = ttk.Label(info_frame, text="Enter data and press Analyze.", font=("Segoe UI", 11), wraplength=400)
        self.lbl_explanation.pack(anchor="w", pady=5)

        # Advice Area
        advice_frame = ttk.Labelframe(right_pane, text="👨‍⚕️ Comprehensive Medical Advice", padding=10, bootstyle="info")
        advice_frame.pack(fill=BOTH, expand=True)
        
        self.txt_advice = tk.Text(advice_frame, height=12, bg="#f8f9fa", font=("Segoe UI", 10), wrap=WORD, padx=10, pady=10, relief=FLAT)
        scrollbar = ttk.Scrollbar(advice_frame, orient="vertical", command=self.txt_advice.yview)
        self.txt_advice.configure(yscrollcommand=scrollbar.set)
        self.txt_advice.pack(side=LEFT, fill=BOTH, expand=True)
        scrollbar.pack(side=RIGHT, fill=Y)
        
        self.shap_label = ttk.Label(right_pane)
        self.shap_label.pack(pady=10, fill=BOTH, expand=True)

    # --- NEW: FUNCTION TO CLEAR INPUTS ---
    def clear_input_fields(self):
        """Xóa trắng toàn bộ các ô nhập liệu về 0"""
        for entry in self.entries.values():
            entry.delete(0, END)
            entry.insert(0, "0")

    # --- SAVE REPORT ---
    def save_report_image(self, data, risk_percent, advice_text, shap_path):
        try:
            width, height = 1200, 1800
            img = Image.new('RGB', (width, height), color='white')
            draw = ImageDraw.Draw(img)
            
            try:
                title_font = ImageFont.truetype("arialbd.ttf", 50)
                sub_font = ImageFont.truetype("arial.ttf", 30)
                text_font = ImageFont.truetype("arial.ttf", 24)
                bold_font = ImageFont.truetype("arialbd.ttf", 28)
            except:
                title_font = ImageFont.load_default()
                sub_font = ImageFont.load_default()
                text_font = ImageFont.load_default()
                bold_font = ImageFont.load_default()

            draw.text((300, 50), "COMPREHENSIVE HEALTH REPORT", fill="#0056b3", font=title_font)
            draw.text((450, 120), f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}", fill="black", font=sub_font)
            
            y = 200
            draw.line((100, y, 1100, y), fill="black", width=3)
            y += 40
            
            risk_color = "green" if risk_percent < 20 else "orange" if risk_percent < 50 else "red"
            draw.text((100, y), f"HEART DISEASE RISK SCORE: {risk_percent:.1f}%", fill=risk_color, font=title_font)
            y += 80
            
            draw.text((100, y), "PATIENT VITALS:", fill="black", font=bold_font)
            y += 40
            info = f"BP: {data['trestbps']} | Chol: {data['chol']} | Glucose: {data['fbs']} | MaxHR: {data['thalach']}"
            draw.text((100, y), info, fill="black", font=text_font)
            y += 60
            
            draw.text((100, y), "ACTION PLAN & RECOMMENDATIONS:", fill="black", font=bold_font)
            y += 50
            lines = textwrap.wrap(advice_text, width=90)
            for line in lines:
                draw.text((100, y), line, fill="black", font=text_font)
                y += 35
            
            y += 50
            if shap_path and os.path.exists(shap_path):
                draw.text((100, y), "AI LOGIC ANALYSIS (SHAP):", fill="black", font=bold_font)
                y += 50
                shap_img = Image.open(shap_path).resize((1000, 300))
                img.paste(shap_img, (100, y))
            
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"reports/FullReport_{timestamp}.png"
            img.save(filename)
            return filename
        except Exception as e:
            print(f"Report Error: {e}")
            return None

    # --- LOGIC ---
    def action_add_data(self):
        f = filedialog.askopenfilename(filetypes=[("Data", "*.csv;*.data;*.txt")])
        if f:
            success, total, added = append_new_data(f)
            if success:
                messagebox.showinfo("Success", f"Added {added} records.\nTotal: {total}")
                self.lbl_count.config(text=f"Knowledge Base: {total} Records")
                self.lbl_train_info.config(text=f"Total Records: {total}")
            else:
                messagebox.showerror("Error", total)

    def action_train(self):
        self.train_log.config(text="Training...")
        self.update()
        success, acc, img_path = self.ai.train(MASTER_FILE)
        if success:
            self.train_log.config(text=f"Accuracy: {acc*100:.2f}%", foreground="green")
            self.lbl_status.config(text="AI Brain Status: ACTIVE", bootstyle="success")
            if img_path:
                load = Image.open(img_path).resize((300, 250))
                render = ImageTk.PhotoImage(load)
                self.train_img.config(image=render)
                self.train_img.image = render
        else:
            self.train_log.config(text="Error", foreground="red")
            messagebox.showerror("Error", acc)

    def load_image_ocr(self):
        f = filedialog.askopenfilename(filetypes=[("Images", "*.png;*.jpg")])
        if f:
            # --- CLEAR INPUTS BEFORE LOADING ---
            self.clear_input_fields()
            
            data, raw = extract_data_from_image(f)
            if data:
                for k, v in data.items():
                    if k in self.entries:
                        self.entries[k].delete(0, END)
                        self.entries[k].insert(0, str(v))
            else: messagebox.showerror("OCR Error", raw)

    def load_csv_patient(self):
        f = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if f:
            try:
                df = pd.read_csv(f)
                # --- CLEAR INPUTS BEFORE LOADING ---
                self.clear_input_fields()
                
                row = df.iloc[0]
                for k in self.entries:
                    if k in row:
                        self.entries[k].delete(0, END)
                        self.entries[k].insert(0, str(row[k]))
            except: pass

    # --- HÀM TẠO LỜI KHUYÊN NÂNG CAO ---
    def generate_holistic_advice(self, data):
        sections = []
        
        # 1. VITALS
        vitals = []
        bp = data['trestbps']
        if bp > 140: vitals.append(f"⚠️ BP is HIGH ({bp}). Damages arteries.")
        elif bp > 120: vitals.append(f"⚠️ BP is ELEVATED ({bp}). Watch salt intake.")
        else: vitals.append(f"✅ BP is optimal ({bp}).")
        
        chol = data['chol']
        if chol > 240: vitals.append(f"⚠️ Cholesterol is HIGH ({chol}). Plaque risk.")
        else: vitals.append(f"✅ Cholesterol is safe ({chol}).")
        
        sections.append("📊 1. VITAL SIGNS:\n" + "\n".join(vitals))

        # 2. DIET
        diet = []
        if bp > 120: diet.append("- DASH Diet: Low sodium, high fruits/veggies.")
        if chol > 200: diet.append("- Reduce Saturated Fats: Avoid red meat, butter.")
        if data['fbs'] == 1: diet.append("- Low Glycemic: Avoid sugar/white bread.")
        if not diet: diet.append("- Maintain balanced diet (Omega-3, fiber).")
        
        sections.append("🥦 2. NUTRITION:\n" + "\n".join(diet))

        # 3. LIFESTYLE
        life = []
        life.append("- Sleep: Aim for 7-8 hours.")
        life.append("- Stress: Try meditation/deep breathing.")
        if data['thalach'] < 100 and data['thalach'] > 0:
            life.append("- Activity: Heart rate response low. Gradual cardio.")
        else:
            life.append("- Activity: 150 mins moderate exercise/week.")
            
        sections.append("🏃 3. LIFESTYLE:\n" + "\n".join(life))
        
        # 4. MEDICAL
        action = []
        if data['cp'] > 0 or data['ca'] > 0:
            action.append("❗ URGENT: Consult Cardiologist (Angiogram/Stress Test).")
        else:
            action.append("👍 Routine Checkup: Annual visit.")
            
        sections.append("🏥 4. MEDICAL PLAN:\n" + "\n".join(action))

        return "\n\n".join(sections)

    def run_predict(self):
        try:
            data = {}
            for k, e in self.entries.items():
                val = e.get().strip()
                try: data[k] = float(val) if val else 0.0
                except: data[k] = 0.0
                if not val: e.insert(0, "0")
            
            df = pd.DataFrame([data])
            pred, prob, shap_path = self.ai.predict_patient(df)
            
            risk_percent = prob[1] * 100
            self.meter_risk.configure(amountused=int(risk_percent))
            
            if risk_percent < 20:
                text_res = "EXCELLENT"
                color = "success"
                expl = f"{risk_percent:.1f}%: Heart looks healthy."
            elif risk_percent < 50:
                text_res = "MODERATE"
                color = "warning"
                expl = f"{risk_percent:.1f}%: Some risk factors."
            elif risk_percent < 75:
                text_res = "HIGH RISK"
                color = "danger"
                expl = f"{risk_percent:.1f}%: Serious warning."
            else:
                text_res = "CRITICAL"
                color = "danger"
                expl = f"{risk_percent:.1f}%: Immediate action needed."

            self.meter_risk.configure(bootstyle=color)
            self.lbl_result.config(text=text_res, foreground="green" if color=="success" else "orange" if color=="warning" else "red")
            self.lbl_explanation.config(text=expl)
            
            details = self.generate_holistic_advice(data)
            self.txt_advice.delete('1.0', END)
            self.txt_advice.insert(END, details)
            
            if shap_path:
                load = Image.open(shap_path).resize((750, 200))
                render = ImageTk.PhotoImage(load)
                self.shap_label.config(image=render)
                self.shap_label.image = render

            report = self.save_report_image(data, risk_percent, details, shap_path)
            if report:
                messagebox.showinfo("Report Ready", f"Saved:\n{report}")

        except Exception as e: messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    app = HeartApp()
    app.mainloop()