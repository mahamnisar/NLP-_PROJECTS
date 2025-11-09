import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import os
import sys

class UnifiedNaiveBayesApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Naive Bayes Classification Suite")
        self.root.geometry("1000x800")
        self.root.configure(bg='#f0f0f0')
        
        # Create notebook (tabbed interface)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Create tabs for each classifier
        self.create_animal_classifier_tab()
        self.create_email_spam_tab()
        self.create_loan_approval_tab()
        self.create_accident_prediction_tab()
        
        # Status bar
        self.status_var = tk.StringVar()
        self.status_var.set("Ready - Select a tab to begin classification")
        status_bar = ttk.Label(root, textvariable=self.status_var, relief='sunken', anchor='w')
        status_bar.pack(side='bottom', fill='x')
    
    def create_animal_classifier_tab(self):
        """Create Animal Classification Tab"""
        self.animal_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.animal_frame, text="🐾 Animal Classification")
        
        # Load data
        self.animal_data = self.load_animal_data()
        if not self.animal_data.empty:
            self.calculate_animal_probabilities()
        
        # GUI Components
        title_label = ttk.Label(self.animal_frame, text="Animal Classification System", 
                               font=('Arial', 16, 'bold'), foreground='Pink')
        title_label.pack(pady=10)
        
        # Input frame
        input_frame = ttk.LabelFrame(self.animal_frame, text="Animal Features", padding="15")
        input_frame.pack(fill='x', padx=20, pady=10)
        
        # Size selection
        ttk.Label(input_frame, text="Animal Size:", font=('Arial', 11)).grid(row=0, column=0, sticky=tk.W, pady=8)
        self.animal_size_var = tk.StringVar(value='Medium')
        ttk.Combobox(input_frame, textvariable=self.animal_size_var, 
                    values=['Small', 'Medium', 'Big'], state='readonly', font=('Arial', 10)).grid(row=0, column=1, sticky='ew', pady=8)
        
        # Color selection
        ttk.Label(input_frame, text="Animal Color:", font=('Arial', 11)).grid(row=1, column=0, sticky=tk.W, pady=8)
        self.animal_color_var = tk.StringVar(value='Brown')
        ttk.Combobox(input_frame, textvariable=self.animal_color_var, 
                    values=['Brown', 'Black', 'White'], state='readonly', font=('Arial', 10)).grid(row=1, column=1, sticky='ew', pady=8)
        
        input_frame.columnconfigure(1, weight=1)
        
        # Buttons
        button_frame = ttk.Frame(self.animal_frame)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Classify Animal", 
                  command=self.predict_animal).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Reset", 
                  command=self.reset_animal).grid(row=0, column=1, padx=5)
        
        # Results
        self.animal_result_frame = ttk.LabelFrame(self.animal_frame, text="Classification Results", padding="15")
        self.animal_result_frame.pack(fill='x', padx=20, pady=10)
        
        self.animal_result_label = ttk.Label(self.animal_result_frame, text="Please select animal features and click 'Classify Animal'", 
                                           font=('Arial', 12), foreground='blue')
        self.animal_result_label.pack(pady=5)
        
        self.animal_prob_label = ttk.Label(self.animal_result_frame, text="", font=('Arial', 10))
        self.animal_prob_label.pack(pady=5)
        
        # Data preview
        self.create_data_preview(self.animal_frame, self.animal_data, "Animal Dataset Preview", 20, 10)
    
    def create_email_spam_tab(self):
        """Create Email Spam Detection Tab"""
        self.email_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.email_frame, text="📧 Email Spam Detection")
        
        # Load data
        self.email_data = self.load_email_data()
        if not self.email_data.empty:
            self.calculate_email_probabilities()
        
        # GUI Components
        title_label = ttk.Label(self.email_frame, text="Email Spam Detection System", 
                               font=('Arial', 16, 'bold'), foreground='darkred')
        title_label.pack(pady=10)
        
        # Input frame
        input_frame = ttk.LabelFrame(self.email_frame, text="Email Features", padding="15")
        input_frame.pack(fill='x', padx=20, pady=10)
        
        features = [
            ("Contains Offer:", 'offer_var', ['Yes', 'No'], 'Yes'),
            ("Contains Link:", 'link_var', ['Yes', 'No'], 'No'),
            ("Contains Greeting:", 'greeting_var', ['Yes', 'No'], 'Yes'),
            ("Known Sender:", 'known_var', ['Yes', 'No'], 'No')
        ]
        
        for i, (label, attr, values, default) in enumerate(features):
            ttk.Label(input_frame, text=label, font=('Arial', 11)).grid(row=i, column=0, sticky=tk.W, pady=8)
            var = tk.StringVar(value=default)
            setattr(self, attr, var)
            ttk.Combobox(input_frame, textvariable=var, values=values, state='readonly', font=('Arial', 10)).grid(row=i, column=1, sticky='ew', pady=8)
        
        input_frame.columnconfigure(1, weight=1)
        
        # Buttons
        button_frame = ttk.Frame(self.email_frame)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Detect Spam", 
                  command=self.predict_email).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Reset", 
                  command=self.reset_email).grid(row=0, column=1, padx=5)
        
        # Results
        self.email_result_frame = ttk.LabelFrame(self.email_frame, text="Detection Results", padding="15")
        self.email_result_frame.pack(fill='x', padx=20, pady=10)
        
        self.email_result_label = ttk.Label(self.email_result_frame, text="Please configure email features and click 'Detect Spam'", 
                                          font=('Arial', 12), foreground='blue')
        self.email_result_label.pack(pady=5)
        
        self.email_prob_label = ttk.Label(self.email_result_frame, text="", font=('Arial', 10))
        self.email_prob_label.pack(pady=5)
        
        # Data preview
        self.create_data_preview(self.email_frame, self.email_data, "Email Dataset Preview", 20, 10)
    
    def create_loan_approval_tab(self):
        """Create Loan Approval Prediction Tab"""
        self.loan_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.loan_frame, text="💰 Loan Approval")
        
        # Load data
        self.loan_data = self.load_loan_data()
        if not self.loan_data.empty:
            self.calculate_loan_probabilities()
        
        # GUI Components
        title_label = ttk.Label(self.loan_frame, text="Loan Approval Prediction System", 
                               font=('Arial', 16, 'bold'), foreground='darkblue')
        title_label.pack(pady=10)
        
        # Input frame
        input_frame = ttk.LabelFrame(self.loan_frame, text="Applicant Information", padding="15")
        input_frame.pack(fill='x', padx=20, pady=10)
        
        features = [
            ("Age Group:", 'loan_age_var', ['Young', 'Middle', 'Senior'], 'Middle'),
            ("Income Level:", 'loan_income_var', ['High', 'Low'], 'High'),
            ("Credit Score:", 'loan_credit_var', ['Good', 'Poor', 'Excellent'], 'Good'),
            ("Employment Status:", 'loan_employment_var', ['Employed', 'Unemployed', 'Retired'], 'Employed')
        ]
        
        for i, (label, attr, values, default) in enumerate(features):
            ttk.Label(input_frame, text=label, font=('Arial', 11)).grid(row=i, column=0, sticky=tk.W, pady=8)
            var = tk.StringVar(value=default)
            setattr(self, attr, var)
            ttk.Combobox(input_frame, textvariable=var, values=values, state='readonly', font=('Arial', 10)).grid(row=i, column=1, sticky='ew', pady=8)
        
        input_frame.columnconfigure(1, weight=1)
        
        # Buttons
        button_frame = ttk.Frame(self.loan_frame)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Predict Loan Approval", 
                  command=self.predict_loan).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Reset", 
                  command=self.reset_loan).grid(row=0, column=1, padx=5)
        
        # Results
        self.loan_result_frame = ttk.LabelFrame(self.loan_frame, text="Prediction Results", padding="15")
        self.loan_result_frame.pack(fill='x', padx=20, pady=10)
        
        self.loan_result_label = ttk.Label(self.loan_result_frame, text="Please enter applicant information and click 'Predict Loan Approval'", 
                                         font=('Arial', 12), foreground='blue')
        self.loan_result_label.pack(pady=5)
        
        self.loan_prob_label = ttk.Label(self.loan_result_frame, text="", font=('Arial', 10))
        self.loan_prob_label.pack(pady=5)
        
        # Data preview
        self.create_data_preview(self.loan_frame, self.loan_data, "Loan Dataset Preview", 20, 10)
    
    def create_accident_prediction_tab(self):
        """Create Accident Prediction Tab"""
        self.accident_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.accident_frame, text="🚗 Accident Prediction")
        
        # Load data
        self.accident_data = self.load_accident_data()
        if not self.accident_data.empty:
            self.calculate_accident_probabilities()
        
        # GUI Components
        title_label = ttk.Label(self.accident_frame, text="Accident Prediction System", 
                               font=('Arial', 16, 'bold'), foreground='darkorange')
        title_label.pack(pady=10)
        
        # Input frame
        input_frame = ttk.LabelFrame(self.accident_frame, text="Current Conditions", padding="15")
        input_frame.pack(fill='x', padx=20, pady=10)
        
        features = [
            ("Weather Condition:", 'accident_weather_var', ['Rain', 'Snow', 'Clear'], 'Rain'),
            ("Road Condition:", 'accident_road_var', ['Good', 'Bad'], 'Good'),
            ("Traffic Condition:", 'accident_traffic_var', ['Light', 'Normal', 'Heavy'], 'Light'),
            ("Engine Problem:", 'accident_engine_var', ['Yes', 'No'], 'No')
        ]
        
        for i, (label, attr, values, default) in enumerate(features):
            ttk.Label(input_frame, text=label, font=('Arial', 11)).grid(row=i, column=0, sticky=tk.W, pady=8)
            var = tk.StringVar(value=default)
            setattr(self, attr, var)
            ttk.Combobox(input_frame, textvariable=var, values=values, state='readonly', font=('Arial', 10)).grid(row=i, column=1, sticky='ew', pady=8)
        
        input_frame.columnconfigure(1, weight=1)
        
        # Buttons
        button_frame = ttk.Frame(self.accident_frame)
        button_frame.pack(pady=10)
        
        ttk.Button(button_frame, text="Predict Accident Risk", 
                  command=self.predict_accident).grid(row=0, column=0, padx=5)
        ttk.Button(button_frame, text="Reset", 
                  command=self.reset_accident).grid(row=0, column=1, padx=5)
        
        # Results
        self.accident_result_frame = ttk.LabelFrame(self.accident_frame, text="Prediction Results", padding="15")
        self.accident_result_frame.pack(fill='x', padx=20, pady=10)
        
        self.accident_result_label = ttk.Label(self.accident_result_frame, text="Please set current conditions and click 'Predict Accident Risk'", 
                                             font=('Arial', 12), foreground='blue')
        self.accident_result_label.pack(pady=5)
        
        self.accident_prob_label = ttk.Label(self.accident_result_frame, text="", font=('Arial', 10))
        self.accident_prob_label.pack(pady=5)
        
        self.accident_risk_label = ttk.Label(self.accident_result_frame, text="", font=('Arial', 11, 'bold'))
        self.accident_risk_label.pack(pady=5)
        
        # Data preview
        self.create_data_preview(self.accident_frame, self.accident_data, "Accident Dataset Preview", 20, 10)
    
    def create_data_preview(self, parent, data, title, padx, pady):
        """Create a data preview section for any dataset"""
        if data.empty:
            return
            
        data_frame = ttk.LabelFrame(parent, text=title, padding="10")
        data_frame.pack(fill='both', expand=True, padx=padx, pady=pady)
        
        # Treeview
        tree = ttk.Treeview(data_frame, show='headings', height=6)
        
        # Configure columns based on dataset
        columns = list(data.columns)
        tree['columns'] = columns
        
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        # Scrollbar
        scrollbar = ttk.Scrollbar(data_frame, orient='vertical', command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        
        tree.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')
        
        # Populate data
        for _, row in data.iterrows():
            tree.insert('', 'end', values=tuple(row))
    
    # Data Loading Methods
    def load_animal_data(self):
        try:
            data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP Projct/AnimalInformation.csv")
            data.columns = ['Index', 'Animal', 'Size', 'Color', 'Pettable']
            return data
        except:
            return pd.DataFrame()
    
    def load_email_data(self):
        try:
            data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP Projct/EmailSpamDetectionUpdated.csv")
            data.columns = ['ID', 'Offer', 'Link', 'Greeting', 'Known', 'Spam']
            return data
        except:
            return pd.DataFrame()
    
    def load_loan_data(self):
        try:
            data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP Projct/LoanApprovalupdated.csv")
            data.columns = ['ID', 'AgeGroup', 'IncomeLevel', 'CreditScore', 'EmploymentStatus', 'LoanApproved']
            return data
        except:
            return pd.DataFrame()
    
    def load_accident_data(self):
        try:
            data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP Projct/weatherAndRoadCondition.csv")
            data.columns = ['Index', 'Weather', 'Road', 'Traffic', 'Engine', 'Accident']
            return data
        except:
            return pd.DataFrame()
    
    # Probability Calculation Methods
    def calculate_animal_probabilities(self):
        if self.animal_data.empty:
            self.animal_Pyes = 0.5
            self.animal_Pno = 0.5
            return
            
        self.animal_Pyes = len(self.animal_data[self.animal_data['Pettable'] == 'Yes']) / len(self.animal_data)
        self.animal_Pno = len(self.animal_data[self.animal_data['Pettable'] == 'No']) / len(self.animal_data)
        
        yes_data = self.animal_data[self.animal_data['Pettable'] == 'Yes']
        no_data = self.animal_data[self.animal_data['Pettable'] == 'No']
        
        # Size probabilities
        for size in ['Small', 'Medium', 'Big']:
            setattr(self, f'animal_P{size.lower()}Yes', 
                   len(yes_data[yes_data['Size'] == size]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'animal_P{size.lower()}No', 
                   len(no_data[no_data['Size'] == size]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Color probabilities
        for color in ['Brown', 'Black', 'White']:
            setattr(self, f'animal_P{color.lower()}Yes', 
                   len(yes_data[yes_data['Color'] == color]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'animal_P{color.lower()}No', 
                   len(no_data[no_data['Color'] == color]) / len(no_data) if len(no_data) > 0 else 0)
    
    def calculate_email_probabilities(self):
        if self.email_data.empty:
            self.email_Pyes = 0.5
            self.email_Pno = 0.5
            return
            
        self.email_Pyes = len(self.email_data[self.email_data['Spam'] == 'Yes']) / len(self.email_data)
        self.email_Pno = len(self.email_data[self.email_data['Spam'] == 'No']) / len(self.email_data)
        
        yes_data = self.email_data[self.email_data['Spam'] == 'Yes']
        no_data = self.email_data[self.email_data['Spam'] == 'No']
        
        features = ['Offer', 'Link', 'Greeting', 'Known']
        for feature in features:
            for value in ['Yes', 'No']:
                setattr(self, f'email_P{value.lower()}{feature}Yes',
                       len(yes_data[yes_data[feature] == value]) / len(yes_data) if len(yes_data) > 0 else 0)
                setattr(self, f'email_P{value.lower()}{feature}No',
                       len(no_data[no_data[feature] == value]) / len(no_data) if len(no_data) > 0 else 0)
    
    def calculate_loan_probabilities(self):
        if self.loan_data.empty:
            self.loan_Pyes = 0.5
            self.loan_Pno = 0.5
            return
            
        self.loan_Pyes = len(self.loan_data[self.loan_data['LoanApproved'] == 'Yes']) / len(self.loan_data)
        self.loan_Pno = len(self.loan_data[self.loan_data['LoanApproved'] == 'No']) / len(self.loan_data)
        
        yes_data = self.loan_data[self.loan_data['LoanApproved'] == 'Yes']
        no_data = self.loan_data[self.loan_data['LoanApproved'] == 'No']
        
        # Age Group
        for age in ['Young', 'Middle', 'Senior']:
            setattr(self, f'loan_P{age.lower()}Yes',
                   len(yes_data[yes_data['AgeGroup'] == age]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'loan_P{age.lower()}No',
                   len(no_data[no_data['AgeGroup'] == age]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Income Level
        for income in ['High', 'Low']:
            setattr(self, f'loan_P{income.lower()}Yes',
                   len(yes_data[yes_data['IncomeLevel'] == income]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'loan_P{income.lower()}No',
                   len(no_data[no_data['IncomeLevel'] == income]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Credit Score
        for credit in ['Good', 'Poor', 'Excellent']:
            setattr(self, f'loan_P{credit.lower()}Yes',
                   len(yes_data[yes_data['CreditScore'] == credit]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'loan_P{credit.lower()}No',
                   len(no_data[no_data['CreditScore'] == credit]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Employment Status
        for employment in ['Employed', 'Unemployed', 'Retired']:
            setattr(self, f'loan_P{employment.lower()}Yes',
                   len(yes_data[yes_data['EmploymentStatus'] == employment]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'loan_P{employment.lower()}No',
                   len(no_data[no_data['EmploymentStatus'] == employment]) / len(no_data) if len(no_data) > 0 else 0)
    
    def calculate_accident_probabilities(self):
        if self.accident_data.empty:
            self.accident_Pyes = 0.3
            self.accident_Pno = 0.7
            return
            
        self.accident_Pyes = len(self.accident_data[self.accident_data['Accident'] == 'Yes']) / len(self.accident_data)
        self.accident_Pno = len(self.accident_data[self.accident_data['Accident'] == 'No']) / len(self.accident_data)
        
        yes_data = self.accident_data[self.accident_data['Accident'] == 'Yes']
        no_data = self.accident_data[self.accident_data['Accident'] == 'No']
        
        # Weather
        for weather in ['Rain', 'Snow', 'Clear']:
            setattr(self, f'accident_P{weather.lower()}Yes',
                   len(yes_data[yes_data['Weather'] == weather]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'accident_P{weather.lower()}No',
                   len(no_data[no_data['Weather'] == weather]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Road Condition
        for road in ['Good', 'Bad']:
            setattr(self, f'accident_P{road.lower()}Yes',
                   len(yes_data[yes_data['Road'] == road]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'accident_P{road.lower()}No',
                   len(no_data[no_data['Road'] == road]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Traffic
        for traffic in ['Light', 'Normal', 'Heavy']:
            setattr(self, f'accident_P{traffic.lower()}Yes',
                   len(yes_data[yes_data['Traffic'] == traffic]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'accident_P{traffic.lower()}No',
                   len(no_data[no_data['Traffic'] == traffic]) / len(no_data) if len(no_data) > 0 else 0)
        
        # Engine Problem
        for engine in ['Yes', 'No']:
            setattr(self, f'accident_Pengine{engine}Yes',
                   len(yes_data[yes_data['Engine'] == engine]) / len(yes_data) if len(yes_data) > 0 else 0)
            setattr(self, f'accident_Pengine{engine}No',
                   len(no_data[no_data['Engine'] == engine]) / len(no_data) if len(no_data) > 0 else 0)
    
    # Prediction Methods
    def predict_animal(self):
        if self.animal_data.empty:
            messagebox.showerror("Error", "Animal dataset not loaded.")
            return
        
        size = self.animal_size_var.get()
        color = self.animal_color_var.get()
        
        size_prob_yes = getattr(self, f'animal_P{size.lower()}Yes', 0)
        size_prob_no = getattr(self, f'animal_P{size.lower()}No', 0)
        color_prob_yes = getattr(self, f'animal_P{color.lower()}Yes', 0)
        color_prob_no = getattr(self, f'animal_P{color.lower()}No', 0)
        
        Prob_yes = size_prob_yes * color_prob_yes * self.animal_Pyes
        Prob_no = size_prob_no * color_prob_no * self.animal_Pno
        
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        if Prob_yes > Prob_no:
            self.animal_result_label.config(text="Prediction: ✓ CAN BE PETTED", foreground='green')
        else:
            self.animal_result_label.config(text="Prediction: ✗ CANNOT BE PETTED", foreground='red')
        
        self.animal_prob_label.config(
            text=f"Probability - Yes: {prob_yes_pct:.2f}% | No: {prob_no_pct:.2f}%"
        )
        self.status_var.set(f"Animal Classification: {size} {color} animal - {'Pettable' if Prob_yes > Prob_no else 'Not Pettable'}")
    
    def predict_email(self):
        if self.email_data.empty:
            messagebox.showerror("Error", "Email dataset not loaded.")
            return
        
        features = {
            'Offer': self.offer_var.get(),
            'Link': self.link_var.get(),
            'Greeting': self.greeting_var.get(),
            'Known': self.known_var.get()
        }
        
        Prob_yes = self.email_Pyes
        Prob_no = self.email_Pno
        
        for feature, value in features.items():
            Prob_yes *= getattr(self, f'email_P{value.lower()}{feature}Yes', 0)
            Prob_no *= getattr(self, f'email_P{value.lower()}{feature}No', 0)
        
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        if Prob_yes > Prob_no:
            self.email_result_label.config(text="🚫 DETECTED: SPAM EMAIL", foreground='red')
        else:
            self.email_result_label.config(text="✅ DETECTED: LEGITIMATE EMAIL", foreground='green')
        
        self.email_prob_label.config(
            text=f"Spam Probability: {prob_yes_pct:.2f}% | Legitimate Probability: {prob_no_pct:.2f}%"
        )
        self.status_var.set(f"Email Analysis: {'SPAM' if Prob_yes > Prob_no else 'Legitimate'} email detected")
    
    def predict_loan(self):
        if self.loan_data.empty:
            messagebox.showerror("Error", "Loan dataset not loaded.")
            return
        
        age = self.loan_age_var.get()
        income = self.loan_income_var.get()
        credit = self.loan_credit_var.get()
        employment = self.loan_employment_var.get()
        
        age_prob_yes = getattr(self, f'loan_P{age.lower()}Yes', 0)
        age_prob_no = getattr(self, f'loan_P{age.lower()}No', 0)
        income_prob_yes = getattr(self, f'loan_P{income.lower()}Yes', 0)
        income_prob_no = getattr(self, f'loan_P{income.lower()}No', 0)
        credit_prob_yes = getattr(self, f'loan_P{credit.lower()}Yes', 0)
        credit_prob_no = getattr(self, f'loan_P{credit.lower()}No', 0)
        employment_prob_yes = getattr(self, f'loan_P{employment.lower()}Yes', 0)
        employment_prob_no = getattr(self, f'loan_P{employment.lower()}No', 0)
        
        Prob_yes = age_prob_yes * income_prob_yes * credit_prob_yes * employment_prob_yes * self.loan_Pyes
        Prob_no = age_prob_no * income_prob_no * credit_prob_no * employment_prob_no * self.loan_Pno
        
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        if Prob_yes > Prob_no:
            self.loan_result_label.config(text="✅ PREDICTION: LOAN APPROVED", foreground='green')
        else:
            self.loan_result_label.config(text="❌ PREDICTION: LOAN NOT APPROVED", foreground='red')
        
        self.loan_prob_label.config(
            text=f"Approval Probability: {prob_yes_pct:.2f}% | Rejection Probability: {prob_no_pct:.2f}%"
        )
        self.status_var.set(f"Loan Prediction: {'APPROVED' if Prob_yes > Prob_no else 'REJECTED'}")
    
    def predict_accident(self):
        if self.accident_data.empty:
            messagebox.showerror("Error", "Accident dataset not loaded.")
            return
        
        weather = self.accident_weather_var.get()
        road = self.accident_road_var.get()
        traffic = self.accident_traffic_var.get()
        engine = self.accident_engine_var.get()
        
        weather_prob_yes = getattr(self, f'accident_P{weather.lower()}Yes', 0)
        weather_prob_no = getattr(self, f'accident_P{weather.lower()}No', 0)
        road_prob_yes = getattr(self, f'accident_P{road.lower()}Yes', 0)
        road_prob_no = getattr(self, f'accident_P{road.lower()}No', 0)
        traffic_prob_yes = getattr(self, f'accident_P{traffic.lower()}Yes', 0)
        traffic_prob_no = getattr(self, f'accident_P{traffic.lower()}No', 0)
        
        if engine == 'Yes':
            engine_prob_yes = self.accident_PengineYesYes
            engine_prob_no = self.accident_PengineYesNo
        else:
            engine_prob_yes = self.accident_PengineNoYes
            engine_prob_no = self.accident_PengineNoNo
        
        Prob_yes = weather_prob_yes * road_prob_yes * traffic_prob_yes * engine_prob_yes * self.accident_Pyes
        Prob_no = weather_prob_no * road_prob_no * traffic_prob_no * engine_prob_no * self.accident_Pno
        
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        # Determine risk level
        if prob_yes_pct >= 70:
            risk_level = "🚨 HIGH RISK"
            risk_color = "red"
        elif prob_yes_pct >= 40:
            risk_level = "⚠️ MODERATE RISK"
            risk_color = "orange"
        else:
            risk_level = "✅ LOW RISK"
            risk_color = "green"
        
        if Prob_yes > Prob_no:
            self.accident_result_label.config(text="PREDICTION: ACCIDENT LIKELY", foreground='red')
        else:
            self.accident_result_label.config(text="PREDICTION: ACCIDENT UNLIKELY", foreground='green')
        
        self.accident_prob_label.config(
            text=f"Accident Probability: {prob_yes_pct:.2f}% | Safe Probability: {prob_no_pct:.2f}%"
        )
        self.accident_risk_label.config(text=f"Risk Level: {risk_level}", foreground=risk_color)
        self.status_var.set(f"Accident Prediction: {risk_level}")
    
    # Reset Methods
    def reset_animal(self):
        self.animal_size_var.set('Medium')
        self.animal_color_var.set('Brown')
        self.animal_result_label.config(text="Please select animal features and click 'Classify Animal'", foreground='blue')
        self.animal_prob_label.config(text="")
        self.status_var.set("Animal classification reset")
    
    def reset_email(self):
        self.offer_var.set('Yes')
        self.link_var.set('No')
        self.greeting_var.set('Yes')
        self.known_var.set('No')
        self.email_result_label.config(text="Please configure email features and click 'Detect Spam'", foreground='blue')
        self.email_prob_label.config(text="")
        self.status_var.set("Email detection reset")
    
    def reset_loan(self):
        self.loan_age_var.set('Middle')
        self.loan_income_var.set('High')
        self.loan_credit_var.set('Good')
        self.loan_employment_var.set('Employed')
        self.loan_result_label.config(text="Please enter applicant information and click 'Predict Loan Approval'", foreground='blue')
        self.loan_prob_label.config(text="")
        self.status_var.set("Loan prediction reset")
    
    def reset_accident(self):
        self.accident_weather_var.set('Rain')
        self.accident_road_var.set('Good')
        self.accident_traffic_var.set('Light')
        self.accident_engine_var.set('No')
        self.accident_result_label.config(text="Please set current conditions and click 'Predict Accident Risk'", foreground='blue')
        self.accident_prob_label.config(text="")
        self.accident_risk_label.config(text="")
        self.status_var.set("Accident prediction reset")

def main():
    root = tk.Tk()
    app = UnifiedNaiveBayesApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()