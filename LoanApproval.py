import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import os
import sys

class LoanApprovalPredictorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Loan Approval Prediction System - Naive Bayes")
        self.root.geometry("950x750")
        self.root.configure(bg='#f0f0f0')
        
        # Load and prepare data
        self.load_data()
        self.calculate_probabilities()
        
        # Create GUI
        self.create_gui()
        
    def load_data(self):
        """Load and prepare the dataset"""
        try:
            self.data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP/LoanApprovalupdated.csv")
            # Clean column names
            self.data.columns = ['ID', 'AgeGroup', 'IncomeLevel', 'CreditScore', 'EmploymentStatus', 'LoanApproved']
            print("Dataset loaded successfully!")
        except FileNotFoundError:
            messagebox.showerror("Error", "Dataset file not found. Please check the file path.")
            self.data = pd.DataFrame()
        except Exception as e:
            messagebox.showerror("Error", f"Error loading dataset: {str(e)}")
            self.data = pd.DataFrame()
        
    def calculate_probabilities(self):
        """Calculate all necessary probabilities"""
        if self.data.empty:
            # Use default values if no data
            self.Pyes = 0.5
            self.Pno = 0.5
            return
            
        # Prior probabilities
        self.Pyes = len(self.data[self.data['LoanApproved'] == 'Yes']) / len(self.data)
        self.Pno = len(self.data[self.data['LoanApproved'] == 'No']) / len(self.data)
        
        # Conditional probabilities for each feature
        yes_data = self.data[self.data['LoanApproved'] == 'Yes']
        no_data = self.data[self.data['LoanApproved'] == 'No']
        
        # Age Group probabilities
        self.PyoungYes = len(yes_data[yes_data['AgeGroup'] == 'Young']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PyoungNo = len(no_data[no_data['AgeGroup'] == 'Young']) / len(no_data) if len(no_data) > 0 else 0
        self.PmiddleYes = len(yes_data[yes_data['AgeGroup'] == 'Middle']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PmiddleNo = len(no_data[no_data['AgeGroup'] == 'Middle']) / len(no_data) if len(no_data) > 0 else 0
        self.PseniorYes = len(yes_data[yes_data['AgeGroup'] == 'Senior']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PseniorNo = len(no_data[no_data['AgeGroup'] == 'Senior']) / len(no_data) if len(no_data) > 0 else 0
        
        # Income Level probabilities
        self.PhighYes = len(yes_data[yes_data['IncomeLevel'] == 'High']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PhighNo = len(no_data[no_data['IncomeLevel'] == 'High']) / len(no_data) if len(no_data) > 0 else 0
        self.PlowYes = len(yes_data[yes_data['IncomeLevel'] == 'Low']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PlowNo = len(no_data[no_data['IncomeLevel'] == 'Low']) / len(no_data) if len(no_data) > 0 else 0
        
        # Credit Score probabilities
        self.PgoodYes = len(yes_data[yes_data['CreditScore'] == 'Good']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PgoodNo = len(no_data[no_data['CreditScore'] == 'Good']) / len(no_data) if len(no_data) > 0 else 0
        self.PpoorYes = len(yes_data[yes_data['CreditScore'] == 'Poor']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PpoorNo = len(no_data[no_data['CreditScore'] == 'Poor']) / len(no_data) if len(no_data) > 0 else 0
        self.PexcellentYes = len(yes_data[yes_data['CreditScore'] == 'Excellent']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PexcellentNo = len(no_data[no_data['CreditScore'] == 'Excellent']) / len(no_data) if len(no_data) > 0 else 0
        
        # Employment Status probabilities
        self.PemployedYes = len(yes_data[yes_data['EmploymentStatus'] == 'Employed']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PemployedNo = len(no_data[no_data['EmploymentStatus'] == 'Employed']) / len(no_data) if len(no_data) > 0 else 0
        self.PunemployedYes = len(yes_data[yes_data['EmploymentStatus'] == 'Unemployed']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PunemployedNo = len(no_data[no_data['EmploymentStatus'] == 'Unemployed']) / len(no_data) if len(no_data) > 0 else 0
        self.PretiredYes = len(yes_data[yes_data['EmploymentStatus'] == 'Retired']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PretiredNo = len(no_data[no_data['EmploymentStatus'] == 'Retired']) / len(no_data) if len(no_data) > 0 else 0
    
    def create_gui(self):
        """Create the GUI components"""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights for responsiveness
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Loan Approval Prediction System", 
                               font=('Arial', 18, 'bold'), foreground='darkblue')
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 15))
        
        # Subtitle
        subtitle_label = ttk.Label(main_frame, text="Using Naive Bayes Classification", 
                                  font=('Arial', 12), foreground='gray')
        subtitle_label.grid(row=1, column=0, columnspan=2, pady=(0, 20))
        
        # Input frame
        input_frame = ttk.LabelFrame(main_frame, text="Applicant Information", padding="15")
        input_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        input_frame.columnconfigure(1, weight=1)
        
        # Age Group selection
        ttk.Label(input_frame, text="Age Group:", font=('Arial', 11)).grid(
            row=0, column=0, sticky=tk.W, pady=8)
        
        self.age_var = tk.StringVar(value='Middle')
        age_combo = ttk.Combobox(input_frame, textvariable=self.age_var, 
                                values=['Young', 'Middle', 'Senior'], 
                                state='readonly', font=('Arial', 10))
        age_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Income Level selection
        ttk.Label(input_frame, text="Income Level:", font=('Arial', 11)).grid(
            row=1, column=0, sticky=tk.W, pady=8)
        
        self.income_var = tk.StringVar(value='High')
        income_combo = ttk.Combobox(input_frame, textvariable=self.income_var, 
                                   values=['High', 'Low'], 
                                   state='readonly', font=('Arial', 10))
        income_combo.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Credit Score selection
        ttk.Label(input_frame, text="Credit Score:", font=('Arial', 11)).grid(
            row=2, column=0, sticky=tk.W, pady=8)
        
        self.credit_var = tk.StringVar(value='Good')
        credit_combo = ttk.Combobox(input_frame, textvariable=self.credit_var, 
                                   values=['Good', 'Poor', 'Excellent'], 
                                   state='readonly', font=('Arial', 10))
        credit_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Employment Status selection
        ttk.Label(input_frame, text="Employment Status:", font=('Arial', 11)).grid(
            row=3, column=0, sticky=tk.W, pady=8)
        
        self.employment_var = tk.StringVar(value='Employed')
        employment_combo = ttk.Combobox(input_frame, textvariable=self.employment_var, 
                                       values=['Employed', 'Unemployed', 'Retired'], 
                                       state='readonly', font=('Arial', 10))
        employment_combo.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Buttons frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=20)
        
        # Predict button
        predict_btn = ttk.Button(button_frame, text="Predict Loan Approval", 
                                command=self.predict_loan, style='Accent.TButton')
        predict_btn.grid(row=0, column=0, padx=10, ipadx=20)
        
        # Reset button
        reset_btn = ttk.Button(button_frame, text="Reset", 
                              command=self.reset_fields)
        reset_btn.grid(row=0, column=1, padx=10, ipadx=20)
        
        # Analysis button
        analysis_btn = ttk.Button(button_frame, text="Show Analysis", 
                                 command=self.show_analysis)
        analysis_btn.grid(row=0, column=2, padx=10, ipadx=20)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Prediction Results", padding="15")
        results_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        results_frame.columnconfigure(0, weight=1)
        
        # Result labels
        self.result_label = ttk.Label(results_frame, text="Please enter applicant information and click 'Predict Loan Approval'", 
                                     font=('Arial', 12), foreground='blue')
        self.result_label.grid(row=0, column=0, pady=5)
        
        self.probability_label = ttk.Label(results_frame, text="", font=('Arial', 10))
        self.probability_label.grid(row=1, column=0, pady=5)
        
        self.details_label = ttk.Label(results_frame, text="", font=('Arial', 9), foreground='darkgreen')
        self.details_label.grid(row=2, column=0, pady=5)
        
        # Analysis frame (initially hidden)
        self.analysis_frame = ttk.LabelFrame(main_frame, text="Detailed Analysis", padding="10")
        
        # Data preview frame
        data_frame = ttk.LabelFrame(main_frame, text="Training Dataset Preview", padding="10")
        data_frame.grid(row=6, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(0, weight=1)
        
        # Treeview for data
        self.tree = ttk.Treeview(data_frame, columns=('ID', 'AgeGroup', 'IncomeLevel', 'CreditScore', 'EmploymentStatus', 'LoanApproved'), 
                                show='headings', height=8)
        
        # Define headings
        self.tree.heading('ID', text='ID')
        self.tree.heading('AgeGroup', text='Age Group')
        self.tree.heading('IncomeLevel', text='Income Level')
        self.tree.heading('CreditScore', text='Credit Score')
        self.tree.heading('EmploymentStatus', text='Employment Status')
        self.tree.heading('LoanApproved', text='Loan Approved')
        
        # Configure column widths
        self.tree.column('ID', width=50)
        self.tree.column('AgeGroup', width=80)
        self.tree.column('IncomeLevel', width=90)
        self.tree.column('CreditScore', width=90)
        self.tree.column('EmploymentStatus', width=120)
        self.tree.column('LoanApproved', width=100)
        
        # Scrollbar for treeview
        scrollbar = ttk.Scrollbar(data_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Populate treeview with data
        self.populate_data_preview()
        
        # Configure row weights for main frame
        main_frame.rowconfigure(6, weight=1)
    
    def populate_data_preview(self):
        """Populate the treeview with dataset"""
        if not self.data.empty:
            for _, row in self.data.iterrows():
                self.tree.insert('', tk.END, values=(
                    row['ID'], row['AgeGroup'], row['IncomeLevel'], 
                    row['CreditScore'], row['EmploymentStatus'], row['LoanApproved']
                ))
    
    def predict_loan(self):
        """Perform loan prediction based on user input"""
        if self.data.empty:
            messagebox.showerror("Error", "No data loaded. Cannot perform prediction.")
            return
            
        # Get user selections
        age = self.age_var.get()
        income = self.income_var.get()
        credit = self.credit_var.get()
        employment = self.employment_var.get()
        
        if not all([age, income, credit, employment]):
            messagebox.showwarning("Input Error", "Please select all applicant information.")
            return
        
        # Get conditional probabilities based on selection
        # For Age Group
        age_prob_yes = getattr(self, f'P{age.lower()}Yes', 0)
        age_prob_no = getattr(self, f'P{age.lower()}No', 0)
        
        # For Income Level
        income_prob_yes = getattr(self, f'P{income.lower()}Yes', 0)
        income_prob_no = getattr(self, f'P{income.lower()}No', 0)
        
        # For Credit Score
        credit_prob_yes = getattr(self, f'P{credit.lower()}Yes', 0)
        credit_prob_no = getattr(self, f'P{credit.lower()}No', 0)
        
        # For Employment Status
        employment_prob_yes = getattr(self, f'P{employment.lower()}Yes', 0)
        employment_prob_no = getattr(self, f'P{employment.lower()}No', 0)
        
        # Calculate probabilities
        Prob_yes = age_prob_yes * income_prob_yes * credit_prob_yes * employment_prob_yes * self.Pyes
        Prob_no = age_prob_no * income_prob_no * credit_prob_no * employment_prob_no * self.Pno
        
        # Normalize probabilities (convert to percentages)
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        # Display results
        if Prob_yes > Prob_no:
            self.result_label.config(text="✅ PREDICTION: LOAN APPROVED", foreground='green')
            result_text = "Loan is likely to be APPROVED"
        else:
            self.result_label.config(text="❌ PREDICTION: LOAN NOT APPROVED", foreground='red')
            result_text = "Loan is likely to be REJECTED"
        
        self.probability_label.config(
            text=f"Approval Probability: {prob_yes_pct:.2f}% | Rejection Probability: {prob_no_pct:.2f}%"
        )
        
        # Show applicant details
        details_text = f"Applicant: {age} age, {income} income, {credit} credit, {employment}"
        self.details_label.config(text=details_text)
        
        # Store current prediction for analysis
        self.current_prediction = {
            'age': age,
            'income': income,
            'credit': credit,
            'employment': employment,
            'prob_yes': prob_yes_pct,
            'prob_no': prob_no_pct,
            'result': result_text
        }
        
        # Show detailed analysis in console
        print(f"\n=== Loan Application Analysis ===")
        print(f"Applicant: {age} age, {income} income, {credit} credit, {employment}")
        print(f"Approval Probability: {prob_yes_pct:.2f}%")
        print(f"Rejection Probability: {prob_no_pct:.2f}%")
        print(f"Result: {result_text}")
    
    def show_analysis(self):
        """Show detailed probability analysis"""
        if not hasattr(self, 'current_prediction'):
            messagebox.showinfo("Analysis", "Please make a prediction first to see detailed analysis.")
            return
        
        # Create analysis window
        analysis_window = tk.Toplevel(self.root)
        analysis_window.title("Detailed Probability Analysis")
        analysis_window.geometry("600x400")
        analysis_window.configure(bg='white')
        
        # Analysis content
        analysis_frame = ttk.Frame(analysis_window, padding="20")
        analysis_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(analysis_frame, text="Detailed Probability Analysis", 
                 font=('Arial', 16, 'bold')).pack(pady=(0, 20))
        
        # Applicant info
        applicant_info = f"Applicant Profile:\n• Age Group: {self.current_prediction['age']}\n• Income Level: {self.current_prediction['income']}\n• Credit Score: {self.current_prediction['credit']}\n• Employment Status: {self.current_prediction['employment']}"
        ttk.Label(analysis_frame, text=applicant_info, font=('Arial', 11)).pack(pady=10, anchor=tk.W)
        
        # Probabilities
        prob_info = f"Probabilities:\n• Approval Likelihood: {self.current_prediction['prob_yes']:.2f}%\n• Rejection Likelihood: {self.current_prediction['prob_no']:.2f}%"
        ttk.Label(analysis_frame, text=prob_info, font=('Arial', 11)).pack(pady=10, anchor=tk.W)
        
        # Factors affecting decision
        factors_text = "Key Factors Considered:\n• Age Group\n• Income Level\n• Credit Score\n• Employment Status\n\nUsing Naive Bayes Classification"
        ttk.Label(analysis_frame, text=factors_text, font=('Arial', 10)).pack(pady=10, anchor=tk.W)
        
        # Final recommendation
        recommendation = f"Final Recommendation: {self.current_prediction['result']}"
        ttk.Label(analysis_frame, text=recommendation, 
                 font=('Arial', 12, 'bold'), 
                 foreground='green' if 'APPROVED' in self.current_prediction['result'] else 'red').pack(pady=20)
    
    def reset_fields(self):
        """Reset all input fields to default values"""
        self.age_var.set('Middle')
        self.income_var.set('High')
        self.credit_var.set('Good')
        self.employment_var.set('Employed')
        self.result_label.config(
            text="Please enter applicant information and click 'Predict Loan Approval'", 
            foreground='blue'
        )
        self.probability_label.config(text="")
        self.details_label.config(text="")
        
        # Hide analysis frame if visible
        if hasattr(self, 'analysis_frame') and self.analysis_frame.winfo_ismapped():
            self.analysis_frame.grid_forget()

def main():
    # Create main window
    root = tk.Tk()
    
    # Set window icon and title
    root.title("Loan Approval Prediction System")
    
    # Create application
    app = LoanApprovalPredictorGUI(root)
    
    # Make window responsive
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    
    # Start the GUI event loop
    root.mainloop()

if __name__ == "__main__":
    main()