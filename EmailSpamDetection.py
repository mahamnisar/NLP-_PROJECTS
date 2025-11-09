import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import os
import sys

class EmailSpamClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Email Spam Detection System - Naive Bayes")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f0f0')
        
        # Load and prepare data
        self.load_data()
        self.calculate_probabilities()
        
        # Create GUI
        self.create_gui()
        
    def load_data(self):
        """Load and prepare the dataset"""
        try:
            self.data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP/EmailSpamDetectionUpdated.csv")
            # Clean column names (remove extra backslash n)
            self.data.columns = ['ID', 'Offer', 'Link', 'Greeting', 'Known', 'Spam']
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
        self.Pyes = len(self.data[self.data['Spam'] == 'Yes']) / len(self.data)
        self.Pno = len(self.data[self.data['Spam'] == 'No']) / len(self.data)
        
        # Conditional probabilities for each feature
        yes_data = self.data[self.data['Spam'] == 'Yes']
        no_data = self.data[self.data['Spam'] == 'No']
        
        # Offer probabilities
        self.PofferYes = len(yes_data[yes_data['Offer'] == 'Yes']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PofferNo = len(no_data[no_data['Offer'] == 'Yes']) / len(no_data) if len(no_data) > 0 else 0
        self.PnoOfferYes = len(yes_data[yes_data['Offer'] == 'No']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PnoOfferNo = len(no_data[no_data['Offer'] == 'No']) / len(no_data) if len(no_data) > 0 else 0
        
        # Link probabilities
        self.PlinkYes = len(yes_data[yes_data['Link'] == 'Yes']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PlinkNo = len(no_data[no_data['Link'] == 'Yes']) / len(no_data) if len(no_data) > 0 else 0
        self.PnoLinkYes = len(yes_data[yes_data['Link'] == 'No']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PnoLinkNo = len(no_data[no_data['Link'] == 'No']) / len(no_data) if len(no_data) > 0 else 0
        
        # Greeting probabilities
        self.PgreetingYes = len(yes_data[yes_data['Greeting'] == 'Yes']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PgreetingNo = len(no_data[no_data['Greeting'] == 'Yes']) / len(no_data) if len(no_data) > 0 else 0
        self.PnoGreetingYes = len(yes_data[yes_data['Greeting'] == 'No']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PnoGreetingNo = len(no_data[no_data['Greeting'] == 'No']) / len(no_data) if len(no_data) > 0 else 0
        
        # Known sender probabilities
        self.PknownYes = len(yes_data[yes_data['Known'] == 'Yes']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PknownNo = len(no_data[no_data['Known'] == 'Yes']) / len(no_data) if len(no_data) > 0 else 0
        self.PnotKnownYes = len(yes_data[yes_data['Known'] == 'No']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PnotKnownNo = len(no_data[no_data['Known'] == 'No']) / len(no_data) if len(no_data) > 0 else 0
    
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
        title_label = ttk.Label(main_frame, text="Email Spam Detection System", 
                               font=('Arial', 18, 'bold'), foreground='darkred')
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Subtitle
        subtitle_label = ttk.Label(main_frame, text="Using Naive Bayes Classification", 
                                  font=('Arial', 12), foreground='gray')
        subtitle_label.grid(row=1, column=0, columnspan=2, pady=(0, 20))
        
        # Input frame
        input_frame = ttk.LabelFrame(main_frame, text="Email Features", padding="15")
        input_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        input_frame.columnconfigure(1, weight=1)
        
        # Contains Offer selection
        ttk.Label(input_frame, text="Contains Offer:", font=('Arial', 11)).grid(
            row=0, column=0, sticky=tk.W, pady=8)
        
        self.offer_var = tk.StringVar(value='Yes')
        offer_combo = ttk.Combobox(input_frame, textvariable=self.offer_var, 
                                  values=['Yes', 'No'], state='readonly', font=('Arial', 10))
        offer_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Contains Link selection
        ttk.Label(input_frame, text="Contains Link:", font=('Arial', 11)).grid(
            row=1, column=0, sticky=tk.W, pady=8)
        
        self.link_var = tk.StringVar(value='No')
        link_combo = ttk.Combobox(input_frame, textvariable=self.link_var, 
                                 values=['Yes', 'No'], state='readonly', font=('Arial', 10))
        link_combo.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Contains Greeting selection
        ttk.Label(input_frame, text="Contains Greeting:", font=('Arial', 11)).grid(
            row=2, column=0, sticky=tk.W, pady=8)
        
        self.greeting_var = tk.StringVar(value='Yes')
        greeting_combo = ttk.Combobox(input_frame, textvariable=self.greeting_var, 
                                     values=['Yes', 'No'], state='readonly', font=('Arial', 10))
        greeting_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Known Sender selection
        ttk.Label(input_frame, text="Known Sender:", font=('Arial', 11)).grid(
            row=3, column=0, sticky=tk.W, pady=8)
        
        self.known_var = tk.StringVar(value='No')
        known_combo = ttk.Combobox(input_frame, textvariable=self.known_var, 
                                  values=['Yes', 'No'], state='readonly', font=('Arial', 10))
        known_combo.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Buttons frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=20)
        
        # Detect button
        detect_btn = ttk.Button(button_frame, text="Detect Spam", 
                               command=self.detect_spam, style='Accent.TButton')
        detect_btn.grid(row=0, column=0, padx=10, ipadx=20)
        
        # Reset button
        reset_btn = ttk.Button(button_frame, text="Reset", 
                              command=self.reset_fields)
        reset_btn.grid(row=0, column=1, padx=10, ipadx=20)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Detection Results", padding="15")
        results_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        results_frame.columnconfigure(0, weight=1)
        
        # Result labels
        self.result_label = ttk.Label(results_frame, text="Please configure email features and click 'Detect Spam'", 
                                     font=('Arial', 12), foreground='blue')
        self.result_label.grid(row=0, column=0, pady=5)
        
        self.probability_label = ttk.Label(results_frame, text="", font=('Arial', 10))
        self.probability_label.grid(row=1, column=0, pady=5)
        
        self.details_label = ttk.Label(results_frame, text="", font=('Arial', 9), foreground='darkgreen')
        self.details_label.grid(row=2, column=0, pady=5)
        
        # Data preview frame
        data_frame = ttk.LabelFrame(main_frame, text="Training Dataset Preview", padding="10")
        data_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(0, weight=1)
        
        # Treeview for data
        self.tree = ttk.Treeview(data_frame, columns=('ID', 'Offer', 'Link', 'Greeting', 'Known', 'Spam'), 
                                show='headings', height=8)
        
        # Define headings
        self.tree.heading('ID', text='ID')
        self.tree.heading('Offer', text='Contains Offer')
        self.tree.heading('Link', text='Contains Link')
        self.tree.heading('Greeting', text='Contains Greeting')
        self.tree.heading('Known', text='Known Sender')
        self.tree.heading('Spam', text='Is Spam')
        
        # Configure column widths
        self.tree.column('ID', width=50)
        self.tree.column('Offer', width=100)
        self.tree.column('Link', width=100)
        self.tree.column('Greeting', width=120)
        self.tree.column('Known', width=100)
        self.tree.column('Spam', width=80)
        
        # Scrollbar for treeview
        scrollbar = ttk.Scrollbar(data_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        self.tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # Populate treeview with data
        self.populate_data_preview()
        
        # Configure row weights for main frame
        main_frame.rowconfigure(5, weight=1)
    
    def populate_data_preview(self):
        """Populate the treeview with dataset"""
        if not self.data.empty:
            for _, row in self.data.iterrows():
                self.tree.insert('', tk.END, values=(
                    row['ID'], row['Offer'], row['Link'], 
                    row['Greeting'], row['Known'], row['Spam']
                ))
    
    def detect_spam(self):
        """Perform spam detection based on user input"""
        if self.data.empty:
            messagebox.showerror("Error", "No data loaded. Cannot perform detection.")
            return
            
        # Get user selections
        offer = self.offer_var.get()
        link = self.link_var.get()
        greeting = self.greeting_var.get()
        known = self.known_var.get()
        
        if not all([offer, link, greeting, known]):
            messagebox.showwarning("Input Error", "Please select all email features.")
            return
        
        # Get conditional probabilities based on selection
        # For Offer
        offer_prob_yes = self.PofferYes if offer == 'Yes' else self.PnoOfferYes
        offer_prob_no = self.PofferNo if offer == 'Yes' else self.PnoOfferNo
        
        # For Link
        link_prob_yes = self.PlinkYes if link == 'Yes' else self.PnoLinkYes
        link_prob_no = self.PlinkNo if link == 'Yes' else self.PnoLinkNo
        
        # For Greeting
        greeting_prob_yes = self.PgreetingYes if greeting == 'Yes' else self.PnoGreetingYes
        greeting_prob_no = self.PgreetingNo if greeting == 'Yes' else self.PnoGreetingNo
        
        # For Known Sender
        known_prob_yes = self.PknownYes if known == 'Yes' else self.PnotKnownYes
        known_prob_no = self.PknownNo if known == 'Yes' else self.PnotKnownNo
        
        # Calculate probabilities
        Prob_yes = offer_prob_yes * link_prob_yes * greeting_prob_yes * known_prob_yes * self.Pyes
        Prob_no = offer_prob_no * link_prob_no * greeting_prob_no * known_prob_no * self.Pno
        
        # Normalize probabilities (convert to percentages)
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        # Display results
        if Prob_yes > Prob_no:
            self.result_label.config(text="🚫 DETECTED: SPAM EMAIL", foreground='red')
            result_text = "This email is classified as SPAM"
        else:
            self.result_label.config(text="✅ DETECTED: LEGITIMATE EMAIL", foreground='green')
            result_text = "This email is classified as LEGITIMATE"
        
        self.probability_label.config(
            text=f"Spam Probability: {prob_yes_pct:.2f}% | Legitimate Probability: {prob_no_pct:.2f}%"
        )
        
        # Show feature analysis
        features_text = f"Features: Offer={offer}, Link={link}, Greeting={greeting}, Known Sender={known}"
        self.details_label.config(text=features_text)
        
        # Show detailed analysis in console
        print(f"\n=== Email Analysis ===")
        print(f"Features: Offer={offer}, Link={link}, Greeting={greeting}, Known Sender={known}")
        print(f"Spam Probability: {prob_yes_pct:.2f}%")
        print(f"Legitimate Probability: {prob_no_pct:.2f}%")
        print(f"Result: {result_text}")
    
    def reset_fields(self):
        """Reset all input fields to default values"""
        self.offer_var.set('Yes')
        self.link_var.set('No')
        self.greeting_var.set('Yes')
        self.known_var.set('No')
        self.result_label.config(
            text="Please configure email features and click 'Detect Spam'", 
            foreground='blue'
        )
        self.probability_label.config(text="")
        self.details_label.config(text="")

def main():
    # Create main window
    root = tk.Tk()
    
    # Set window icon and title
    root.title("Email Spam Detection System")
    
    # Create application
    app = EmailSpamClassifierGUI(root)
    
    # Make window responsive
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    
    # Start the GUI event loop
    root.mainloop()

if __name__ == "__main__":
    main()