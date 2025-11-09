import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox

class AnimalClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Animal Classification System - Naive Bayes")
        self.root.geometry("800x600")
        self.root.configure(bg='#f0f0f0')
        
        # Load and prepare data
        self.load_data()
        self.calculate_probabilities()
        
        # Create GUI
        self.create_gui()
        
    def load_data(self):
        """Load and prepare the dataset"""
        try:
            self.data = pd.read_csv(r'/Users/abdulhaq/Desktop/5TH NLP/AnimalInformation.csv')
            self.data.columns = ['Index', 'Animal', 'Size', 'Color', 'Pettable']
        except FileNotFoundError:
            messagebox.showerror("Error", "Dataset file not found. Please check the file path.")
            self.data = pd.DataFrame()
        
    def calculate_probabilities(self):
        """Calculate all necessary probabilities"""
        if self.data.empty:
            return
            
        # Prior probabilities
        self.Pyes = len(self.data[self.data['Pettable'] == 'Yes']) / len(self.data)
        self.Pno = len(self.data[self.data['Pettable'] == 'No']) / len(self.data)
        
        # Conditional probabilities for Size
        self.PmediumYes = len(self.data[(self.data['Size'] == 'Medium') & (self.data['Pettable'] == 'Yes')]) / len(self.data[self.data['Pettable'] == 'Yes'])
        self.PmediumNo = len(self.data[(self.data['Size'] == 'Medium') & (self.data['Pettable'] == 'No')]) / len(self.data[self.data['Pettable'] == 'No'])
        
        self.PsmallYes = len(self.data[(self.data['Size'] == 'Small') & (self.data['Pettable'] == 'Yes')]) / len(self.data[self.data['Pettable'] == 'Yes'])
        self.PsmallNo = len(self.data[(self.data['Size'] == 'Small') & (self.data['Pettable'] == 'No')]) / len(self.data[self.data['Pettable'] == 'No'])
        
        self.PbigYes = len(self.data[(self.data['Size'] == 'Big') & (self.data['Pettable'] == 'Yes')]) / len(self.data[self.data['Pettable'] == 'Yes'])
        self.PbigNo = len(self.data[(self.data['Size'] == 'Big') & (self.data['Pettable'] == 'No')]) / len(self.data[self.data['Pettable'] == 'No'])
        
        # Conditional probabilities for Color
        self.PbrownYes = len(self.data[(self.data['Color'] == 'Brown') & (self.data['Pettable'] == 'Yes')]) / len(self.data[self.data['Pettable'] == 'Yes'])
        self.PbrownNo = len(self.data[(self.data['Color'] == 'Brown') & (self.data['Pettable'] == 'No')]) / len(self.data[self.data['Pettable'] == 'No'])
        
        self.PblackYes = len(self.data[(self.data['Color'] == 'Black') & (self.data['Pettable'] == 'Yes')]) / len(self.data[self.data['Pettable'] == 'Yes'])
        self.PblackNo = len(self.data[(self.data['Color'] == 'Black') & (self.data['Pettable'] == 'No')]) / len(self.data[self.data['Pettable'] == 'No'])
        
        self.PwhiteYes = len(self.data[(self.data['Color'] == 'White') & (self.data['Pettable'] == 'Yes')]) / len(self.data[self.data['Pettable'] == 'Yes'])
        self.PwhiteNo = len(self.data[(self.data['Color'] == 'White') & (self.data['Pettable'] == 'No')]) / len(self.data[self.data['Pettable'] == 'No'])
    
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
        title_label = ttk.Label(main_frame, text="Animal Classification System", 
                               font=('Arial', 16, 'bold'))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Size selection
        ttk.Label(main_frame, text="Animal Size:", font=('Arial', 11)).grid(
            row=1, column=0, sticky=tk.W, pady=5)
        
        self.size_var = tk.StringVar()
        size_combo = ttk.Combobox(main_frame, textvariable=self.size_var, 
                                 values=['Small', 'Medium', 'Big'], 
                                 state='readonly', font=('Arial', 10))
        size_combo.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=5)
        size_combo.set('Medium')
        
        # Color selection
        ttk.Label(main_frame, text="Animal Color:", font=('Arial', 11)).grid(
            row=2, column=0, sticky=tk.W, pady=5)
        
        self.color_var = tk.StringVar()
        color_combo = ttk.Combobox(main_frame, textvariable=self.color_var, 
                                  values=['Brown', 'Black', 'White'], 
                                  state='readonly', font=('Arial', 10))
        color_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=5)
        color_combo.set('Brown')
        
        # Buttons frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=20)
        
        # Predict button
        predict_btn = ttk.Button(button_frame, text="Classify Animal", 
                                command=self.predict, style='Accent.TButton')
        predict_btn.grid(row=0, column=0, padx=10)
        
        # Reset button
        reset_btn = ttk.Button(button_frame, text="Reset", 
                              command=self.reset_fields)
        reset_btn.grid(row=0, column=1, padx=10)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Classification Results", padding="15")
        results_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        results_frame.columnconfigure(0, weight=1)
        
        # Result labels
        self.result_label = ttk.Label(results_frame, text="Please select size and color, then click 'Classify Animal'", 
                                     font=('Arial', 12), foreground='blue')
        self.result_label.grid(row=0, column=0, pady=5)
        
        self.probability_label = ttk.Label(results_frame, text="", font=('Arial', 10))
        self.probability_label.grid(row=1, column=0, pady=5)
        
        # Data preview frame
        data_frame = ttk.LabelFrame(main_frame, text="Dataset Preview", padding="10")
        data_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(0, weight=1)
        
        # Treeview for data
        self.tree = ttk.Treeview(data_frame, columns=('Animal', 'Size', 'Color', 'Pettable'), show='headings', height=8)
        
        # Define headings
        self.tree.heading('Animal', text='Animal')
        self.tree.heading('Size', text='Size')
        self.tree.heading('Color', text='Color')
        self.tree.heading('Pettable', text='Can be Petted')
        
        # Configure column widths
        self.tree.column('Animal', width=100)
        self.tree.column('Size', width=100)
        self.tree.column('Color', width=100)
        self.tree.column('Pettable', width=120)
        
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
                self.tree.insert('', tk.END, values=(row['Animal'], row['Size'], row['Color'], row['Pettable']))
    
    def predict(self):
        """Perform prediction based on user input"""
        if self.data.empty:
            messagebox.showerror("Error", "No data loaded. Cannot perform prediction.")
            return
            
        size = self.size_var.get()
        color = self.color_var.get()
        
        if not size or not color:
            messagebox.showwarning("Input Error", "Please select both size and color.")
            return
        
        # Get conditional probabilities based on selection
        size_prob_yes = getattr(self, f'P{size.lower()}Yes', 0)
        size_prob_no = getattr(self, f'P{size.lower()}No', 0)
        color_prob_yes = getattr(self, f'P{color.lower()}Yes', 0)
        color_prob_no = getattr(self, f'P{color.lower()}No', 0)
        
        # Calculate probabilities
        Prob_yes = size_prob_yes * color_prob_yes * self.Pyes
        Prob_no = size_prob_no * color_prob_no * self.Pno
        
        # Normalize probabilities (convert to percentages)
        total_prob = Prob_yes + Prob_no
        if total_prob > 0:
            prob_yes_pct = (Prob_yes / total_prob) * 100
            prob_no_pct = (Prob_no / total_prob) * 100
        else:
            prob_yes_pct = prob_no_pct = 0
        
        # Display results
        if Prob_yes > Prob_no:
            self.result_label.config(text="Prediction: ✓ CAN BE PETTED", foreground='green')
        else:
            self.result_label.config(text="Prediction: ✗ CANNOT BE PETTED", foreground='red')
        
        self.probability_label.config(
            text=f"Probability - Yes: {prob_yes_pct:.2f}% | No: {prob_no_pct:.2f}%"
        )
    
    def reset_fields(self):
        """Reset all input fields"""
        self.size_var.set('Medium')
        self.color_var.set('Brown')
        self.result_label.config(text="Please select size and color, then click 'Classify Animal'", 
                                foreground='blue')
        self.probability_label.config(text="")

def main():
    # Create main window
    root = tk.Tk()
    
    # Set window icon and title
    root.title("Animal Classification System")
    
    # Create application
    app = AnimalClassifierGUI(root)
    
    # Make window responsive
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    
    # Start the GUI event loop
    root.mainloop()

if __name__ == "__main__":
    main()