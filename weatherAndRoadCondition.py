import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import os
import sys

class AccidentPredictorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Accident Prediction System - Naive Bayes")
        self.root.geometry("900x750")
        self.root.configure(bg='#f0f0f0')
        
        # Load and prepare data
        self.load_data()
        self.calculate_probabilities()
        
        # Create GUI
        self.create_gui()
        
    def load_data(self):
        """Load and prepare the dataset"""
        try:
            self.data = pd.read_csv(r"/Users/abdulhaq/Desktop/5TH NLP/weatherAndRoadCondition.csv")
            # Clean column names
            self.data.columns = ['Index', 'Weather', 'Road', 'Traffic', 'Engine', 'Accident']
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
            self.Pyes = 0.3
            self.Pno = 0.7
            return
            
        # Prior probabilities
        self.Pyes = len(self.data[self.data['Accident'] == 'Yes']) / len(self.data)
        self.Pno = len(self.data[self.data['Accident'] == 'No']) / len(self.data)
        
        # Conditional probabilities for each feature
        yes_data = self.data[self.data['Accident'] == 'Yes']
        no_data = self.data[self.data['Accident'] == 'No']
        
        # Weather probabilities
        self.PrainYes = len(yes_data[yes_data['Weather'] == 'Rain']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PrainNo = len(no_data[no_data['Weather'] == 'Rain']) / len(no_data) if len(no_data) > 0 else 0
        self.PsnowYes = len(yes_data[yes_data['Weather'] == 'Snow']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PsnowNo = len(no_data[no_data['Weather'] == 'Snow']) / len(no_data) if len(no_data) > 0 else 0
        self.PclearYes = len(yes_data[yes_data['Weather'] == 'Clear']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PclearNo = len(no_data[no_data['Weather'] == 'Clear']) / len(no_data) if len(no_data) > 0 else 0
        
        # Road condition probabilities
        self.PgoodYes = len(yes_data[yes_data['Road'] == 'Good']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PgoodNo = len(no_data[no_data['Road'] == 'Good']) / len(no_data) if len(no_data) > 0 else 0
        self.PbadYes = len(yes_data[yes_data['Road'] == 'Bad']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PbadNo = len(no_data[no_data['Road'] == 'Bad']) / len(no_data) if len(no_data) > 0 else 0
        
        # Traffic condition probabilities
        self.PlightYes = len(yes_data[yes_data['Traffic'] == 'Light']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PlightNo = len(no_data[no_data['Traffic'] == 'Light']) / len(no_data) if len(no_data) > 0 else 0
        self.PnormalYes = len(yes_data[yes_data['Traffic'] == 'Normal']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PnormalNo = len(no_data[no_data['Traffic'] == 'Normal']) / len(no_data) if len(no_data) > 0 else 0
        self.PheavyYes = len(yes_data[yes_data['Traffic'] == 'Heavy']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PheavyNo = len(no_data[no_data['Traffic'] == 'Heavy']) / len(no_data) if len(no_data) > 0 else 0
        
        # Engine problem probabilities
        self.PengineYesYes = len(yes_data[yes_data['Engine'] == 'Yes']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PengineYesNo = len(no_data[no_data['Engine'] == 'Yes']) / len(no_data) if len(no_data) > 0 else 0
        self.PengineNoYes = len(yes_data[yes_data['Engine'] == 'No']) / len(yes_data) if len(yes_data) > 0 else 0
        self.PengineNoNo = len(no_data[no_data['Engine'] == 'No']) / len(no_data) if len(no_data) > 0 else 0
    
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
        title_label = ttk.Label(main_frame, text="Accident Prediction System", 
                               font=('Arial', 18, 'bold'), foreground='darkorange')
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 15))
        
        # Subtitle
        subtitle_label = ttk.Label(main_frame, text="Using Naive Bayes Classification", 
                                  font=('Arial', 12), foreground='gray')
        subtitle_label.grid(row=1, column=0, columnspan=2, pady=(0, 20))
        
        # Safety indicator
        safety_label = ttk.Label(main_frame, text="🚗 Drive Safe! Predict accident risks before you travel", 
                                font=('Arial', 10), foreground='darkgreen')
        safety_label.grid(row=2, column=0, columnspan=2, pady=(0, 10))
        
        # Input frame
        input_frame = ttk.LabelFrame(main_frame, text="Current Conditions", padding="15")
        input_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        input_frame.columnconfigure(1, weight=1)
        
        # Weather selection
        ttk.Label(input_frame, text="Weather Condition:", font=('Arial', 11)).grid(
            row=0, column=0, sticky=tk.W, pady=8)
        
        self.weather_var = tk.StringVar(value='Rain')
        weather_combo = ttk.Combobox(input_frame, textvariable=self.weather_var, 
                                    values=['Rain', 'Snow', 'Clear'], 
                                    state='readonly', font=('Arial', 10))
        weather_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Road condition selection
        ttk.Label(input_frame, text="Road Condition:", font=('Arial', 11)).grid(
            row=1, column=0, sticky=tk.W, pady=8)
        
        self.road_var = tk.StringVar(value='Good')
        road_combo = ttk.Combobox(input_frame, textvariable=self.road_var, 
                                 values=['Good', 'Bad'], 
                                 state='readonly', font=('Arial', 10))
        road_combo.grid(row=1, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Traffic condition selection
        ttk.Label(input_frame, text="Traffic Condition:", font=('Arial', 11)).grid(
            row=2, column=0, sticky=tk.W, pady=8)
        
        self.traffic_var = tk.StringVar(value='Light')
        traffic_combo = ttk.Combobox(input_frame, textvariable=self.traffic_var, 
                                    values=['Light', 'Normal', 'Heavy'], 
                                    state='readonly', font=('Arial', 10))
        traffic_combo.grid(row=2, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Engine problem selection
        ttk.Label(input_frame, text="Engine Problem:", font=('Arial', 11)).grid(
            row=3, column=0, sticky=tk.W, pady=8)
        
        self.engine_var = tk.StringVar(value='No')
        engine_combo = ttk.Combobox(input_frame, textvariable=self.engine_var, 
                                   values=['Yes', 'No'], 
                                   state='readonly', font=('Arial', 10))
        engine_combo.grid(row=3, column=1, sticky=(tk.W, tk.E), pady=8)
        
        # Buttons frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=4, column=0, columnspan=2, pady=20)
        
        # Predict button
        predict_btn = ttk.Button(button_frame, text="Predict Accident Risk", 
                                command=self.predict_accident, style='Accent.TButton')
        predict_btn.grid(row=0, column=0, padx=10, ipadx=20)
        
        # Reset button
        reset_btn = ttk.Button(button_frame, text="Reset", 
                              command=self.reset_fields)
        reset_btn.grid(row=0, column=1, padx=10, ipadx=20)
        
        # Safety tips button
        tips_btn = ttk.Button(button_frame, text="Safety Tips", 
                             command=self.show_safety_tips)
        tips_btn.grid(row=0, column=2, padx=10, ipadx=20)
        
        # Results frame
        results_frame = ttk.LabelFrame(main_frame, text="Prediction Results", padding="15")
        results_frame.grid(row=5, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=10)
        results_frame.columnconfigure(0, weight=1)
        
        # Result labels
        self.result_label = ttk.Label(results_frame, text="Please set current conditions and click 'Predict Accident Risk'", 
                                     font=('Arial', 12), foreground='blue')
        self.result_label.grid(row=0, column=0, pady=5)
        
        self.probability_label = ttk.Label(results_frame, text="", font=('Arial', 10))
        self.probability_label.grid(row=1, column=0, pady=5)
        
        self.risk_level_label = ttk.Label(results_frame, text="", font=('Arial', 11, 'bold'))
        self.risk_level_label.grid(row=2, column=0, pady=5)
        
        self.conditions_label = ttk.Label(results_frame, text="", font=('Arial', 9), foreground='darkgreen')
        self.conditions_label.grid(row=3, column=0, pady=5)
        
        # Data preview frame
        data_frame = ttk.LabelFrame(main_frame, text="Training Dataset Preview", padding="10")
        data_frame.grid(row=6, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(0, weight=1)
        
        # Treeview for data
        self.tree = ttk.Treeview(data_frame, columns=('Index', 'Weather', 'Road', 'Traffic', 'Engine', 'Accident'), 
                                show='headings', height=8)
        
        # Define headings
        self.tree.heading('Index', text='Index')
        self.tree.heading('Weather', text='Weather')
        self.tree.heading('Road', text='Road Condition')
        self.tree.heading('Traffic', text='Traffic')
        self.tree.heading('Engine', text='Engine Problem')
        self.tree.heading('Accident', text='Accident Occurred')
        
        # Configure column widths
        self.tree.column('Index', width=60)
        self.tree.column('Weather', width=80)
        self.tree.column('Road', width=100)
        self.tree.column('Traffic', width=80)
        self.tree.column('Engine', width=100)
        self.tree.column('Accident', width=120)
        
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
                    row['Index'], row['Weather'], row['Road'], 
                    row['Traffic'], row['Engine'], row['Accident']
                ))
    
    def predict_accident(self):
        """Perform accident prediction based on user input"""
        if self.data.empty:
            messagebox.showerror("Error", "No data loaded. Cannot perform prediction.")
            return
            
        # Get user selections
        weather = self.weather_var.get()
        road = self.road_var.get()
        traffic = self.traffic_var.get()
        engine = self.engine_var.get()
        
        if not all([weather, road, traffic, engine]):
            messagebox.showwarning("Input Error", "Please select all current conditions.")
            return
        
        # Get conditional probabilities based on selection
        # For Weather
        weather_prob_yes = getattr(self, f'P{weather.lower()}Yes', 0)
        weather_prob_no = getattr(self, f'P{weather.lower()}No', 0)
        
        # For Road Condition
        road_prob_yes = getattr(self, f'P{road.lower()}Yes', 0)
        road_prob_no = getattr(self, f'P{road.lower()}No', 0)
        
        # For Traffic Condition
        traffic_prob_yes = getattr(self, f'P{traffic.lower()}Yes', 0)
        traffic_prob_no = getattr(self, f'P{traffic.lower()}No', 0)
        
        # For Engine Problem
        if engine == 'Yes':
            engine_prob_yes = self.PengineYesYes
            engine_prob_no = self.PengineYesNo
        else:
            engine_prob_yes = self.PengineNoYes
            engine_prob_no = self.PengineNoNo
        
        # Calculate probabilities
        Prob_yes = weather_prob_yes * road_prob_yes * traffic_prob_yes * engine_prob_yes * self.Pyes
        Prob_no = weather_prob_no * road_prob_no * traffic_prob_no * engine_prob_no * self.Pno
        
        # Normalize probabilities (convert to percentages)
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
            advice = "Avoid travel if possible. Extreme caution required!"
        elif prob_yes_pct >= 40:
            risk_level = "⚠️ MODERATE RISK"
            risk_color = "orange"
            advice = "Drive with caution. Follow safety protocols."
        else:
            risk_level = "✅ LOW RISK"
            risk_color = "green"
            advice = "Generally safe conditions. Maintain normal precautions."
        
        # Display results
        if Prob_yes > Prob_no:
            self.result_label.config(text=f"PREDICTION: ACCIDENT LIKELY", foreground='red')
        else:
            self.result_label.config(text=f"PREDICTION: ACCIDENT UNLIKELY", foreground='green')
        
        self.probability_label.config(
            text=f"Accident Probability: {prob_yes_pct:.2f}% | Safe Probability: {prob_no_pct:.2f}%"
        )
        
        self.risk_level_label.config(text=f"Risk Level: {risk_level}", foreground=risk_color)
        
        # Show current conditions
        conditions_text = f"Current Conditions: {weather} weather, {road} road, {traffic} traffic, Engine problem: {engine}"
        self.conditions_label.config(text=conditions_text)
        
        # Store current prediction for analysis
        self.current_prediction = {
            'weather': weather,
            'road': road,
            'traffic': traffic,
            'engine': engine,
            'prob_yes': prob_yes_pct,
            'prob_no': prob_no_pct,
            'risk_level': risk_level,
            'advice': advice
        }
        
        # Show detailed analysis in console
        print(f"\n=== Accident Risk Analysis ===")
        print(f"Conditions: {weather} weather, {road} road, {traffic} traffic, Engine problem: {engine}")
        print(f"Accident Probability: {prob_yes_pct:.2f}%")
        print(f"Safe Probability: {prob_no_pct:.2f}%")
        print(f"Risk Level: {risk_level}")
        print(f"Advice: {advice}")
    
    def show_safety_tips(self):
        """Show safety tips based on current conditions"""
        if not hasattr(self, 'current_prediction'):
            messagebox.showinfo("Safety Tips", "Please make a prediction first to get personalized safety tips.")
            return
        
        # Create safety tips window
        tips_window = tk.Toplevel(self.root)
        tips_window.title("Personalized Safety Tips")
        tips_window.geometry("600x500")
        tips_window.configure(bg='white')
        
        # Tips content
        tips_frame = ttk.Frame(tips_window, padding="20")
        tips_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(tips_frame, text="🚗 Personalized Safety Tips", 
                 font=('Arial', 16, 'bold')).pack(pady=(0, 20))
        
        # Current conditions
        conditions_info = f"Current Conditions:\n• Weather: {self.current_prediction['weather']}\n• Road: {self.current_prediction['road']}\n• Traffic: {self.current_prediction['traffic']}\n• Engine Problem: {self.current_prediction['engine']}"
        ttk.Label(tips_frame, text=conditions_info, font=('Arial', 11)).pack(pady=10, anchor=tk.W)
        
        # Risk assessment
        risk_info = f"Risk Assessment:\n• Accident Probability: {self.current_prediction['prob_yes']:.2f}%\n• Risk Level: {self.current_prediction['risk_level']}"
        ttk.Label(tips_frame, text=risk_info, font=('Arial', 11)).pack(pady=10, anchor=tk.W)
        
        # General safety tips
        general_tips = "General Safety Tips:\n• Always wear seatbelt\n• Maintain safe following distance\n• Obey speed limits\n• Avoid distractions while driving\n• Regular vehicle maintenance"
        ttk.Label(tips_frame, text=general_tips, font=('Arial', 10)).pack(pady=10, anchor=tk.W)
        
        # Condition-specific tips
        specific_tips = "Condition-Specific Tips:\n"
        
        # Weather tips
        if self.current_prediction['weather'] == 'Rain':
            specific_tips += "• Reduce speed in wet conditions\n• Use headlights\n• Increase following distance\n• Avoid sudden braking\n"
        elif self.current_prediction['weather'] == 'Snow':
            specific_tips += "• Drive significantly slower\n• Use winter tires if possible\n• Gentle acceleration and braking\n• Clear all snow from vehicle\n"
        
        # Road condition tips
        if self.current_prediction['road'] == 'Bad':
            specific_tips += "• Watch for potholes and obstacles\n• Reduce speed\n• Be prepared for sudden maneuvers\n"
        
        # Traffic tips
        if self.current_prediction['traffic'] == 'Heavy':
            specific_tips += "• Maintain extra following distance\n• Be patient and avoid lane changes\n• Watch for sudden stops\n"
        
        # Engine problem tips
        if self.current_prediction['engine'] == 'Yes':
            specific_tips += "• Get vehicle serviced immediately\n• Avoid long trips\n• Have emergency contacts ready\n"
        
        ttk.Label(tips_frame, text=specific_tips, font=('Arial', 10)).pack(pady=10, anchor=tk.W)
        
        # Final advice
        ttk.Label(tips_frame, text=f"Final Recommendation: {self.current_prediction['advice']}", 
                 font=('Arial', 12, 'bold'), 
                 foreground='red' if 'HIGH' in self.current_prediction['risk_level'] else 'orange').pack(pady=20)
    
    def reset_fields(self):
        """Reset all input fields to default values"""
        self.weather_var.set('Rain')
        self.road_var.set('Good')
        self.traffic_var.set('Light')
        self.engine_var.set('No')
        self.result_label.config(
            text="Please set current conditions and click 'Predict Accident Risk'", 
            foreground='blue'
        )
        self.probability_label.config(text="")
        self.risk_level_label.config(text="")
        self.conditions_label.config(text="")

def main():
    # Create main window
    root = tk.Tk()
    
    # Set window icon and title
    root.title("Accident Prediction System")
    
    # Create application
    app = AccidentPredictorGUI(root)
    
    # Make window responsive
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    
    # Start the GUI event loop
    root.mainloop()

if __name__ == "__main__":
    main()