###
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import warnings

warnings.filterwarnings("ignore")

train_data = None  
model = None
le = LabelEncoder()
test_data = None
is_trained = False
visualization_canvas = None
test_visualization_canvas = None

def clear_visualizations():
    global visualization_canvas, test_visualization_canvas
    if visualization_canvas:
        visualization_canvas.get_tk_widget().destroy()
        visualization_canvas = None
    if test_visualization_canvas:
        test_visualization_canvas.get_tk_widget().destroy()
        test_visualization_canvas = None

root = tk.Tk()
root.title("Vehicle-to-Vehicle Communication")
root.geometry("1200x800")

label_status = tk.Label(root, text="Model Status: Not Trained", font=("Arial", 14), fg="red")
label_status.pack()

frame_input = tk.Frame(root)
frame_input.pack(pady=10)

tk.Label(frame_input, text="Speed:").grid(row=0, column=0)
tk.Label(frame_input, text="Location X:").grid(row=0, column=1)
tk.Label(frame_input, text="Location Y:").grid(row=0, column=2)

entry_speed = tk.Entry(frame_input)
entry_speed.grid(row=1, column=0)
entry_x = tk.Entry(frame_input)
entry_x.grid(row=1, column=1)
entry_y = tk.Entry(frame_input)
entry_y.grid(row=1, column=2)

def load_dataset(data_type):
    global train_data, test_data, model, le, is_trained
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not file_path:
        return
    
    data = pd.read_csv(file_path)
    if data_type == "train":
        train_data = data
        train_data["Status"] = le.fit_transform(train_data["Status"])
        X = train_data[["Speed", "Location_X", "Location_Y"]]
        y = train_data["Status"]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        is_trained = True
        label_status.config(text="Model Status: Trained", fg="green")
        btn_test.config(state=tk.NORMAL)
        btn_single_test.config(state=tk.NORMAL)
        btn_metrics.config(state=tk.DISABLED)
        clear_visualizations()
        show_training_visualizations()
    else:
        if not is_trained:
            messagebox.showerror("Error", "Train the model first!")
            return
        test_data = data
        test_data["Predicted Status"] = test_data.apply(lambda row: predict_status(row["Speed"], row["Location_X"], row["Location_Y"]), axis=1)
        clear_visualizations()
        show_test_visualization()

def predict_status(speed, location_x, location_y):
    if not is_trained:
        messagebox.showerror("Error", "Train the model first!")
        return "Not Trained"
    pred = model.predict([[speed, location_x, location_y]])
    return le.inverse_transform(pred)[0]

def test_single_value():
    speed = float(entry_speed.get())
    location_x = float(entry_x.get())
    location_y = float(entry_y.get())
    status = predict_status(speed, location_x, location_y)
    messagebox.showinfo("Prediction Result", f"Predicted Status: {status}")

def show_training_visualizations():
    global visualization_canvas
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    feature_importances = model.feature_importances_
    sns.barplot(x=["Speed", "Location_X", "Location_Y"], y=feature_importances, ax=axes[0], palette="viridis")
    axes[0].set_title("Feature Importance")
    axes[0].set_ylabel("Importance")
    
    sns.histplot(train_data["Speed"], bins=20, kde=True, ax=axes[1], color="blue")
    axes[1].set_title("Speed Distribution in Training Data")
    axes[1].set_xlabel("Speed")
    axes[1].set_ylabel("Frequency")
    
    visualization_canvas = FigureCanvasTkAgg(fig, master=root)
    visualization_canvas.draw()
    visualization_canvas.get_tk_widget().pack()

def show_test_visualization():
    global test_visualization_canvas
    fig, ax = plt.subplots(figsize=(6, 4))
    y_pred_test = test_data["Predicted Status"].apply(lambda status: le.transform([status])[0])
    y_true_test = train_data["Status"][:len(y_pred_test)]
    
    accuracy = accuracy_score(y_true_test, y_pred_test)
    confusion_mat = confusion_matrix(y_true_test, y_pred_test)
    sns.heatmap(confusion_mat, annot=True, cmap="Blues", fmt="d", ax=ax)
    ax.set_title(f"Test Accuracy: {accuracy:.2f}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    
    test_visualization_canvas = FigureCanvasTkAgg(fig, master=root)
    test_visualization_canvas.draw()
    test_visualization_canvas.get_tk_widget().pack()
    btn_metrics.config(state=tk.NORMAL)

def show_metrics():
    if test_data is None:
        return
    y_pred_test = test_data["Predicted Status"].apply(lambda status: le.transform([status])[0])
    y_true_test = train_data["Status"][:len(y_pred_test)]
    accuracy = accuracy_score(y_true_test, y_pred_test)
    messagebox.showinfo("Model Metrics", f"Accuracy Score: {accuracy:.2f}")

frame_buttons = tk.Frame(root)
frame_buttons.pack(pady=10)

btn_load = tk.Button(frame_buttons, text="Load Train Dataset", command=lambda: load_dataset("train"))
btn_load.grid(row=0, column=0, padx=10, pady=5)

btn_test = tk.Button(frame_buttons, text="Load Test Data", command=lambda: load_dataset("test"), state=tk.DISABLED)
btn_test.grid(row=0, column=1, padx=10, pady=5)

btn_single_test = tk.Button(frame_buttons, text="Test Single Value", command=test_single_value, state=tk.DISABLED)
btn_single_test.grid(row=0, column=2, padx=10, pady=5)

btn_metrics = tk.Button(frame_buttons, text="Show Metrics", command=show_metrics, state=tk.DISABLED)
btn_metrics.grid(row=0, column=3, padx=10, pady=5)

root.mainloop()