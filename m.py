import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Initialize global variables
model = None
le = LabelEncoder()
train_data = None
test_data = None

def load_train_data(file_path):
    global model, train_data, le
    train_data = pd.read_csv(file_path)
    train_data["Status"] = le.fit_transform(train_data["Status"])
    
    X = train_data[["Speed", "Location_X", "Location_Y"]]
    y = train_data["Status"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print("Model trained successfully.")

def load_test_data(file_path):
    global test_data
    if model is None:
        raise Exception("Model not trained yet. Load training data first.")
    
    test_data = pd.read_csv(file_path)
    test_data["Predicted Status"] = test_data.apply(
        lambda row: predict_status(row["Speed"], row["Location_X"], row["Location_Y"]), axis=1
    )
    evaluate_model()

def predict_status(speed, location_x, location_y):
    if model is None:
        raise Exception("Model not trained yet.")
    
    pred = model.predict([[speed, location_x, location_y]])
    return le.inverse_transform(pred)[0]

def evaluate_model():
    if test_data is None or train_data is None:
        raise Exception("Test or training data not loaded.")

    y_pred_test = test_data["Predicted Status"].apply(lambda status: le.transform([status])[0])
    y_true_test = train_data["Status"][:len(y_pred_test)]

    accuracy = accuracy_score(y_true_test, y_pred_test)
    confusion_mat = confusion_matrix(y_true_test, y_pred_test)

    print(f"Accuracy Score: {accuracy:.2f}")
    


def show_feature_importance():
    importance = model.feature_importances_
    features = ["Speed", "Location_X", "Location_Y"]

    plt.figure(figsize=(6, 4))
    sns.barplot(x=features, y=importance, palette="viridis")
    plt.title("Feature Importance")
    plt.ylabel("Importance")
    plt.show()

def show_speed_distribution():
    plt.figure(figsize=(6, 4))
    sns.histplot(train_data["Speed"], bins=20, kde=True, color="blue")
    plt.title("Speed Distribution in Training Data")
    plt.xlabel("Speed")
    plt.ylabel("Frequency")
    plt.show()

# Example usage:
# load_train_data("train_dataset.csv")
# load_test_data("test_dataset.csv")
# print(predict_status(60.5, 120.3, 75.2))
load_train_data("improved_vehicle_data.csv")
load_test_data("test_Data1.csv")
t_speed=float(input("enter the speed: "))
t_loc_x=float(input("Enter the loc x: "))
t_loc_y=float(input("enter the loc y: "))
print(predict_status(t_speed,t_loc_x,t_loc_y))
