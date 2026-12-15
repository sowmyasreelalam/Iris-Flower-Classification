
# ==========================================
# IRIS FLOWER PREDICTION
# ==========================================

# STEP 1: IMPORT LIBRARIES

import joblib
import numpy as np
import os


# STEP 2: GET PROJECT DIRECTORY

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# STEP 3: LOAD TRAINED MODEL

model_path = os.path.join(BASE_DIR, "iris_model.pkl")

model = joblib.load(model_path)

print("Model loaded successfully!")


# STEP 4: GET FLOWER MEASUREMENTS

print("\nEnter flower measurements")

sepal_length = float(input("Enter Sepal Length: "))

sepal_width = float(input("Enter Sepal Width: "))

petal_length = float(input("Enter Petal Length: "))

petal_width = float(input("Enter Petal Width: "))


# STEP 5: PREPARE INPUT DATA

flower = np.array([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]])


# STEP 6: PREDICT FLOWER SPECIES

prediction = model.predict(flower)


# STEP 7: DISPLAY PREDICTION

species = [
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica"
]

print("\n================================")

print("PREDICTION RESULT")

print("================================")

print("Predicted Flower:", species[prediction[0]])

print("================================")
