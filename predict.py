import tensorflow as tf
import numpy as np
import cv2
import os

# Load trained model
model = tf.keras.models.load_model(r"F:\Coconut_Disease\dataset\coconut_disease_model.h5")
class_names = ["bud_rot", "stem_bleeding"]

def predict_image(img_path):
    if not os.path.exists(img_path):
        return f"{img_path} → Error: File not found"

    # Read image
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        return f"{img_path} → Error: Could not read image"

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img_array = img.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)[0][0]
    if pred < 0.5:
        return f"{img_path} → Predicted: Bud Rot ({1-pred:.2f} confidence)"
    else:
        return f"{img_path} → Predicted: Stem Bleeding ({pred:.2f} confidence)"

# Store predictions
predictions = []

while True:
    img_path = input("Enter image path (or type 'done' to finish): ")
    if img_path.lower() == "done":
        break
    result = predict_image(img_path)
    predictions.append(result)

# Print all predictions separately
print("\n--- Prediction Results ---")
for res in predictions:
    print(res)
