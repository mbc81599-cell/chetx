import gradio as gr
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image

# Define the labels for clarity
labels = {0: 'Healthy', 1: 'Diseased'}

# Define a custom DepthwiseConv2D layer (shouldn't be needed for .keras format, but keeping for safety)
class FixedDepthwiseConv2D(keras.layers.DepthwiseConv2D):
    def __init__(self, *args, groups=1, **kwargs):
        if 'groups' in kwargs:
            del kwargs['groups']
        super().__init__(*args, **kwargs)

# Load the Keras model (now expecting the .keras native format)
try:
    # For models saved in the native Keras (.keras) format, custom_objects might not be needed,
    # but we include FixedDepthwiseConv2D just in case for older .h5 compatibility during transition.
    model = keras.models.load_model(
        'keras_model_re_saved.keras', # Load the new .keras file
        # custom_objects={'FixedDepthwiseConv2D': FixedDepthwiseConv2D}, # Typically not needed for .keras format
        compile=False
    )
    print("Model loaded successfully for app.py!")
except Exception as e:
    print(f"Error loading model in app.py: {e}")
    # Exit or handle the error appropriately if the model cannot be loaded
    exit()

# Preprocessing function for the input image
def preprocess_image(image):
    # Ensure image is a PIL Image object
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype('uint8'))

    # Resize the image to the model's expected input size (e.g., 224x224)
    # Assuming the model expects a (height, width, channels) format
    target_size = model.input_shape[1:3] # Get height and width
    image = image.resize(target_size)
    image = np.array(image).astype(np.float32)
    
    # Normalize the image (if your model expects it, e.g., to 0-1 range)
    # This normalization should match what was used during training
    image = image / 255.0 # Example normalization
    
    # Add batch dimension: (height, width, channels) -> (1, height, width, channels)
    image = np.expand_dims(image, axis=0)
    return image

# Prediction function
def predict_disease(image):
    processed_image = preprocess_image(image)
    predictions = model.predict(processed_image)
    
    # Assuming binary classification with output probabilities
    # The model seems to output two values, so we'll pick the one with higher probability
    predicted_class_index = np.argmax(predictions)
    predicted_probability = predictions[0][predicted_class_index]
    
    predicted_label = labels[predicted_class_index]
    
    return f"Prediction: {predicted_label} (Confidence: {predicted_probability:.2f})"

# Create Gradio interface
iface = gr.Interface(
    fn=predict_disease,
    inputs=gr.Image(type="pil", label="Upload an image"), # Input is an image
    outputs=gr.Label(label="Prediction"), # Output is the predicted label
    title="Disease Prediction Model",
    description="Upload an image to get a prediction (Healthy/Diseased).",
    examples=[
        # Add example images here if you have any
        # "path/to/healthy_example.jpg",
        # "path/to/diseased_example.jpg",
    ]
)

iface.launch()