import os
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model

# ==========================================
# 1. SETUP & PATHS
# ==========================================
# The exact image you tested earlier
TEST_IMAGE_PATH = r"C:\Users\Shadiq\S3G2\DiabeticRetinopathy\val\4_Proliferative\60f15dd68d30.jpg"
WEIGHTS_PATH = "phase1_best.weights.h5"
CLASSES = ['Normal', 'Mild', 'Moderate', 'Severe', 'Proliferative']

# ==========================================
# 2. REBUILD THE AI ARCHITECTURE
# ==========================================
print("Loading AI Architecture...")
base_model = EfficientNetB3(weights=None, include_top=False, input_shape=(300, 300, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(5, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)
print("Injecting Trained Weights...")
model.load_weights(WEIGHTS_PATH)

# ==========================================
# 3. GRAD-CAM SETUP (The "X-Ray" Machine)
# ==========================================
# We tell Grad-CAM to look at the very last convolutional layer of EfficientNetB3
# This is where the AI stores its final visual thoughts before making a decision.
last_conv_layer_name = "top_activation" 
grad_model = tf.keras.models.Model(
    [model.inputs], 
    [model.get_layer(last_conv_layer_name).output, model.output]
)

# ==========================================
# 4. PREPARE THE IMAGE
# ==========================================
print(f"\nAnalyzing Image: {TEST_IMAGE_PATH}")
img = image.load_img(TEST_IMAGE_PATH, target_size=(300, 300))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array_processed = preprocess_input(img_array)

# ==========================================
# 5. CALCULATE THE HEATMAP
# ==========================================
with tf.GradientTape() as tape:
    last_conv_layer_output, preds = grad_model(img_array_processed)
    
    # FIX: [0] unwraps batch, then argmax gives a plain scalar integer
    pred_index = tf.argmax(preds[0])
    class_channel = preds[:, pred_index]

grads = tape.gradient(class_channel, last_conv_layer_output)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

heatmap = last_conv_layer_output[0] @ pooled_grads[..., tf.newaxis]  # ← also add [0] here
heatmap = tf.squeeze(heatmap)

heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
heatmap = heatmap.numpy()

# ==========================================
# 6. SUPERIMPOSE HEATMAP ON ORIGINAL IMAGE
# ==========================================
print("Generating Heatmap Overlay...")

img_cv = cv2.imread(TEST_IMAGE_PATH)
img_cv = cv2.resize(img_cv, (300, 300))

heatmap_cv = np.uint8(255 * heatmap)
heatmap_cv = cv2.resize(heatmap_cv, (300, 300))
heatmap_cv = cv2.applyColorMap(heatmap_cv, cv2.COLORMAP_JET)

# THE FIX (Bug 1): Use OpenCV's official blending function
superimposed_img = cv2.addWeighted(heatmap_cv, 0.4, img_cv, 1.0, 0)

output_path = "gradcam_result.jpg"
cv2.imwrite(output_path, superimposed_img)

# THE FIX (Bug 2): Add the to unwrap the batch before grabbing the confidence
pred_idx = pred_index.numpy()
diagnosis = CLASSES[pred_idx]
confidence = float(preds[0][pred_idx]) * 100

print("\n" + "="*40)
print(f"DIAGNOSIS:  {diagnosis}")
print(f"CONFIDENCE: {confidence:.2f}%")
print(f"HEATMAP SAVED AS: {output_path}")
print("="*40)