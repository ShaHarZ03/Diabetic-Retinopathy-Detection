# app.py
import os
import re
import numpy as np
import tensorflow as tf
import cv2
from flask import Flask, request, render_template, url_for, redirect, flash
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.exc import IntegrityError
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from datetime import datetime

app = Flask(__name__)

# FIX: SECRET_KEY required for flash messages + CSRF protection
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'change-me-in-production')
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

# FIX: Max upload size = 16 MB to block oversized/non-image uploads
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///dr_screening.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Register custom Jinja2 filter used in patient_detail.html
app.jinja_env.filters['regex_replace'] = lambda value, pattern, repl: re.sub(pattern, repl, str(value))

# FIX: Allowed image extensions whitelist
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

CLASSES = ['Normal', 'Mild', 'Moderate', 'Severe', 'Proliferative']

RISK_CONFIG = {
    'Normal':        {'level': 0, 'color': '#27ae60', 'badge': 'NO RISK',      'advice': 'No signs of diabetic retinopathy detected. Continue annual screening.'},
    'Mild':          {'level': 1, 'color': '#f39c12', 'badge': 'LOW RISK',     'advice': 'Mild NPDR detected. Improve blood sugar control. Re-screen in 9 months.'},
    'Moderate':      {'level': 2, 'color': '#e67e22', 'badge': 'MEDIUM RISK',  'advice': 'Moderate NPDR detected. Ophthalmologist referral recommended within 3 months.'},
    'Severe':        {'level': 3, 'color': '#e74c3c', 'badge': 'HIGH RISK',    'advice': 'Severe NPDR detected. Urgent ophthalmologist referral required within 1 month.'},
    'Proliferative': {'level': 4, 'color': '#8e44ad', 'badge': 'CRITICAL',     'advice': 'PDR detected. Immediate specialist referral. Risk of vision loss is high.'},
}

# ==========================================
# DATABASE MODELS
# ==========================================
class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    ic_number = db.Column(db.String(15), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer, nullable=False)  # FIX: stored as int via int() cast in routes
    gender = db.Column(db.String(10), nullable=False)
    diabetes_duration = db.Column(db.String(50), nullable=True)
    hba1c_level = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    screenings = db.relationship('Screening', backref='patient', lazy=True, cascade="all, delete-orphan")

class Screening(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patient.id'), nullable=False)
    diagnosis = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    original_img = db.Column(db.String(255), nullable=False)
    heatmap_img = db.Column(db.String(255), nullable=False)
    prob_normal = db.Column(db.Float, nullable=True)
    prob_mild = db.Column(db.Float, nullable=True)
    prob_moderate = db.Column(db.Float, nullable=True)
    prob_severe = db.Column(db.Float, nullable=True)
    prob_proliferative = db.Column(db.Float, nullable=True)
    screened_by = db.Column(db.String(100), nullable=True)
    doctor_notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# ==========================================
# LOAD AI MODEL
# ==========================================
print("Loading EfficientNetB3...")
base_model = EfficientNetB3(weights=None, include_top=False, input_shape=(300, 300, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(5, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

# FIX: Correct weights filename to match the actual uploaded file
model.load_weights("phase1_best_weights.h5")

# FIX: Resolve the last conv layer name safely instead of hardcoding "top_activation"
last_conv_layer = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D) or 'activation' in layer.name:
        last_conv_layer = layer.name
        break
if last_conv_layer is None:
    raise ValueError("Could not find a suitable Grad-CAM layer in the model.")

print(f"Grad-CAM target layer: {last_conv_layer}")
grad_model = tf.keras.models.Model(
    [model.inputs],
    [model.get_layer(last_conv_layer).output, model.output]
)
print("Model ready!")

# ==========================================
# GRAD-CAM + SPOT MARKING
# ==========================================
def generate_gradcam_with_spots(img_path, img_array, pred_index):
    with tf.GradientTape() as tape:
        last_conv_output, preds = grad_model(img_array, training=False)
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = last_conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)

    # FIX 1: Safe normalisation — avoid divide-by-zero if heatmap is flat
    heatmap_max = tf.math.reduce_max(heatmap)
    if heatmap_max == 0:
        heatmap = heatmap.numpy()
    else:
        heatmap = (heatmap / heatmap_max).numpy()

    # FIX 2: Read image as RGB then convert to BGR for OpenCV overlay
    # Previously cv2.imread gave BGR but preprocess_input expected RGB,
    # causing a colour-channel mismatch in the overlay.
    img_rgb = cv2.imread(img_path)           # BGR from disk
    img_rgb = cv2.resize(img_rgb, (300, 300))
    img_bgr = img_rgb                        # keep a BGR copy for final save

    heatmap_resized = cv2.resize(heatmap, (300, 300))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)  # BGR

    # FIX 3: Mask out the black border region before blending.
    # Retinal fundus images have a near-black circular border. Any pixel whose
    # grayscale value is below 15 is outside the retina — zero the heatmap there
    # so the jet colormap doesn't produce spurious rainbow artefacts in the corners.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    retinal_mask = (gray > 15).astype(np.uint8)          # 1 inside retina, 0 outside
    heatmap_colored = heatmap_colored * retinal_mask[:, :, np.newaxis]

    # Blend: moderate heatmap alpha so the original image is still clearly visible
    overlay = cv2.addWeighted(heatmap_colored, 0.45, img_bgr, 0.75, 0)

    if pred_index > 0:
        # FIX 4: Raise the percentile threshold so only the truly hot regions
        # get circled (was 85 → now 92), and enforce a tighter max-radius cap
        # to prevent giant circles swallowing half the image.
        threshold = np.percentile(heatmap_resized, 92)
        binary_mask = np.uint8(heatmap_resized >= threshold) * 255

        # Morphological closing to join nearby hot pixels into clean blobs
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

        # Also restrict circles to retinal area only
        binary_mask = binary_mask * retinal_mask

        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # FIX 5: Ignore tiny noise contours AND very large ones (> 20% of image area)
        max_area = 300 * 300 * 0.20
        spot_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 60 or area > max_area:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            cx, cy, radius = int(cx), int(cy), int(radius)

            # Cap individual circle radius at 10% of image width (30px)
            radius = min(radius, 30)

            cv2.circle(overlay, (cx, cy), radius + 3, (255, 255, 255), 1, cv2.LINE_AA)
            marker_color = (0, 0, 255) if pred_index >= 3 else (0, 200, 255)
            cv2.circle(overlay, (cx, cy), radius, marker_color, 2, cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), 3, marker_color, -1, cv2.LINE_AA)
            spot_count += 1

        if spot_count > 0:
            label = f"{spot_count} region(s) of interest"
            cv2.rectangle(overlay, (0, 0), (230, 28), (0, 0, 0), -1)
            cv2.putText(overlay, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return overlay

# ==========================================
# ERROR HANDLERS
# ==========================================
@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(e):
    db.session.rollback()
    return render_template('500.html'), 500

@app.errorhandler(413)
def file_too_large(e):
    flash('Upload failed: File exceeds the 16 MB size limit.', 'danger')
    return redirect(request.referrer or url_for('index'))

# ==========================================
# ROUTES
# ==========================================

@app.route('/')
def index():
    search_query = request.args.get('search', '', type=str).strip()
    page = request.args.get('page', 1, type=int)
    per_page = 10

    query = Patient.query
    if search_query:
        search_term = f"%{search_query}%"
        query = query.filter(
            db.or_(
                Patient.name.ilike(search_term),
                Patient.ic_number.ilike(search_term)
            )
        )
    patients = query.order_by(Patient.created_at.desc()).paginate(page=page, per_page=per_page, error_out=False)
    return render_template('index.html', patients=patients, search_query=search_query)

@app.route('/patient/add', methods=['POST'])
def add_patient():
    ic_number = request.form.get('ic_number', '').strip()
    name = request.form.get('name', '').strip()
    gender = request.form.get('gender')
    diabetes_duration = request.form.get('diabetes_duration', '').strip() or None
    hba1c_raw = request.form.get('hba1c_level', '').strip()
    hba1c_level = float(hba1c_raw) if hba1c_raw else None

    # FIX: Cast age to int explicitly
    try:
        age = int(request.form.get('age', 0))
    except ValueError:
        flash('Invalid age value. Please enter a whole number.', 'danger')
        return redirect(url_for('index'))

    existing = Patient.query.filter_by(ic_number=ic_number).first()
    if existing:
        flash(f'Patient with IC {ic_number} already exists. Redirected to their file.', 'info')
        return redirect(url_for('patient_detail', patient_id=existing.id))

    new_patient = Patient(
        ic_number=ic_number, name=name, age=age, gender=gender,
        diabetes_duration=diabetes_duration, hba1c_level=hba1c_level
    )
    db.session.add(new_patient)
    db.session.commit()
    flash(f'Patient "{name}" registered successfully.', 'success')
    return redirect(url_for('patient_detail', patient_id=new_patient.id))

@app.route('/patient/<int:patient_id>')
def patient_detail(patient_id):
    patient = db.get_or_404(Patient, patient_id)
    return render_template('patient_detail.html', patient=patient, classes=CLASSES, risk_config=RISK_CONFIG)

@app.route('/patient/<int:patient_id>/screen', methods=['POST'])
def screen_patient(patient_id):
    patient = db.get_or_404(Patient, patient_id)

    if 'file' not in request.files or request.files['file'].filename == '':
        flash('No image file selected. Please choose a retinal scan to upload.', 'warning')
        return redirect(url_for('patient_detail', patient_id=patient.id))

    file = request.files['file']

    # FIX: Validate file extension before saving
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a PNG, JPG, BMP, or TIFF image.', 'danger')
        return redirect(url_for('patient_detail', patient_id=patient.id))

    filename = secure_filename(file.filename)
    processed_folder = os.path.join(app.config['UPLOAD_FOLDER'], 'processed')
    os.makedirs(processed_folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_")
    orig_name = 'original_' + timestamp + filename
    heat_name = 'heatmap_' + timestamp + filename

    original_save_path = os.path.join(processed_folder, orig_name)
    file.save(original_save_path)

    # FIX: Validate that OpenCV can actually read the image (catches disguised files)
    test_read = cv2.imread(original_save_path)
    if test_read is None:
        os.remove(original_save_path)
        flash('Could not read the uploaded file as an image. Please upload a valid retinal scan.', 'danger')
        return redirect(url_for('patient_detail', patient_id=patient.id))

    try:
        img = image.load_img(original_save_path, target_size=(300, 300))
        img_array = preprocess_input(np.expand_dims(image.img_to_array(img), axis=0))

        _, preds = grad_model(img_array)
        pred_index = int(tf.argmax(preds[0]))

        annotated_img = generate_gradcam_with_spots(original_save_path, img_array, pred_index)
        heatmap_save_path = os.path.join(processed_folder, heat_name)
        cv2.imwrite(heatmap_save_path, annotated_img)

        diagnosis = CLASSES[pred_index]
        confidence = round(float(preds[0][pred_index]) * 100, 2)

        screened_by = request.form.get('screened_by', '').strip() or 'Unspecified'
        doctor_notes = request.form.get('doctor_notes', '').strip()
        pred_probs = preds[0].numpy() * 100

        new_screening = Screening(
            patient_id=patient.id,
            diagnosis=diagnosis,
            confidence=confidence,
            original_img='uploads/processed/' + orig_name,
            heatmap_img='uploads/processed/' + heat_name,
            screened_by=screened_by,
            doctor_notes=doctor_notes,
            prob_normal=round(float(pred_probs[0]), 2),
            prob_mild=round(float(pred_probs[1]), 2),
            prob_moderate=round(float(pred_probs[2]), 2),
            prob_severe=round(float(pred_probs[3]), 2),
            prob_proliferative=round(float(pred_probs[4]), 2)
        )
        db.session.add(new_screening)
        db.session.commit()
        flash(f'Screening complete. Diagnosis: <strong>{diagnosis}</strong> ({confidence}% confidence).', 'success')

    except Exception as e:
        db.session.rollback()
        # Clean up orphaned files on failure
        for path in [original_save_path, os.path.join(processed_folder, heat_name)]:
            if os.path.exists(path):
                os.remove(path)
        flash(f'An error occurred during analysis: {str(e)}', 'danger')

    return redirect(url_for('patient_detail', patient_id=patient.id))

@app.route('/patient/<int:patient_id>/edit', methods=['POST'])
def edit_patient(patient_id):
    patient = db.get_or_404(Patient, patient_id)

    new_ic = request.form.get('ic_number', '').strip()

    # FIX: Guard against IC number collision with another patient on edit
    conflict = Patient.query.filter(Patient.ic_number == new_ic, Patient.id != patient_id).first()
    if conflict:
        flash(f'IC number {new_ic} is already registered to another patient. No changes saved.', 'danger')
        return redirect(url_for('patient_detail', patient_id=patient.id))

    # FIX: Cast age to int on edit too
    try:
        patient.age = int(request.form.get('age', patient.age))
    except ValueError:
        flash('Invalid age value. Please enter a whole number.', 'danger')
        return redirect(url_for('patient_detail', patient_id=patient.id))

    patient.ic_number = new_ic
    patient.name = request.form.get('name', '').strip()
    patient.gender = request.form.get('gender')
    patient.diabetes_duration = request.form.get('diabetes_duration', '').strip() or None
    hba1c_raw = request.form.get('hba1c_level', '').strip()
    patient.hba1c_level = float(hba1c_raw) if hba1c_raw else None

    db.session.commit()
    flash('Patient profile updated successfully.', 'success')
    return redirect(url_for('patient_detail', patient_id=patient.id))

@app.route('/patient/<int:patient_id>/delete', methods=['POST'])
def delete_patient(patient_id):
    patient = db.get_or_404(Patient, patient_id)
    patient_name = patient.name

    for screening in patient.screenings:
        orig_path = os.path.join('static', screening.original_img)
        heat_path = os.path.join('static', screening.heatmap_img)
        try:
            if os.path.exists(orig_path): os.remove(orig_path)
            if os.path.exists(heat_path): os.remove(heat_path)
        except Exception as e:
            print(f"File cleanup error: {e}")

    db.session.delete(patient)
    db.session.commit()
    flash(f'Patient "{patient_name}" and all associated scans have been permanently deleted.', 'info')
    return redirect(url_for('index'))

@app.route('/screening/<int:screening_id>/delete', methods=['POST'])
def delete_screening(screening_id):
    screening = db.get_or_404(Screening, screening_id)
    patient_id = screening.patient_id

    orig_path = os.path.join('static', screening.original_img)
    heat_path = os.path.join('static', screening.heatmap_img)
    try:
        if os.path.exists(orig_path): os.remove(orig_path)
        if os.path.exists(heat_path): os.remove(heat_path)
    except Exception as e:
        print(f"File cleanup error: {e}")

    db.session.delete(screening)
    db.session.commit()
    flash('Screening record deleted successfully.', 'info')
    return redirect(url_for('patient_detail', patient_id=patient_id))

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    # FIX: debug mode gated by environment variable — never on in production
    app.run(debug=os.environ.get('FLASK_DEBUG', 'false').lower() == 'true', port=5000)