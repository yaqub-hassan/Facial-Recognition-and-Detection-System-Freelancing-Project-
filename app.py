import os
import sys
import threading
import webbrowser
import base64
import cv2
import numpy as np
from PIL import Image
from datetime import datetime
from functools import wraps
import json

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session, Response, jsonify
)
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt

# Optional: load environment variables from a .env file if desired
# from dotenv import load_dotenv
# load_dotenv()


# --- Helper functions for path handling (development vs. PyInstaller frozen bundle) ---
def get_base_path():
    """
    Returns the base path for resource lookup:
    - If frozen by PyInstaller, sys._MEIPASS where bundled resources are unpacked.
    - Else, the directory of this script.
    """
    if getattr(sys, 'frozen', False):
        return sys._MEIPASS
    return os.path.abspath(os.path.dirname(__file__))


def get_data_dir():
    """
    Returns a writable data directory path:
    - When frozen: place next to the executable.
    - Else: place under project directory /data.
    Ensures the directory exists.
    """
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        data_dir = os.path.join(exe_dir, 'data')
    else:
        base_dir = os.path.abspath(os.path.dirname(__file__))
        data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def get_cascade_path():
    """
    Returns the path to the Haar cascade XML file:
    - When frozen: it is bundled under sys._MEIPASS.
    - Else: in the project directory.
    """
    base = get_base_path()
    return os.path.join(base, 'haarcascade_frontalface_default.xml')


def get_model_path():
    """
    Returns the path for the classifier model file:
    - When frozen: next to the executable.
    - Else: under project directory.
    """
    if getattr(sys, 'frozen', False):
        exe_dir = os.path.dirname(sys.executable)
        return os.path.join(exe_dir, 'classifier.xml')
    else:
        base_dir = os.path.abspath(os.path.dirname(__file__))
        return os.path.join(base_dir, 'classifier.xml')


# --- Handle bundle paths for PyInstaller (templates/static) ---
if getattr(sys, 'frozen', False):
    base_path = sys._MEIPASS
    template_folder = os.path.join(base_path, 'templates')
    static_folder = os.path.join(base_path, 'static')
else:
    base_dir = os.path.abspath(os.path.dirname(__file__))
    template_folder = os.path.join(base_dir, 'templates')
    static_folder = os.path.join(base_dir, 'static')

# Initialize Flask app with correct template/static folders
app = Flask(
    __name__,
    template_folder=template_folder,
    static_folder=static_folder
)

# Secret key (override via environment variable in production)
app.secret_key = os.environ.get('APP_SECRET', 'change_this_secret')

# --- Database configuration ---
DB_USER = os.environ.get('DB_USER', 'root')
DB_PASS = os.environ.get('DB_PASS', '')
DB_HOST = os.environ.get('DB_HOST', 'localhost')
DB_NAME = os.environ.get('DB_NAME', 'face_recognition')

app.config['SQLALCHEMY_DATABASE_URI'] = (
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}/{DB_NAME}?charset=utf8mb4"
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

# --- Models ---
class User(db.Model):
    __tablename__ = 'users'
    id            = db.Column(db.Integer, primary_key=True)
    first_name    = db.Column(db.String(50), nullable=False)
    last_name     = db.Column(db.String(50), nullable=False)
    username      = db.Column(db.String(50), unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    phone         = db.Column(db.String(20))
    password_hash = db.Column(db.String(128), nullable=False)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = bcrypt.generate_password_hash(password).decode('utf-8')

    def check_password(self, password):
        return bcrypt.check_password_hash(self.password_hash, password)


class Trainee(db.Model):
    __tablename__ = 'trainees'
    id = db.Column(db.Integer, primary_key=True)
    first_name = db.Column(db.String(50), nullable=False)
    last_name = db.Column(db.String(50), nullable=False)
    info = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    @property
    def display_name(self):
        return f"{self.first_name} {self.last_name}"


class Notification(db.Model):
    __tablename__ = 'notifications'
    id = db.Column(db.Integer, primary_key=True)
    trainee_id = db.Column(db.Integer, db.ForeignKey('trainees.id'), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    trainee = db.relationship('Trainee', backref='notifications')


# Create tables if not exist
with app.app_context():
    db.create_all()


# --- Helper functions for authentication ---
def current_user():
    """Return the logged-in User object or None."""
    user_id = session.get('user_id')
    if not user_id:
        return None
    return db.session.get(User, user_id)


def login_required(fn):
    """Decorator to ensure user is logged in."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        user = db.session.get(User, session['user_id'])
        if not user:
            session.pop('user_id', None)
            flash('Session expired. Please log in again.', 'warning')
            return redirect(url_for('login'))
        return fn(*args, **kwargs)
    return wrapper


# --- Authentication routes ---
@app.route('/')
def root():
    return redirect(url_for('login'))


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        fname = request.form.get('first_name', '').strip()
        lname = request.form.get('last_name', '').strip()
        uname = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        phone = request.form.get('phone', '').strip() or None
        pw    = request.form.get('password', '')
        cpw   = request.form.get('confirm_password', '')
        if not fname or not lname or not uname or not email or not pw or not cpw:
            flash('Please fill in all required fields.', 'warning')
        elif pw != cpw:
            flash('Passwords do not match.', 'danger')
        elif User.query.filter((User.email==email)|(User.username==uname)).first():
            flash('Email or username already taken.', 'warning')
        else:
            user = User(
                first_name=fname,
                last_name=lname,
                username=uname,
                email=email,
                phone=phone
            )
            user.set_password(pw)
            db.session.add(user)
            db.session.commit()
            flash('Account created! Please log in.', 'success')
            return redirect(url_for('login'))
    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        identifier = request.form.get('email', '').strip()
        pw = request.form.get('password', '')
        user = None
        if '@' in identifier:
            user = User.query.filter_by(email=identifier.lower()).first()
        if not user:
            user = User.query.filter_by(username=identifier).first()
        if user and user.check_password(pw):
            session['user_id'] = user.id
            flash('Logged in successfully!', 'success')
            return redirect(url_for('index'))
        flash('Invalid credentials.', 'danger')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('user_id', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        user = User.query.filter_by(email=email).first()
        if not user:
            flash('Email not found.', 'warning')
        else:
            # TODO: integrate email sending
            flash('Password reset instructions sent to your email (not actually sent).', 'info')
        return redirect(url_for('login'))
    return render_template('forgot_password.html')


@app.route('/change-password', methods=['GET', 'POST'])
@login_required
def change_password():
    user = current_user()
    if request.method == 'POST':
        old = request.form.get('current_password', '')
        new = request.form.get('new_password', '')
        con = request.form.get('confirm_password', '')
        if not user.check_password(old):
            flash('Current password incorrect.', 'danger')
        elif new != con:
            flash('New passwords do not match.', 'danger')
        else:
            user.set_password(new)
            db.session.commit()
            flash('Password changed successfully.', 'success')
            return redirect(url_for('index'))
    return render_template('change_password.html')


# --- User management routes ---
@app.route('/manage_users')
@login_required
def manage_users():
    users = User.query.order_by(User.created_at.desc()).all()
    return render_template('manage_user.html', users=users)


@app.route('/delete_user/<int:uid>', methods=['POST'])
@login_required
def delete_user(uid):
    if session['user_id'] == uid:
        return jsonify(success=False, error="Cannot delete yourself."), 400
    user = db.session.get(User, uid)
    if not user:
        return jsonify(success=False, error="User not found."), 404
    db.session.delete(user)
    db.session.commit()
    return jsonify(success=True)


# --- Trainee CRUD routes ---
@app.route('/trainees')
@login_required
def list_trainees():
    trainees = Trainee.query.order_by(Trainee.created_at.desc()).all()
    return render_template('user_information.html', trainees=trainees)


@app.route('/trainees/add', methods=['GET', 'POST'])
@login_required
def add_trainee():
    if request.method == 'POST':
        first = request.form.get('first_name', '').strip()
        last = request.form.get('last_name', '').strip()
        info = request.form.get('info', '').strip() or None
        if not first or not last:
            flash('First and Last names are required.', 'danger')
            return render_template('trainee_form.html', trainee=None)
        new = Trainee(first_name=first, last_name=last, info=info)
        db.session.add(new)
        db.session.commit()
        flash('Trainee created successfully.', 'success')
        return redirect(url_for('list_trainees'))
    return render_template('trainee_form.html', trainee=None)


@app.route('/trainees/edit/<int:tid>', methods=['GET', 'POST'])
@login_required
def edit_trainee(tid):
    trainee = Trainee.query.get_or_404(tid)
    if request.method == 'POST':
        first = request.form.get('first_name', '').strip()
        last = request.form.get('last_name', '').strip()
        info = request.form.get('info', '').strip() or None
        if not first or not last:
            flash('First and Last names are required.', 'danger')
            return render_template('trainee_form.html', trainee=trainee)
        trainee.first_name = first
        trainee.last_name = last
        trainee.info = info
        db.session.commit()
        flash('Trainee updated successfully.', 'success')
        return redirect(url_for('list_trainees'))
    return render_template('trainee_form.html', trainee=trainee)


@app.route('/trainees/delete/<int:tid>', methods=['POST'])
@login_required
def delete_trainee(tid):
    trainee = Trainee.query.get_or_404(tid)
    db.session.delete(trainee)
    db.session.commit()
    flash('Trainee deleted.', 'info')
    return redirect(url_for('list_trainees'))


# --- Notifications routes ---
@app.route('/notifications')
@login_required
def view_notifications():
    notifications = Notification.query.order_by(Notification.timestamp.desc()).all()
    return render_template('notification.html', notifications=notifications)


@app.route('/notifications/delete/<int:nid>', methods=['POST'])
@login_required
def delete_notification(nid):
    notif = Notification.query.get(nid)
    if not notif:
        flash('Notification not found.', 'warning')
    else:
        db.session.delete(notif)
        db.session.commit()
        flash('Notification deleted.', 'success')
    return redirect(url_for('view_notifications'))


@app.route('/notifications/clear', methods=['POST'])
@login_required
def clear_notifications():
    Notification.query.delete()
    db.session.commit()
    flash('All notifications cleared.', 'info')
    return redirect(url_for('view_notifications'))


# --- Dashboard ---
@app.route('/index')
@login_required
def index():
    user = current_user()
    return render_template('index.html', user=user)


# --- Module 1: Generate Dataset (inline webcam capture) ---
@app.route('/capture', methods=['GET'])
@login_required
def capture_page():
    """
    Render the inline capture page. User selects a Trainee first.
    """
    trainees = Trainee.query.order_by(Trainee.created_at.desc()).all()
    session.pop('capture_trainee_id', None)
    session['capture_count'] = 0
    return render_template('capture.html', trainees=trainees)


@app.route('/capture_start', methods=['POST'])
@login_required
def capture_start():
    """
    Called when user clicks “Start Capture”: expects JSON { trainee_id }.
    """
    data = request.get_json(silent=True)
    if not data or 'trainee_id' not in data:
        return jsonify(success=False, error="No trainee_id provided"), 400
    try:
        tid = int(data['trainee_id'])
    except (ValueError, TypeError):
        return jsonify(success=False, error="Invalid trainee_id"), 400
    trainee = Trainee.query.get(tid)
    if not trainee:
        return jsonify(success=False, error="Trainee not found"), 404
    session['capture_trainee_id'] = tid
    session['capture_count'] = 0
    return jsonify(success=True)


@app.route('/capture_data', methods=['POST'])
@login_required
def capture_data():
    """
    Receives JSON { image: dataUrl } from JS.
    Detects face, crops/resizes to 200x200 grayscale, saves as data/trainee.<id>_<name>.<count>.jpg.
    """
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify(success=False, error="No image data"), 400
    img_data = data['image']
    try:
        header, b64 = img_data.split(',', 1)
    except ValueError:
        return jsonify(success=False, error="Invalid data URL"), 400
    try:
        img_bytes = base64.b64decode(b64)
    except Exception:
        return jsonify(success=False, error="Base64 decode error"), 400

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(success=False, error="Failed to decode image"), 400

    cascade_path = get_cascade_path()
    if not os.path.exists(cascade_path):
        return jsonify(success=False, error="Cascade not found"), 500
    face_cascade = cv2.CascadeClassifier(cascade_path)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    if len(faces) == 0:
        return jsonify(success=False, error="No face detected"), 200

    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
    face = frame[y:y+h, x:x+w]
    try:
        face = cv2.resize(face, (200, 200))
        face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    except Exception:
        return jsonify(success=False, error="Crop/resize error"), 200

    tid = session.get('capture_trainee_id')
    if not tid:
        return jsonify(success=False, error="No trainee selected. Restart capture."), 400
    trainee = Trainee.query.get(tid)
    if not trainee:
        return jsonify(success=False, error="Selected trainee not found."), 404

    # Safe name: replace spaces with underscores; avoid dots in names
    safe_name = f"{trainee.first_name}_{trainee.last_name}".replace(' ', '_')
    count = session.get('capture_count', 0) + 1

    # Save image in writable data directory
    data_dir = get_data_dir()
    filename = os.path.join(data_dir, f"trainee.{trainee.id}_{safe_name}.{count}.jpg")

    try:
        cv2.imwrite(filename, face_gray)
    except Exception as e:
        return jsonify(success=False, error=f"Write error: {e}"), 500

    session['capture_count'] = count
    return jsonify(success=True, count=count)


# --- Module 2: Train Dataset ---
def train_classifier(data_dir="data", model_path="classifier.xml"):
    """
    Walks through data_dir, picking up both:
      - captured files named trainee.<id>_<name>.<count>.jpg, and
      - manual files named <Name>.<count>.jpg
    Trains an LBPH recognizer on all images, writes classifier.xml,
    and writes data/labels.json mapping label IDs → display names.
    """
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    faces = []
    ids = []
    abs_data = get_data_dir()
    if not os.path.exists(abs_data):
        raise RuntimeError(f"Data directory not found: {abs_data}. Capture dataset first.")

    # 1) load existing DB trainees
    with app.app_context():
        trainees = Trainee.query.all()
    id_to_name = {t.id: t.first_name for t in trainees}
    next_id = max(id_to_name.keys(), default=0) + 1
    manual_names = {}

    # 2) collect images & assign IDs
    for root, dirs, files in os.walk(abs_data):
        dirs[:] = [d for d in dirs if not d.startswith('.')]
        for fname in files:
            if fname.startswith('.'):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in valid_exts:
                continue

            filepath = os.path.join(root, fname)
            try:
                img = Image.open(filepath).convert('L')
            except Exception as e:
                print(f"Skipping {filepath}: {e}")
                continue
            image_np = np.array(img, dtype='uint8')

            parts = fname.split('.')
            if parts[0] == 'trainee' and len(parts) >= 3:
                # captured by your app: trainee.<id>_<name>.<count>.jpg
                try:
                    user_id = int(parts[1].split('_',1)[0])
                except ValueError:
                    print(f"Bad format, skipping: {fname}")
                    continue
            else:
                # manual drop: <Name>.<count>.jpg
                name = parts[0]
                if name not in manual_names:
                    manual_names[name] = next_id
                    id_to_name[next_id] = name
                    next_id += 1
                user_id = manual_names[name]

            faces.append(image_np)
            ids.append(user_id)

    if not faces:
        raise RuntimeError("No valid images found in data directory. Capture dataset first.")

    # 3) train and save model
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    model_full = get_model_path()
    recognizer.write(model_full)

    # 4) dump labels.json
    labels_path = os.path.join(abs_data, 'labels.json')
    with open(labels_path, 'w') as f:
        json.dump(id_to_name, f)

    return model_full


@app.route('/train', methods=['GET', 'POST'])
@login_required
def train_page():
    if request.method == 'POST':
        try:
            model_full = train_classifier(data_dir="data", model_path="classifier.xml")
            flash(f"Training succeeded. Model saved to {model_full}", "success")
        except Exception as e:
            flash(f"Training error: {e}", "danger")
        return render_template('train.html')
    return render_template('train.html')


# --- Module 3: Face Recognition (live stream) ---
def gen_recognition_frames(id_to_name, camera_index=0, threshold_dist=60):
    cascade_path = get_cascade_path()
    model_path   = get_model_path()
    if not os.path.exists(cascade_path) or not os.path.exists(model_path):
        print("[Recognition] Cascade or classifier missing")
        return

    face_cascade = cv2.CascadeClassifier(cascade_path)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    try:
        recognizer.read(model_path)
    except Exception as e:
        print(f"[Recognition] Failed to read model: {e}")
        return

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"[Recognition] Cannot open webcam (index={camera_index})")
        return
    print(f"[Recognition] Webcam opened at index {camera_index}")

    # Push an application context so we can do DB operations inside the loop
    ctx = app.app_context()
    ctx.push()

    # Track which trainee IDs we've already created notifications for, in this session
    notified_ids = set()

    try:
        while True:
            try:
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
                for (x, y, w, h) in faces:
                    face_img = gray[y:y+h, x:x+w]
                    try:
                        face_resized = cv2.resize(face_img, (200, 200))
                        label_id, pred = recognizer.predict(face_resized)
                    except Exception as e:
                        print("[Recognition] Predict error:", e)
                        continue

                    if pred is not None and label_id is not None and pred < threshold_dist:
                        name = id_to_name.get(label_id, f"Trainee {label_id}")
                        confidence = max(0, min(100, 100 - pred))
                        text = f"{name} ({confidence:.0f}%)"
                        color = (0,255,0)
                        # Create a notification if not already in database
                        if label_id not in notified_ids:
                            exists = Notification.query.filter_by(trainee_id=label_id).first()
                            if not exists:
                                try:
                                    new_notif = Notification(trainee_id=label_id)
                                    db.session.add(new_notif)
                                    db.session.commit()
                                    print(f"[Recognition] Notification created for trainee {label_id}")
                                except Exception as e:
                                    db.session.rollback()
                                    print(f"[Recognition] Notification DB error: {e}")
                            notified_ids.add(label_id)
                    else:
                        text = "Unknown"
                        color = (0,0,255)
                    cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
                    cv2.putText(frame, text, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                ret2, buffer = cv2.imencode('.jpg', frame)
                if not ret2:
                    continue
                frame_bytes = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                print("[Recognition] Exception in loop:", e)
                break
    finally:
        cap.release()
        ctx.pop()


@app.route('/recognition')
@login_required
def recognition():
    model_path = get_model_path()
    if not os.path.exists(model_path):
        flash("Classifier not found. Please train dataset first.", "warning")
        return redirect(url_for('index'))
    return render_template('recognition.html')


@app.route('/recognition_feed')
@login_required
def recognition_feed():
    """
    Streams MJPEG frames with names loaded from data/labels.json.
    """
    # load label map
    labels_path = os.path.join(get_data_dir(), 'labels.json')
    try:
        with open(labels_path, 'r') as f:
            id_to_name = json.load(f)
        # convert keys back to int
        id_to_name = {int(k): v for k, v in id_to_name.items()}
    except Exception:
        flash("Label mapping not found. Please retrain first.", "warning")
        return redirect(url_for('index'))

    return Response(
        gen_recognition_frames(id_to_name, camera_index=0, threshold_dist=60),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# --- Simple error handlers to avoid missing-template issues ---
@app.errorhandler(404)
def not_found(error):
    return "Page not found", 404


@app.errorhandler(500)
def internal_error(error):
    return "Internal server error", 500


# --- Automatically open browser on startup (optional) ---
if __name__ == '__main__':
    # Delay opening browser slightly
    threading.Timer(1.0, lambda: webbrowser.open('http://127.0.0.1:5000/login')).start()
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=False)
