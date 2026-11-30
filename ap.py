from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import os
import sqlite3
import pickle
import numpy as np
import faiss
import tensorflow as tf
from werkzeug.security import check_password_hash
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Secret key is required to use 'session' for login/logout
app.secret_key = os.environ.get('SECRET_KEY', 'dev-only-change-me')  # set SECRET_KEY in your environment

# --- CONFIGURATION & PATHS ---
DB_PATH = r'D:\Wyrdrobe_Project\wyrdrobe.db'
INDEX_PATH = r'D:\Wyrdrobe_Project\fashion_index.index'
ID_MAP_PATH = r'D:\Wyrdrobe_Project\id_map.pkl'
UPLOAD_FOLDER = r'D:\Wyrdrobe_Project\static\uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row 
    return conn

# --- LOAD AI MODELS & DATA ---
print("⌛ Loading AI Model (ResNet50)...")
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
ai_model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalMaxPooling2D()
])

print("⌛ Loading FAISS Index and ID Map...")
index = faiss.read_index(INDEX_PATH)
with open(ID_MAP_PATH, 'rb') as f:
    p_ids_map = pickle.load(f)


def score_to_percent(score):
    """Convert a FAISS score to a 0-100 similarity percentage.

    Assumes the stored vectors and the query vector are L2-normalised.
    - Inner-product index: score is the cosine similarity.
    - L2 index: score is the squared distance, and cosine = 1 - d/2.
    """
    if index.metric_type == faiss.METRIC_L2:
        similarity = 1.0 - float(score) / 2.0
    else:
        similarity = float(score)
    return int(round(max(0.0, min(1.0, similarity)) * 100))


@app.route('/')
def home():
    """Opens the AI Home.html page first."""
    return render_template('AIHome.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        u_name = request.form.get('username')
        u_pass = request.form.get('password')

        conn = get_db_connection()
        user = conn.execute('SELECT * FROM USER WHERE username = ?', (u_name,)).fetchone()
        conn.close()

        # Compare the hashed password
        if user and check_password_hash(user['password'], u_pass):
            session['user_logged_in'] = True
            session['user_id'] = user['id']
            session['username'] = user['username']
            return redirect(url_for('upload_page'))
        
        return "Invalid Username or Password."
    return render_template('AIlogin2.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        reg_name = request.form.get('name') 
        reg_email = request.form.get('email')
        reg_password = request.form.get('password')
        reg_phone = request.form.get('phone') 
        reg_gender = request.form.get('gender')

        # Hash the password for security
        from werkzeug.security import generate_password_hash
        hashed_pw = generate_password_hash(reg_password, method='pbkdf2:sha256')

        conn = get_db_connection()
        try:
            conn.execute(
                'INSERT INTO USER (username, email, password, phone, gender) VALUES (?, ?, ?, ?, ?)',
                (reg_name, reg_email, hashed_pw, reg_phone, reg_gender)
            )
            conn.commit()
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            return "Email already registered."
        finally:
            conn.close()
    return render_template('AIRegister.html')
import random
from flask import session, jsonify, request

# Temporary storage for OTPs (In a real app, use Redis or a DB)
otp_storage = {}

@app.route('/send_otp', methods=['POST'])
def send_otp():
    phone = request.json.get('phone')
    if not phone:
        return jsonify({"success": False, "message": "Phone number required"})
    
    # Generate a 6-digit OTP
    otp = str(random.randint(100000, 999999))
    otp_storage[phone] = otp
    
    # FOR PROJECT DEMO: Print it in terminal so you can "read" it
    print(f"DEBUG: OTP for {phone} is {otp}")
    
    # In a real app, you'd call an SMS API here
    return jsonify({"success": True, "message": "OTP sent successfully!"})

@app.route('/verify_otp', methods=['POST'])
def verify_otp():
    phone = request.json.get('phone')
    user_otp = request.json.get('otp')
    
    if phone in otp_storage and otp_storage[phone] == user_otp:
        return jsonify({"success": True, "message": "Verified!"})
    else:
        return jsonify({"success": False, "message": "Invalid OTP"})
    
@app.route('/upload')
def upload_page():
    """Protects the upload page; only visible if logged in."""
    if not session.get('user_logged_in'):
        return redirect(url_for('login'))
    return render_template('AIUpload.html')

@app.route('/logout')
def logout():
    """Clears the session and goes back to home."""
    session.clear()
    return redirect(url_for('home'))


@app.route('/predict', methods=['POST'])
def predict():
    if not session.get('user_id'): 
        return redirect(url_for('login'))

    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']
    img_name = file.filename
    user_id = session.get('user_id')
    img_path = os.path.join(UPLOAD_FOLDER, img_name)
    file.save(img_path)
    #SAVE TO IMAGE TABLE ---
    try:
        conn = get_db_connection()
        relative_path = f"static/uploads/{img_name}"
        conn.execute("INSERT INTO IMAGE (userID, imgpath) VALUES (?, ?)",
                     (user_id, relative_path))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error saving to IMAGE table: {e}")
    # --- SAVE TO SEARCH HISTORY ---
    try:
        conn = get_db_connection()
        conn.execute("INSERT INTO SEARCH_HISTORY (user_id, query_img) VALUES (?, ?)",
                     (user_id, file.filename))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error saving history: {e}")

    # --- AI VECTOR EXTRACTION ---
    img = image.load_img(img_path, target_size=(224, 224))
    x = preprocess_input(np.expand_dims(image.img_to_array(img), axis=0))
    
    user_vector = ai_model.predict(x, verbose=0).flatten().astype('float32')
    user_vector /= np.linalg.norm(user_vector)

    # --- FAISS SEARCH ---
    distances, indices = index.search(np.array([user_vector]), k=6)
    matches = [(p_ids_map[idx], score_to_percent(score))
               for idx, score in zip(indices[0], distances[0]) if idx != -1]
    recommended_ids = [pid for pid, _ in matches]

    # --- FETCH PRODUCT DETAILS ---
    results = [] # Initialize the list
    conn = get_db_connection()
    for pid, match_pct in matches:
        # Fetch Pname and imgpath from PRODUCT table
        row = conn.execute("SELECT Pname, imgpath FROM PRODUCT WHERE P_ID = ?", (pid,)).fetchone()
        if row:
            results.append({
                'name': row['Pname'],
                'image': f"/static/images/{row['imgpath']}",
                'match': match_pct,
            })
    conn.close()
    # --- SAVE RECOMMENDATIONS TO DATABASE ---
    try:
        conn = get_db_connection()
        
        for pid in recommended_ids:
            conn.execute('''
                INSERT INTO RECOMMENDATION (userID, P_ID) 
                VALUES (?, ?)
            ''', (user_id, pid))
        
        conn.commit()
        conn.close()
        print(f" Successfully saved {len(recommended_ids)} recommendations for User {user_id}")
    except Exception as e:
        print(f" Error saving recommendations: {e}") 

    return render_template('AIRecommend.html', products=results)

@app.route('/settings', methods=['GET', 'POST'])
def settings():
    if not session.get('user_id'):
        return redirect(url_for('login'))
    
    user_id = session.get('user_id')
    conn = get_db_connection()

    if request.method == 'POST':
        # Get data from form
        new_email = request.form.get('email')
        new_phone = request.form.get('phone')
        new_pass = request.form.get('password')

        if new_pass: 
            from werkzeug.security import generate_password_hash
            hashed_pw = generate_password_hash(new_pass, method='pbkdf2:sha256')
            conn.execute('UPDATE USER SET email=?, phone=?, password=? WHERE id=?', 
                         (new_email, new_phone, hashed_pw, user_id))
        else:
            conn.execute('UPDATE USER SET email=?, phone=? WHERE id=?', 
                         (new_email, new_phone, user_id))
        
        conn.commit()
        conn.close()
        return redirect(url_for('upload_page'))

    # GET request: Load current data to show in inputs
    user = conn.execute('SELECT * FROM USER WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    return render_template('AIAccountSetting.html', user=user)

@app.route('/delete_account', methods=['POST'])
def delete_account():
    if not session.get('user_id'):
        return redirect(url_for('login'))
    
    user_id = session.get('user_id')
    conn = get_db_connection()
    # Delete from all related tables to maintain referential integrity
    conn.execute('DELETE FROM RECOMMENDATION WHERE userID = ?', (user_id,))
    conn.execute('DELETE FROM SEARCH_HISTORY WHERE user_id = ?', (user_id,))
    conn.execute('DELETE FROM IMAGE WHERE userID = ?', (user_id,))
    conn.execute('DELETE FROM USER WHERE id = ?', (user_id,))
    conn.commit()
    conn.close()
    
    session.clear()
    return redirect(url_for('home'))

@app.route('/history')
def view_history():
    # 1. Security Check: Only logged-in users can see history
    if not session.get('user_id'):
        return redirect(url_for('login'))

    user_id = session.get('user_id')
    
    # 2. Fetch data from SQLite
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row 
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT query_img, search_date 
        FROM SEARCH_HISTORY 
        WHERE user_id = ? 
        ORDER BY search_date DESC
    ''', (user_id,))
    
    user_history = cursor.fetchall()
    conn.close()

    return render_template('history.html', history=user_history)
# 1. THE MAPPING (Using your exact 90-category keywords)
# These keys and values must match your database list exactly
STYLE_MAPPING = {
    "Shirts": ["Trousers", "Casual Shoes", "Watches", "Belts"],
    "Tshirts": ["Jeans", "Shorts", "Sneakers", "Caps"],
    "Kurtas": ["Leggings", "Flats", "Dupatta"],
    "Sarees": ["Heels", "Clutches", "Jewellery Set"],
    "Dresses": ["Heels", "Handbags", "Sunglasses"],
    "Trousers": ["Shirts", "Formal Shoes", "Belts"],
    "Jeans": ["Tshirts", "Sneakers", "Backpacks"],
    "Tops": ["Skirts", "Jeans", "Flats"],
    "Kurtis": ["Leggings", "Sandals", "Earrings"],
    "Watches": ["Shirts", "Tshirts", "Blazers"]
}

@app.route('/productview')
def productview():
    product_name = request.args.get('name', '')
    product_img = request.args.get('img', '')
    
    # Standardize for matching
    search_name = product_name.lower()
    pair_suggestions = []
    matched_category = None

    # 2. THE SEARCH LOGIC
    # We loop through our mapping keys to see if one exists in the product name
    for key in STYLE_MAPPING.keys():
        if key.lower() in search_name:
            pair_suggestions = STYLE_MAPPING[key]
            matched_category = key
            break
    
    # 3. FALLBACK
    # If no category is found in the name, suggest neutral accessories
    if not pair_suggestions:
        pair_suggestions = ["Watches", "Sunglasses", "Wallets"]
        print(f"DEBUG: No direct match for '{product_name}'. Using fallbacks.")
    else:
        print(f"DEBUG: Successfully matched '{product_name}' to Category: {matched_category}")

    pairings_data = []
    conn = get_db_connection()
    
    for item_type in pair_suggestions:
        # Use LIKE with wildcards to find the category in the DB
        # This handles cases like 'Men Tshirts' or 'Tshirts (Round Neck)'
        query = "SELECT P_ID, Pname FROM product WHERE category LIKE ? ORDER BY RANDOM() LIMIT 1"
        res = conn.execute(query, (f'%{item_type}%',)).fetchone()
        
        if res:
            pairings_data.append({
                'name': item_type,
                'image': f"/static/images/{res['P_ID']}.jpg",
                'display_name': res['Pname']
            })
    
    conn.close()
            
    return render_template('productview.html', 
                           name=product_name, 
                           img=product_img, 
                           pairings=pairings_data)
if __name__ == '__main__':
    # Run the server
    app.run(debug=True, port=5000)