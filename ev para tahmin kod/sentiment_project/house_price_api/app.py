from flask import Flask, request, jsonify, send_from_directory, render_template_string, session
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime
import os
import joblib
import numpy as np
import logging
import json
import requests
from flask import redirect
from urllib.parse import quote_plus
import io
try:
    from PIL import Image
    HAS_PIL = True
except Exception:
    HAS_PIL = False

APP_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
SCALER_PATH = os.path.join(APP_DIR, "scaler.pkl")

app = Flask(__name__, static_folder='static')
CORS(app)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-please-change')

# basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('house_price_api')


def heuristic_predict(features: dict) -> float:
    """Simple fallback heuristic when no trained model exists.
    features expected: area_sqm, bedrooms, bathrooms, location_score (0-10)
    """
    area = float(features.get("area_sqm", 50))
    beds = float(features.get("bedrooms", 2))
    baths = float(features.get("bathrooms", 1))
    loc = float(features.get("location_score", 5))

    # base price per sqm depending on location score
    base_per_sqm = 1000 + (loc - 5) * 200  # local scale
    estimate = area * base_per_sqm + (beds - 1) * 5000 + (baths - 1) * 3000
    return float(max(10000, estimate))


def load_model():
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            scaler = None
            if os.path.exists(SCALER_PATH):
                scaler = joblib.load(SCALER_PATH)
            logger.info(f"Loaded model from {MODEL_PATH}")
            return model, scaler
        except Exception:
            logger.exception("Failed to load model")
            return None, None
    return None, None


def load_mock_listings():
    try:
        path = os.path.join(APP_DIR, 'static', 'sample_listings.json')
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data
    except Exception:
        logger.exception('Failed to load mock listings')
        return []


def save_listings(listings):
    try:
        path = os.path.join(APP_DIR, 'static', 'sample_listings.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(listings, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        logger.exception('Failed to save listings')
        return False


def load_users():
    path = os.path.join(APP_DIR, 'users.json')
    if not os.path.exists(path):
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        logger.exception('Failed to load users')
        return {}


def save_users(users):
    path = os.path.join(APP_DIR, 'users.json')
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        logger.exception('Failed to save users')
        return False


# Image upload directory
UPLOAD_DIR = os.path.join(APP_DIR, 'static', 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
MAX_UPLOAD_BYTES = int(os.environ.get('MAX_UPLOAD_BYTES', 5 * 1024 * 1024))  # 5 MB default
MAX_IMAGE_DIM = int(os.environ.get('MAX_IMAGE_DIM', 2000))  # max width/height when resizing


@app.route('/upload_image', methods=['POST'])
def upload_image():
    if 'user' not in session:
        return jsonify({'error': 'authentication required'}), 401
    if 'file' not in request.files:
        return jsonify({'error': 'no file uploaded'}), 400
    f = request.files['file']
    if f.filename == '':
        return jsonify({'error': 'empty filename'}), 400
    filename = secure_filename(f.filename)
    # check extension
    ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({'error': 'file type not allowed'}), 400
    # basic mimetype check
    mimetype = (f.mimetype or '')
    if not mimetype.startswith('image/'):
        return jsonify({'error': 'invalid mimetype'}), 400

    # Read bytes to validate size and optionally resize
    try:
        data = f.read()
    except Exception:
        return jsonify({'error': 'failed to read file'}), 400

    size = len(data)
    if size <= 0:
        return jsonify({'error': 'empty file'}), 400
    if size > MAX_UPLOAD_BYTES:
        return jsonify({'error': 'file too large', 'max_bytes': MAX_UPLOAD_BYTES}), 413

    # prepend timestamp to avoid collisions
    ts = datetime.utcnow().strftime('%Y%m%d%H%M%S')
    name = f"{ts}-{filename}"
    dest = os.path.join(UPLOAD_DIR, name)

    try:
        if HAS_PIL:
            # Attempt to open and optionally resize
            try:
                img = Image.open(io.BytesIO(data))
                img_format = img.format if getattr(img, 'format', None) else ext.upper()
                # Resize if too large
                w, h = img.size
                maxdim = MAX_IMAGE_DIM
                if max(w, h) > maxdim:
                    ratio = maxdim / float(max(w, h))
                    nw = int(w * ratio)
                    nh = int(h * ratio)
                    img = img.resize((nw, nh), Image.LANCZOS)
                # Save optimized
                save_kwargs = {}
                if img_format.upper() in ('JPEG', 'JPG'):
                    save_kwargs['quality'] = 85
                    save_kwargs['optimize'] = True
                img.save(dest, format=img_format, **save_kwargs)
            except Exception:
                # If Pillow failed to process, fallback to writing raw bytes
                with open(dest, 'wb') as out:
                    out.write(data)
        else:
            # No Pillow: simply write bytes
            with open(dest, 'wb') as out:
                out.write(data)

        url = f"/static/uploads/{name}"
        return jsonify({'status': 'ok', 'url': url})
    except Exception:
        logger.exception('Failed to save uploaded file')
        return jsonify({'error': 'failed to save file'}), 500


@app.route('/delete_listing', methods=['POST'])
def delete_listing():
    if 'user' not in session:
        return jsonify({'error': 'authentication required'}), 401
    data = request.get_json() or {}
    lid = data.get('id')
    if not lid:
        return jsonify({'error': 'id required'}), 400
    listings = load_mock_listings()
    item = next((l for l in listings if l.get('id') == lid), None)
    if not item:
        return jsonify({'error': 'not found'}), 404
    if item.get('owner') != session.get('user'):
        return jsonify({'error': 'forbidden'}), 403
    listings = [l for l in listings if l.get('id') != lid]
    if not save_listings(listings):
        return jsonify({'error': 'failed to save'}), 500
    return jsonify({'status': 'ok'})


@app.route('/edit_listing', methods=['POST'])
def edit_listing():
    if 'user' not in session:
        return jsonify({'error': 'authentication required'}), 401
    data = request.get_json() or {}
    lid = data.get('id')
    if not lid:
        return jsonify({'error': 'id required'}), 400
    listings = load_mock_listings()
    idx = next((i for i,l in enumerate(listings) if l.get('id') == lid), None)
    if idx is None:
        return jsonify({'error': 'not found'}), 404
    if listings[idx].get('owner') != session.get('user'):
        return jsonify({'error': 'forbidden'}), 403
    # update allowed fields
    allowed = ['title','price','rent_price','bedrooms','bathrooms','area_sqm','description','image_urls']
    for k in allowed:
        if k in data:
            listings[idx][k] = data[k]
    if not save_listings(listings):
        return jsonify({'error': 'failed to save'}), 500
    return jsonify({'status':'ok','listing':listings[idx]})


def fetch_real_listings(payload: dict):
    """Fetch listings from a RapidAPI-style provider.

    Expects these environment variables to be set when using provider 'rapidapi':
      - RAPIDAPI_HOST (e.g. 'provider.example.com')
      - RAPIDAPI_KEY

    The function attempts to map common provider fields into our internal shape.
    If the provider response format differs you'll need to adapt the mapping below.
    """
    host = os.environ.get('RAPIDAPI_HOST')
    key = os.environ.get('RAPIDAPI_KEY')
    if not host or not key:
        logger.warning('RAPIDAPI_HOST or RAPIDAPI_KEY not set; cannot fetch real listings')
        return []

    url = f'https://{host}/search'
    params = {
        'beds': payload.get('bedrooms'),
        'baths': payload.get('bathrooms'),
        'min_area': int(payload.get('area_sqm', 0) * 0.8),
        'max_area': int(payload.get('area_sqm', 0) * 1.2),
    }
    headers = {
        'x-rapidapi-key': key,
        'x-rapidapi-host': host,
        'Accept': 'application/json'
    }

    try:
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
    except Exception:
        logger.exception('Error calling RapidAPI provider')
        return []

    results = []
    raw_list = data.get('results') or data.get('listings') or data.get('data') or []
    for item in raw_list:
        # heuristically map common fields, fallback to None if missing
        _id = item.get('id') or item.get('listing_id') or item.get('uid')
        title = item.get('title') or item.get('headline') or item.get('address') or ''
        price = item.get('price') or item.get('list_price')
        bedrooms = item.get('bedrooms') or item.get('beds') or item.get('bed_count')
        bathrooms = item.get('bathrooms') or item.get('baths') or item.get('bath_count')
        area = item.get('area') or item.get('sqft') or item.get('size')
        images = item.get('photos') or item.get('images') or item.get('image_urls') or []
        url_link = item.get('url') or item.get('detail_url') or item.get('permalink')

        # normalize area to sqm if provider uses sqft (simple conversion heuristic)
        try:
            if area and area > 1000:  # likely sqft
                area_sqm = round(float(area) * 0.092903, 1)
            else:
                area_sqm = area
        except Exception:
            area_sqm = area

        results.append({
            'id': _id,
            'title': title,
            'price': price,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'area_sqm': area_sqm,
            'image_urls': images,
            'url': url_link
        })

    return results


@app.route('/search_listings', methods=['POST'])
def search_listings():
    """Search for listings matching given features.

    This endpoint uses a mock dataset by default. To connect a real provider,
    implement `fetch_real_listings(payload)` and call it instead.
    """
    payload = request.get_json() or request.form or {}
    # Simple matching: filter mock listings by bedroom/bath/area +/- tolerance
    try:
        area = float(payload.get('area_sqm', 0))
        beds = int(payload.get('bedrooms', 0))
        baths = int(payload.get('bathrooms', 0))
        loc = float(payload.get('location_score', 0))
    except Exception:
        return jsonify({"error": "Invalid input values."}), 400

    # If environment variable LISTING_PROVIDER == 'real', placeholder to call real API
    provider = os.environ.get('LISTING_PROVIDER', 'mock')
    listings = []
    all_listings = load_mock_listings()

    if provider == 'mock':
        # Build a simple similarity score for each mock listing so results change when inputs change.
        scored = []
        for L in all_listings:
            try:
                l_beds = float(L.get('bedrooms', 0))
                l_baths = float(L.get('bathrooms', 0))
                l_area = float(L.get('area_sqm', 0))
                l_loc = float(L.get('location_score', 5))
            except Exception:
                # skip malformed entries
                continue

            # Normalize differences into similarity scores in [0,1]
            bed_score = max(0.0, 1.0 - (abs(l_beds - beds) / max(1.0, beds)))
            bath_score = max(0.0, 1.0 - (abs(l_baths - baths) / max(1.0, baths)))
            area_score = max(0.0, 1.0 - (abs(l_area - area) / max(1.0, area)))
            loc_score = max(0.0, 1.0 - (abs(l_loc - loc) / 10.0))

            # weighted sum (tuneable)
            combined = (bed_score * 0.35) + (bath_score * 0.2) + (area_score * 0.3) + (loc_score * 0.15)

            scored.append((combined, L))

        # Keep only reasonably matching listings, sort descending by score
        scored = sorted(scored, key=lambda x: x[0], reverse=True)

        # Choose from the top-N to add variety while still being relevant
        import random
        top_n = min(len(scored), 10)
        chosen = []
        if top_n > 0:
            # sample up to 5 from top_n without duplicates
            pool = [item for (_s, item) in scored[:top_n]]
            random.shuffle(pool)
            chosen = pool[:5]

        # If we don't have enough, fill with random other listings
        if len(chosen) < 5:
            remaining = [L for L in all_listings if L not in chosen]
            random.shuffle(remaining)
            needed = 5 - len(chosen)
            chosen += remaining[:needed]

        listings = chosen
    else:
        # Real provider integration point (not implemented)
        logger.info('LISTING_PROVIDER set to real; but no integration code is configured')
        listings = []

    return jsonify({"count": len(listings), "listings": listings})


@app.route('/register', methods=['POST'])
def register():
    data = request.get_json() or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return jsonify({'error': 'username and password required'}), 400
    users = load_users()
    if username in users:
        return jsonify({'error': 'username already exists'}), 400
    users[username] = {'password': generate_password_hash(password)}
    save_users(users)
    session['user'] = username
    return jsonify({'status': 'ok', 'username': username})


@app.route('/login', methods=['POST'])
def login():
    data = request.get_json() or {}
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    if not username or not password:
        return jsonify({'error': 'username and password required'}), 400
    users = load_users()
    user = users.get(username)
    if not user or not check_password_hash(user.get('password',''), password):
        return jsonify({'error': 'invalid credentials'}), 401
    session['user'] = username
    return jsonify({'status': 'ok', 'username': username})


@app.route('/logout', methods=['POST','GET'])
def logout():
    session.pop('user', None)
    return jsonify({'status': 'ok'})


@app.route('/submit_listing', methods=['POST'])
def submit_listing():
    if 'user' not in session:
        return jsonify({'error': 'authentication required'}), 401
    data = request.get_json() or {}
    # minimal validation
    title = data.get('title') or ''
    ltype = data.get('type') or 'buy'
    try:
        price = data.get('price')
        rent_price = data.get('rent_price')
        bedrooms = int(data.get('bedrooms', 0))
        bathrooms = int(data.get('bathrooms', 0))
        area_sqm = float(data.get('area_sqm', 0))
    except Exception:
        return jsonify({'error': 'invalid numeric fields'}), 400

    listings = load_mock_listings()
    # build id
    import time, uuid
    lid = f'user-{session.get("user")}-{int(time.time())}-{uuid.uuid4().hex[:6]}'
    new = {
        'id': lid,
        'title': title,
        'price': price,
        'rent_price': rent_price,
        'type': ltype,
        'bedrooms': bedrooms,
        'bathrooms': bathrooms,
        'area_sqm': area_sqm,
        'location_score': data.get('location_score', 5),
        'address': data.get('address',''),
        'year_built': data.get('year_built',''),
        'heating': data.get('heating',''),
        'energy_rating': data.get('energy_rating',''),
        'description': data.get('description',''),
        'amenities': data.get('amenities', []),
        'contact_email': data.get('contact_email', ''),
        'flooring': data.get('flooring',''),
        'parking': data.get('parking',''),
        'pets_allowed': bool(data.get('pets_allowed', False)),
        'furnished': bool(data.get('furnished', False)),
        'property_tax_yearly': data.get('property_tax_yearly'),
        'utilities_average': data.get('utilities_average'),
        'image_urls': data.get('image_urls', []),
        'url': data.get('url',''),
        'owner': session.get('user')
    }
    listings.insert(0, new)
    saved = save_listings(listings)
    if not saved:
        return jsonify({'error': 'failed to save listing'}), 500
    return jsonify({'status': 'ok', 'listing': new})


@app.route('/my_listings')
def my_listings():
    if 'user' not in session:
        return jsonify({'error': 'authentication required'}), 401
    user = session.get('user')
    listings = load_mock_listings()
    ours = [l for l in listings if l.get('owner') == user]
    return jsonify({'count': len(ours), 'listings': ours})


@app.route('/listing/<listing_id>')
def listing_page(listing_id):
        """Render a simple page for a single listing from the mock dataset.

        This allows users to click "View listing" and see a full page with gallery and details.
        """
        listings = load_mock_listings()
        item = next((l for l in listings if l.get('id') == listing_id), None)
        if not item:
                return ("Listing not found", 404)

        # Build a sensible external URL: if the item has a real URL that is not the example placeholder, use it.
        external = item.get('url') or ''
        if 'example-listings.com' in (external or '') or external.strip() == '':
                # Fallback: open a Google search for the title+area so the user lands somewhere useful
                q = f"{item.get('title','') } {item.get('area_sqm','') }m2 {item.get('address','') }"
                external = f"https://www.google.com/search?q={quote_plus(q)}"

        html = '''
        <!doctype html>
        <html lang="en">
                <head>
                        <meta charset="utf-8">
                        <meta name="viewport" content="width=device-width,initial-scale=1">
                        <title>{{ title }}</title>
                        <style>
                                body{background:#000;color:#fff;font-family:Inter,Arial,Helvetica,sans-serif;padding:24px}
                                .card{max-width:980px;margin:0 auto;background:rgba(255,255,255,0.03);padding:18px;border-radius:12px}
                                .gallery{display:flex;gap:8px;flex-wrap:wrap}
                                .gallery img{width:32%;border-radius:8px;object-fit:cover}
                                a.button{display:inline-block;margin-top:12px;padding:10px 14px;background:linear-gradient(90deg,#8b5cf6,#06b6d4);color:white;border-radius:8px;text-decoration:none}
                                .meta{color:#9aa;margin-top:6px}
                                .section{margin-top:12px}
                                .amenities{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
                                .amenities .chip{background:rgba(255,255,255,0.03);padding:6px 10px;border-radius:999px;font-size:13px}
                        </style>
                </head>
                <body>
                        <div class="card">
                                <h1>{{ title }}</h1>
                                <div class="meta">Price: {{ price }} • {{ bedrooms }} beds • {{ bathrooms }} baths • {{ area_sqm }} m² • Location score: {{ location_score }}</div>
                                <div class="section">
                                    <strong>Address:</strong> {{ address }}
                                </div>
                                <div class="section">
                                    <strong>Description:</strong>
                                    <div>{{ description }}</div>
                                </div>
                                <div class="section">
                                    <strong>Details:</strong>
                                    <div>Year built: {{ year_built }} • Heating: {{ heating }} • Energy rating: {{ energy_rating }}</div>
                                </div>
                                <div class="section">
                                    <strong>Amenities:</strong>
                                    <div class="amenities">
                                        {% for a in amenities %}
                                            <div class="chip">{{ a }}</div>
                                        {% endfor %}
                                    </div>
                                </div>
                                <div style="height:14px"></div>
                                <div class="gallery">
                                        {% for img in images %}
                                                <img src="{{ img }}" alt="">
                                        {% endfor %}
                                </div>
                                                <div>
                                                        <a class="button" href="{{ external_url }}" target="_blank" rel="noopener">Open on external site</a>
                                                        <a class="button" style="margin-left:8px;background:#444" href="/">Back</a>
                                                        <button id="contact-btn" class="button" style="margin-left:8px;background:#0a7;border:none;cursor:pointer">Contact seller</button>
                                                </div>
                                                <!-- phone modal -->
                                                <div id="phone-modal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,0.8);align-items:center;justify-content:center;z-index:9999">
                                                        <div style="background:#071125;padding:18px;border-radius:12px;max-width:420px;margin:0 auto;color:#fff;text-align:center">
                                                                <h3 style="margin-top:0">Contact seller</h3>
                                                                <p id="phone-text" style="font-size:18px;letter-spacing:0.6px;margin:8px 0"></p>
                                                                <div style="margin-top:12px;display:flex;gap:8px;justify-content:center">
                                                                        <a id="phone-call" href="#" style="background:#06b6d4;color:#022;padding:8px 12px;border-radius:8px;text-decoration:none">Call</a>
                                                                        <button id="phone-close" style="background:#444;color:#fff;padding:8px 12px;border-radius:8px;border:none">Close</button>
                                                                </div>
                                                                <div style="margin-top:10px;color:#9aa;font-size:13px">Or email: <a href="mailto:{{ contact_email }}" style="color:#cfe">{{ contact_email }}</a></div>
                                                        </div>
                                                </div>

                                                <script>
                                                    // Generate a random phone number for a random country (US, TR, CA, UK, AU)
                                                    function randInt(n){return Math.floor(Math.random()*n)}
                                                    function formatUS(){ // +1 (XXX) XXX-XXXX
                                                        const a = randInt(900)+100; const b = randInt(900)+100; const c = randInt(10000)+0; return `+1 (${a}) ${b}-${String(c).padStart(4,'0')}` }
                                                    function formatCA(){ return formatUS() } // same format as US
                                                    function formatTR(){ // +90 5XX XXX XX XX
                                                        const a = 5*100 + randInt(900); const b = randInt(900)+100; const c = randInt(90)+10; const d = randInt(90)+10; return `+90 ${a} ${b} ${String(c).padStart(2,'0')} ${String(d).padStart(2,'0')}` }
                                                    function formatUK(){ // +44 7XXX XXXXXX
                                                        const a = 700 + randInt(300); const b = randInt(1000000); return `+44 ${a} ${String(b).padStart(6,'0')}` }
                                                    function formatAU(){ // +61 4XX XXX XXX
                                                        const a = 400 + randInt(600); const b = randInt(900)+100; const c = randInt(900)+100; return `+61 ${a} ${b} ${c}` }

                                                    const generators = [
                                                        {code:'US',fn:formatUS},
                                                        {code:'TR',fn:formatTR},
                                                        {code:'CA',fn:formatCA},
                                                        {code:'UK',fn:formatUK},
                                                        {code:'AU',fn:formatAU}
                                                    ];

                                                    document.getElementById('contact-btn').addEventListener('click', ()=>{
                                                        const pick = generators[randInt(generators.length)];
                                                        const phone = pick.fn();
                                                        const text = `${pick.code} — ${phone}`;
                                                        const phoneText = document.getElementById('phone-text');
                                                        const call = document.getElementById('phone-call');
                                                        phoneText.textContent = text;
                                                        // set tel: link (remove spaces and punctuation for tel: when possible)
                                                        const tel = 'tel:' + phone.replace(/[^+0-9]/g,'');
                                                        call.setAttribute('href', tel);
                                                        document.getElementById('phone-modal').style.display = 'flex';
                                                    });
                                                    document.getElementById('phone-close').addEventListener('click', ()=>{
                                                        document.getElementById('phone-modal').style.display = 'none';
                                                    });
                                                </script>
                        </div>
                </body>
        </html>
        '''

        return render_template_string(html,
                                                                    title=item.get('title'),
                                                                    price=item.get('price'),
                                                                    bedrooms=item.get('bedrooms'),
                                                                    bathrooms=item.get('bathrooms'),
                                                                    area_sqm=item.get('area_sqm'),
                                                                    images=item.get('image_urls', []),
                                                                    external_url=external,
                                                                    address=item.get('address',''),
                                                                    description=item.get('description','No description available.'),
                                                                    year_built=item.get('year_built','—'),
                                                                    heating=item.get('heating','—'),
                                                                    energy_rating=item.get('energy_rating','—'),
                                                                    amenities=item.get('amenities',[]),
                                                                    contact_email=item.get('contact_email','info@example.com'),
                                                                    location_score=item.get('location_score','—'))



@app.route('/music')
def music():
    """Serve a relaxing background music track.

    Priority:
      1. If a local file exists at static/music/relaxing.mp3, serve it.
      2. Else if environment variable MUSIC_URL is set, redirect to it.
      3. Else return 404.
    """
    music_path = os.path.join(APP_DIR, 'static', 'music', 'relaxing.mp3')
    if os.path.exists(music_path):
        # serve local file
        return send_from_directory(os.path.join(APP_DIR, 'static', 'music'), 'relaxing.mp3')
    music_url = os.environ.get('MUSIC_URL')
    if music_url:
        return redirect(music_url)
    return jsonify({"error": "No music available. Add static/music/relaxing.mp3 or set MUSIC_URL."}), 404


@app.route('/')
def index():
    return send_from_directory('static', 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.get_json() or request.form or {}

    # Expected fields
    fields = ['area_sqm', 'bedrooms', 'bathrooms', 'location_score']
    # Build feature vector in fixed order
    try:
        # Validate inputs and provide defaults
        values = []
        for f in fields:
            v = payload.get(f, None)
            if v is None:
                # if missing, attempt to use 0 or sensible default
                if f == 'area_sqm':
                    v = 50
                elif f == 'bedrooms':
                    v = 2
                elif f == 'bathrooms':
                    v = 1
                else:
                    v = 5
            values.append(float(v))
    except Exception:
        return jsonify({"error": "Invalid input values. Ensure numeric."}), 400

    model, scaler = load_model()
    if model is not None:
        X = np.array(values).reshape(1, -1)
        if scaler is not None:
            X = scaler.transform(X)
        # If RandomForest, compute per-estimator predictions to form quantiles
        try:
            if hasattr(model, 'estimators_'):
                # collect predictions from each tree
                per_tree = np.array([est.predict(X) for est in model.estimators_])
                # per_tree shape: (n_estimators, 1)
                per_tree = per_tree.reshape(per_tree.shape[0], -1)[:, 0]
                p10 = float(np.percentile(per_tree, 10))
                p50 = float(np.percentile(per_tree, 50))
                p90 = float(np.percentile(per_tree, 90))
                pred = p50
                lower = p10
                upper = p90
            else:
                pred = float(model.predict(X)[0])
                lower = pred * 0.88
                upper = pred * 1.12
        except Exception:
            logger.exception('Error computing model quantiles; falling back to mean prediction')
            pred = float(model.predict(X)[0])
            lower = pred * 0.88
            upper = pred * 1.12
    else:
        pred = heuristic_predict(dict(zip(fields, values)))
        lower = pred * 0.88
        upper = pred * 1.12

    return jsonify({
        "estimate": round(pred, 2),
        "lower": round(lower, 2),
        "upper": round(upper, 2),
        "units": "currency",
        "method": "model" if model is not None else "heuristic"
    })



@app.route('/health')
def health():
    return jsonify({"status": "ok"})


if __name__ == '__main__':
    # Run local dev server
    app.run(host='0.0.0.0', port=5000, debug=True)
