# House Price Estimator (Local)

This project provides a simple price estimation API for homes. The project consists of two main components:

- `app.py` : Flask-based API and static frontend (`static/index.html`).
- `model_train.py` : Optionally trains a model and saves `model.pkl` + `scaler.pkl` files.

## Installation

1. Create and activate a Python virtual environment.
2. Install required packages:

```powershell
python -m pip install -r house_price_api/requirements.txt
```

## Training the Model (Optional)

```powershell
python house_price_api/model_train.py
```

This command saves `model.pkl` and `scaler.pkl` files to the `house_price_api` folder. If these files do not exist, `app.py` will use a simple heuristic method at runtime.

## Running the API

```powershell
python house_price_api/app.py
```

The server will run on port 5000 (http://localhost:5000). The home page displays the `static/index.html` frontend.

## Usage

Example `POST /predict` JSON body:

```json
{
  "area_sqm": 80,
  "bedrooms": 2,
  "bathrooms": 1,
  "location_score": 5
}
```

Response:

```json
{
  "estimate": 350000.0,
  "lower": 308000.0,
  "upper": 392000.0,
  "units": "currency"
}
```

## Embedding in Google Sites

1. Deploy your application on a public URL (e.g., Heroku, Railway, Render, or your own server).
2. Go to Google Sites  Create new site  "Embed"  "Embed Code".
3. If your application is running on `https://example.com`, you can use an iframe:

```html
<iframe src="https://example.com" width="100%" height="700"></iframe>
```

## Notes and Development Ideas

- Use a real training dataset for production and improve the ML model.
- Add uncertainty models (quantile regression or prediction intervals) for estimates.
- Add authentication, rate-limiting, and HTTPS.

## Recent Improvements

- Added CORS (frontend can call API from different origins).
- Calculate P10/P50/P90 percentiles from RandomForest tree predictions when model is available  provides a more reliable estimate range.
- Added simple health check endpoint (`/health`).
- Added Dockerfile and Procfile, ready for Render/Heroku deployment.
- Added basic pytest tests (`tests/test_api.py`).

## Running with Docker

```powershell
docker build -t house-price-api:latest -f house_price_api/Dockerfile .
docker run -p 5000:5000 house-price-api:latest
```

## Connecting to Real Listing Provider (Template)

If you want to connect to an API that provides real listings (e.g., an MLS/listings API or a RapidAPI provider), follow these steps:

1. Obtain an API key from the provider. (Read the terms of service and usage policies.)
2. Add real integration code to the `provider == 'real'` condition in the `search_listings` function in `app.py`. Example (template):

```python
import requests

def fetch_real_listings(payload):
  API_KEY = os.environ.get('LISTINGS_API_KEY')
  url = 'https://api.example.com/search'
  params = {
    'beds': payload['bedrooms'],
    'baths': payload['bathrooms'],
    'min_area': int(payload['area_sqm'] * 0.8),
    'max_area': int(payload['area_sqm'] * 1.2),
    # other parameters depending on provider
  }
  headers = {'Authorization': f'Bearer {API_KEY}'}
  r = requests.get(url, params=params, headers=headers, timeout=10)
  r.raise_for_status()
  data = r.json()
  # Map provider response to our listing shape: id, title, price, bedrooms, bathrooms, area_sqm, image_urls[], url
  results = []
  for item in data.get('results', []):
    results.append({
      'id': item['id'],
      'title': item.get('title') or item.get('address'),
      'price': item.get('price'),
      'bedrooms': item.get('bedrooms'),
      'bathrooms': item.get('bathrooms'),
      'area_sqm': item.get('area'),
      'image_urls': item.get('photos', []),
      'url': item.get('url')
    })
  return results
```

3. Set environment variables `LISTING_PROVIDER=real` and `LISTINGS_API_KEY=<your_key>` and restart the server.

**Warning**: Each provider has different terms of service; some sites prohibit or restrict scraping or embedding. Please comply with the provider's policies.

## RapidAPI Integration (Example)

A ready-to-use template for RapidAPI-style providers has been added to the project. Steps:

1. Create a RapidAPI account (https://rapidapi.com) and find a Real-Estate provider (e.g., "Realtor", "US Real Estate", etc.).
2. Get the `x-rapidapi-host` value and API request example from the provider documentation.
3. Set these two environment variables in the environment where you run the project:

```powershell
$env:RAPIDAPI_HOST = "provider.example.com"
$env:RAPIDAPI_KEY = "<your_rapidapi_key>"
$env:LISTING_PROVIDER = "rapidapi"
```

4. `search_listings` will now make requests to the RapidAPI endpoint and attempt to transform the returned results into the application expected format. If the provider field names are different, make the necessary mappings in the `fetch_real_listings` function in `app.py`.

**Security and Usage Note**: Each provider on RapidAPI has different pricing and terms of service; some providers offer free demo data while others are paid. Keep your API key secret and comply with the service terms.

## Render / Heroku Quick Note

- After pushing your repo, you can point Render or Heroku to the `house_price_api` folder as the working directory or copy it to root. The Procfile uses `gunicorn app:app` to start the application.

## Background Music

Background music support has been added to the project. Usage:

1. Add a local MP3 file at `house_price_api/static/music/relaxing.mp3`.
2. Or set an environment variable to use a remote file:

```powershell
$env:MUSIC_URL = "https://example.com/path/to/your/relaxing.mp3"
```

The frontend will then automatically use the `/music` endpoint to play the audio. Note: Browsers typically block autoplay, so users may need to click a "Play" button on the page.

**License Notice**: Please only use music that you have copyright permission for or that is licensed as Creative Commons/royalty-free.
