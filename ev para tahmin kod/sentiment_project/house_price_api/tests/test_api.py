import sys
import os
import json
import pytest

# make sure we can import the app module
APP_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, APP_DIR)

from app import app


def test_health():
    client = app.test_client()
    r = client.get('/health')
    assert r.status_code == 200
    j = r.get_json()
    assert j.get('status') == 'ok'


def test_predict_defaults():
    client = app.test_client()
    payload = {"area_sqm": 80, "bedrooms": 2, "bathrooms": 1, "location_score": 5}
    r = client.post('/predict', data=json.dumps(payload), content_type='application/json')
    assert r.status_code == 200
    j = r.get_json()
    assert 'estimate' in j
    assert 'lower' in j
    assert 'upper' in j
