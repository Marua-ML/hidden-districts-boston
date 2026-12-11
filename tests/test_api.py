import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, bundle

client = TestClient(app)


def peak(hour, width=1.5):
    h = np.arange(24)
    return list(np.exp(-((h - hour) ** 2) / (2 * width ** 2)) + 0.01)


WEEKEND = peak(14, 4)


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'


def test_morning_peak_is_residential():
    # острый утренний пик выездов = отсюда уезжают на работу
    r = client.post('/predict', json={'weekday': peak(8), 'weekend': WEEKEND})
    assert r.status_code == 200
    assert 'жилые' in r.json()['type_name']


def test_evening_peak_is_work():
    r = client.post('/predict', json={'weekday': peak(17), 'weekend': WEEKEND})
    assert 'работа' in r.json()['type_name']


def test_scores_sum_to_one():
    r = client.post('/predict', json={'weekday': peak(8), 'weekend': WEEKEND}).json()
    assert abs(sum(r['scores'].values()) - 1) < 1e-3
    assert len(r['scores']) == bundle['kmeans'].n_clusters


def test_scale_does_not_matter():
    # API работает с формой дня: умножение всех чисел на константу не меняет ответ
    a = client.post('/predict', json={'weekday': peak(17), 'weekend': WEEKEND}).json()
    b = client.post('/predict', json={'weekday': [x * 50 for x in peak(17)], 'weekend': [x * 50 for x in WEEKEND]}).json()
    assert a['type_id'] == b['type_id']


@pytest.mark.parametrize('bad', [
    {'weekday': [1.0] * 23, 'weekend': [1.0] * 24},          # не 24 часа
    {'weekday': [-1.0] + [1.0] * 23, 'weekend': [1.0] * 24},  # отрицательное число
    {'weekday': [0.0] * 24, 'weekend': [1.0] * 24},          # ни одной поездки
    {'weekday': [1.0] * 24},                                 # нет выходных
    {'weekday': [float('inf')] + [1.0] * 23, 'weekend': [1.0] * 24},  # бесконечность
    {'weekday': [1.0] * 24, 'weekend': [float('nan')] + [1.0] * 23},  # NaN
])
def test_invalid_input_rejected(bad):
    # тело собираю сам: json.dumps пишет inf/nan как Infinity/NaN, httpx такие числа отправлять отказывается
    r = client.post('/predict', content=json.dumps(bad), headers={'content-type': 'application/json'})
    assert r.status_code == 422


def test_real_zones_match_notebook():
    # на реальных профилях из Stage 1 API должен давать те же типы, что ноутбук
    prof = pd.read_csv('results/zone_profiles.csv', index_col=0)
    types = pd.read_csv('results/zone_types.csv', index_col=0)
    for tract in prof.index[:20]:
        row = prof.loc[tract].values
        r = client.post('/predict', json={'weekday': list(row[:24]), 'weekend': list(row[24:])}).json()
        assert r['type_id'] == types.loc[tract, 'cluster']
