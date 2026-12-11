"""API: профиль зоны (среднее число выездов по часам) -> тип мобильности.

Модель обучена в notebooks/01_clusters.ipynb: доли по часам -> PCA(3) -> K-Means(3).
Какая версия модели используется, задаёт переменная окружения MODEL_PATH (на ней же держится откат).
"""
import math
import os
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(os.getenv('MODEL_PATH', Path(__file__).parent.parent / 'models' / 'zone_type_v1.joblib'))
bundle = joblib.load(MODEL_PATH)
MODEL_VERSION = MODEL_PATH.stem

app = FastAPI(title='Hidden Districts: zone mobility type', version=MODEL_VERSION)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # стандартный ответ 422 повторяет вход, а inf/NaN не сериализуются в JSON: возвращаю только место и причину ошибки
    detail = [{'loc': list(e.get('loc', [])), 'msg': e.get('msg', ''), 'type': e.get('type', '')} for e in exc.errors()]
    return JSONResponse(status_code=422, content={'detail': detail})


class ZoneProfile(BaseModel):
    weekday: list[float] = Field(..., description='24 числа: среднее число выездов в каждый час будней (0–23)')
    weekend: list[float] = Field(..., description='24 числа: то же для выходных и праздников')

    @field_validator('weekday', 'weekend')
    @classmethod
    def check_hours(cls, v):
        if len(v) != 24:
            raise ValueError('нужно ровно 24 значения, по одному на час')
        if any(not math.isfinite(x) or x < 0 for x in v):
            raise ValueError('значения должны быть конечными (не NaN и не бесконечность) и неотрицательными')
        if sum(v) <= 0:
            raise ValueError('в профиле нет ни одной поездки')
        return v


class Prediction(BaseModel):
    type_id: int
    type_name: str
    scores: dict
    model_version: str


def to_shares(p: ZoneProfile) -> np.ndarray:
    wd, we = np.array(p.weekday), np.array(p.weekend)
    return np.concatenate([wd / wd.sum(), we / we.sum()])[None, :]


@app.get('/health')
def health():
    return {'status': 'ok', 'model_version': MODEL_VERSION, 'n_types': int(bundle['kmeans'].n_clusters)}


@app.post('/predict', response_model=Prediction)
def predict(profile: ZoneProfile):
    z = bundle['pca'].transform(to_shares(profile))[:, :3]
    dist = bundle['kmeans'].transform(z)[0]
    # мягкая оценка близости к каждому типу: softmax от минус квадрата расстояния до центра
    w = np.exp(-(dist ** 2) / (2 * np.median(dist) ** 2))
    w = w / w.sum()
    k = int(np.argmin(dist))
    return Prediction(type_id=k, type_name=bundle['names'][k],
                      scores={bundle['names'][i]: round(float(w[i]), 4) for i in range(len(w))},
                      model_version=MODEL_VERSION)
