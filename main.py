import dill
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from model.pipeline import clean_sessions, clip_outliers, add_traffic_type, add_advertisement_type, \
    clean_hits, clean_hits_categoricals, add_ratio_features, fill_missing_numeric, \
    add_user_avg_features


def aggregate_hits(df):
    """
    Агрегирует события по session_id и формирует признаки для модели.
    """
    df_agg = df.groupby('session_id').agg(
        session_date=('hit_date', 'first'),
        hit_number_count=('hit_number', 'count'),
        unique_event_label=('event_label', 'nunique'),
        unique_pages=('hit_page_path', 'nunique'),
        unique_events=('event_action', 'nunique'),
    ).reset_index()
    return df_agg

def aggregate_user_features(df):
    """
    Агрегирует сессионные фичи на уровень пользователя (client_id)
    """
    df_agg = df.groupby('client_id').agg(
        session_count=('session_id', 'nunique'),
        days_active=('visit_date', lambda x: (x.max() - x.min()).days),
        visit_number_count=('visit_number', 'count'),
        device_brand=('device_brand', 'first'),
        device_browser=('device_browser', 'nunique'),
        device_screen_resolution=('device_screen_resolution', 'first'),
        traffic_type_count=('traffic_type', 'nunique'),
        organic_ratio=('traffic_type', lambda x: (x=='organic').mean()),
        unique_ad_sources=('utm_source', 'nunique'),
        unique_utm_campaign=('utm_campaign', 'nunique'),
        unique_utm_adcontent=('utm_adcontent', 'nunique'),
        social_ratio=('advertisement_type', lambda x: (x=='social_network').mean()),
        unique_device_category=('device_category', 'nunique'),
        geo_country=('geo_country', 'nunique'),
        geo_city=('geo_city', 'nunique'),
        hit_number_sum=('hit_number_count', 'sum'),
        unique_events=('unique_events', 'sum'),
    ).reset_index()
    return df_agg

def convert_types(df):
    """
    Приводит к int:
    - hit_number_sum
    - unique_events
    - target
    """
    df = df.copy()

    df['hit_number_sum'] = df['hit_number_sum'].astype(int)
    df['unique_events'] = df['unique_events'].astype(int)

    return df




app = FastAPI()
with open('model/cars_pipe.pkl', 'rb') as file:
   model = dill.load(file)



# Модель для одной сессии
class Session(BaseModel):
    session_id: str
    client_id: str
    visit_date: str
    visit_time: str
    visit_number: int
    utm_source: str
    utm_medium: str
    utm_campaign: str
    utm_adcontent: str
    utm_keyword: str
    device_category: str
    device_os: str
    device_brand: str
    device_model: str
    device_screen_resolution: str
    device_browser: str
    geo_country: str
    geo_city: str

# Модель для одного хита
class Hit(BaseModel):
    session_id: str
    hit_date: str
    hit_time: str
    hit_number: int
    hit_type: str
    hit_referer: str
    hit_page_path: str
    event_category: str
    event_action: str
    event_label: str
    event_value: str

# Основная модель для POST-запроса
class Form(BaseModel):
    sessions: List[Session]
    hits: List[Hit]


class Prediction(BaseModel):
    Client_id: str
    Result: int


@app.get('/status')
def status():
    return "I'm OK"


@app.get('/version')
def version():
    return model['metadata']


@app.post('/predict', response_model=Prediction)
def predict(form: Form):
    df_sessions = pd.DataFrame([s.dict() for s in form.sessions])
    df_sessions_clean = clean_sessions(df_sessions)
    df_sessions_clean = clip_outliers(df_sessions_clean, 'visit_number')
    df_sessions_feature = add_traffic_type(df_sessions_clean)
    df_sessions_feature = add_advertisement_type(df_sessions_feature)

    df_hits = pd.DataFrame([h.model_dump() for h in form.hits])
    df_hits_clean = clean_hits(df_hits)
    if 'target' in df_hits_clean.columns:
        df_hits_clean = df_hits_clean.drop(columns=['target'])
    df_hits_clean = clean_hits_categoricals(df_hits_clean)
    df_hits_clean = clip_outliers(df_hits_clean, 'hit_number')
    df_hits_agg = aggregate_hits(df_hits_clean)
    df_hits_agg = add_ratio_features(df_hits_agg)

    df_full = df_sessions_feature.merge(
        df_hits_agg,
        on='session_id',
        how='left'
    )

    numeric_cols = [
        'session_date', 'hit_number_count', 'unique_event_label',
        'unique_pages', 'unique_events', 'pages_ratio'
    ]

    df_full = fill_missing_numeric(df_full, numeric_cols)

    df_full['visit_date'] = pd.to_datetime(df_full['visit_date'])

    df_full_agg = aggregate_user_features(df_full)
    df_full_agg = add_user_avg_features(df_full_agg)
    df_full_agg = convert_types(df_full_agg)

    df_result = df_full_agg[['client_id']].copy()
    threshold = 0.02
    y_proba = model['model'].predict_proba(df_full_agg)[:, 1]
    y = (y_proba >= threshold).astype(int)
    df_result['prediction'] = y
    print(df_result)

    return {
        'Client_id': df_full_agg['client_id'].iloc[0],
        'Result': int(y[0])
    }

