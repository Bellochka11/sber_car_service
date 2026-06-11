import dill
import pandas as pd
import pickle
import datetime


from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import FunctionTransformer



def simplify_browser(x):
    """Приводит device_browser к общим категориям"""
    if 'Instagram' in x:
        return 'Instagram'
    elif 'Safari' in x:
        return 'Safari'
    elif 'Android' in x:
        return 'Android'
    elif 'Opera' in x:
        return 'Opera'
    else:
        return x


# -----------------------------
# 2. Пайплайн очистки
# -----------------------------
def clean_sessions(df):
    def fill_na_and_keep_top(df, column, top_n=None, min_freq=None):
        """
        Заполняет NaN -> 'other', оставляет топ-N значений или значения с freq > min_freq,
        остальные помечает как 'other_small'
        """
        df[column] = df[column].fillna('other')

        if top_n:
            top_values = df[column].value_counts().index[:top_n]
        elif min_freq:
            vc = df[column].value_counts(normalize=True)
            top_values = vc[vc > min_freq].index
        else:
            top_values = df[column].unique()

        df[column] = df[column].where(df[column].isin(top_values), 'other_small')
        return df

    df_clean = df.copy()

    # utm_adcontent
    df_clean = fill_na_and_keep_top(df_clean, 'utm_adcontent', top_n=5)

    # utm_campaign
    df_clean = fill_na_and_keep_top(df_clean, 'utm_campaign', min_freq=0.01)

    # device_brand
    df_clean['device_brand'] = df_clean['device_brand'].replace(['', '(not set)'], 'other')
    df_clean = fill_na_and_keep_top(df_clean, 'device_brand', top_n=5)

    # utm_source
    df_clean['utm_source'] = df_clean['utm_source'].fillna('other')

    # device_screen_resolution
    df_clean = fill_na_and_keep_top(df_clean, 'device_screen_resolution', top_n=15)

    # device_browser
    df_clean['device_browser'] = df_clean['device_browser'].apply(simplify_browser)
    df_clean = fill_na_and_keep_top(df_clean, 'device_browser', top_n=6)

    # geo_country
    df_clean = fill_na_and_keep_top(df_clean, 'geo_country', top_n=5)

    # geo_city
    df_clean['geo_city'] = df_clean['geo_city'].replace('(not set)', 'other_small')
    df_clean = fill_na_and_keep_top(df_clean, 'geo_city', top_n=10)

    return df_clean

# -----------------------------
# 1. Функция для расчета границ выбросов
# -----------------------------

# -----------------------------
# 2. Функция для замены выбросов
# -----------------------------
def clip_outliers(df, column, factor=1.5):
    def calculate_outliers(data, factor=1.5):
        """
        Рассчитывает границы выбросов по IQR.
        Возвращает кортеж: (lower_bound, upper_bound)
        """
        q25 = data.quantile(0.25)
        q75 = data.quantile(0.75)
        iqr = q75 - q25
        lower = q25 - factor * iqr
        upper = q75 + factor * iqr
        return lower, upper

    """
    Обрезает значения столбца по верхней и нижней границе.
    """
    lower, upper = calculate_outliers(df[column], factor=factor)
    df[column] = df[column].clip(lower=lower, upper=upper)
    return df

# -----------------------------
# 1. Функция для типа трафика
# -----------------------------
def add_traffic_type(df, column='utm_medium', organic_sources=None):
    if organic_sources is None:
        organic_sources = ['organic', 'referral', '(none)']
    df['traffic_type'] = df[column].apply(lambda x: 'organic' if x in organic_sources else 'paid')
    return df

# -----------------------------
# 2. Функция для типа рекламы
# -----------------------------
def add_advertisement_type(df, column='utm_source', social_sources=None):
    if social_sources is None:
        social_sources = [
            'QxAxdyPLuQMEcrdZWdWb', 'MvfHsxITijuriZxsqZqt', 'ISrKoXQCxqqYvAZICvjs',
            'IZEXUFLARCUMynmHNBGo', 'PlbkrSYoHuZBWfYjYnfw','gVRrcxiDQubJiljoTbGm'
        ]
    df['advertisement_type'] = df[column].apply(lambda x: 'social_network' if x in social_sources else 'other')
    return df



################################################################
# -----------------------------
# 1. Функция для создания target
# -----------------------------


# -----------------------------
# 2. Функция для удаления лишних колонок
# -----------------------------

# -----------------------------
# 3. Пайплайн обработки df_hits
# -----------------------------
def clean_hits(df):
    def create_target(df, target_actions=None, target_column='target'):
        """
        Создает бинарную колонку target: 1, если event_action в target_actions, иначе 0
        """
        if target_actions is None:
            target_actions = [
                'sub_car_claim_click', 'sub_car_claim_submit_click',
                'sub_open_dialog_click', 'sub_custom_question_submit_click',
                'sub_call_number_click', 'sub_callback_submit_click',
                'sub_submit_success', 'sub_car_request_submit_click'
            ]
        df[target_column] = df['event_action'].isin(target_actions).astype(int)
        return df

    def drop_columns(df, columns=None):
        if columns is None:
            columns = ['event_value', 'hit_time', 'hit_type']
        df = df.drop(columns=columns, errors='ignore')  # errors='ignore' чтобы не падало если колонки нет
        return df

    df_clean = df.copy()
    df_clean = create_target(df_clean)
    df_clean = drop_columns(df_clean)
    return df_clean


# -----------------------------
# 1. Функция для обработки категориальных колонок
# -----------------------------

# -----------------------------
# 2. Применяем к df_hits_clean
# -----------------------------
def clean_hits_categoricals(df):
    def fillna_and_keep_top(df, column, top_n=20):
        """
        Заполняет NaN -> 'other', оставляет топ-N значений, остальные заменяет на 'other'.
        """
        df[column] = df[column].fillna('other')
        top_values = df[column].value_counts().index[:top_n]
        df[column] = df[column].where(df[column].isin(top_values), 'other')
        return df

    df_clean = df.copy()

    df_clean = fillna_and_keep_top(df_clean, 'hit_referer', top_n=20)
    df_clean = fillna_and_keep_top(df_clean, 'event_label', top_n=20)

    return df_clean

# -----------------------------
# 1. Функция для расчета границ выбросов
# -----------------------------

# -----------------------------
# 2. Функция для обрезки выбросов
# -----------------------------
def clip_outliers(df, column, factor=1.5):
    def calculate_outliers(data, factor=1.5):
        """
        Рассчитывает границы выбросов по IQR.
        Возвращает кортеж: (lower_bound, upper_bound)
        """
        q25 = data.quantile(0.25)
        q75 = data.quantile(0.75)
        iqr = q75 - q25
        lower = q25 - factor * iqr
        upper = q75 + factor * iqr
        return lower, upper

    """
    Обрезает значения столбца по верхней и нижней границе.
    """
    lower, upper = calculate_outliers(df[column], factor=factor)
    df[column] = df[column].clip(lower=lower, upper=upper)
    return df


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
        target=('target', 'max')
    ).reset_index()
    return df_agg

def add_ratio_features(df):
    """
    Добавляет признаки-доли:
    - pages_ratio = уникальные страницы / общее число действий
    """
    df['pages_ratio'] = df['unique_pages'] / df['hit_number_count']
    return df

def fill_missing_numeric(df, numeric_cols):
    """
    Заменяет NaN в числовых признаках на 0
    """
    df[numeric_cols] = df[numeric_cols].fillna(0)
    return df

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
        target=('target', 'max')
    ).reset_index()
    return df_agg


def add_user_avg_features(df):
    """
    Добавляет средние признаки активности пользователя:
    - avg_sessions_per_day
    - avg_hits_per_session
    - avg_unique_events_per_hit
    - avg_events_per_session
    """
    df = df.copy()

    df['avg_sessions_per_day'] = df['session_count'] / df['days_active'].replace(0, 1)
    df['avg_hits_per_session'] = df['hit_number_sum'] / df['session_count'].replace(0, 1)
    df['avg_unique_events_per_hit'] = df['unique_events'] / df['hit_number_sum'].replace(0, 1)
    df['avg_events_per_session'] = df['unique_events'] / df['session_count'].replace(0, 1)

    return df


# -----------------------------
# 2. Приведение числовых признаков и таргета к целочисленному типу
# -----------------------------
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
    df['target'] = df['target'].astype(int)

    return df

def main():
    print('Sberbank car Prediction Pipeline')

    df_sessions = pd.read_pickle('data/ga_sessions.pkl')
    df_sessions_clean = clean_sessions(df_sessions)
    df_sessions_clean = clip_outliers(df_sessions_clean, 'visit_number')
    df_sessions_feature = add_traffic_type(df_sessions_clean)
    df_sessions_feature = add_advertisement_type(df_sessions_feature)
    print('succes ga_sessions.pkl')


    df_hits = pd.read_pickle('data/ga_hits.pkl')
    df_hits_clean = clean_hits(df_hits)
    df_hits_clean = clean_hits_categoricals(df_hits_clean)
    df_hits_clean = clip_outliers(df_hits_clean, 'hit_number')
    df_hits_agg = aggregate_hits(df_hits_clean)
    df_hits_agg = add_ratio_features(df_hits_agg)
    print('succes ga_hits.pkl')

    df_full = df_sessions_feature.merge(
        df_hits_agg,
        on='session_id',
        how='left'  # сохраняем все сессии, даже если у них нет hits
    )
    print('succes merge')

    numeric_cols = [
        'session_date', 'hit_number_count', 'unique_event_label', 'unique_pages',
        'unique_events', 'target', 'pages_ratio'
    ]

    df_full = fill_missing_numeric(df_full, numeric_cols)
    df_full_agg = aggregate_user_features(df_full)
    df_full_agg = add_user_avg_features(df_full_agg)
    df_full_agg = convert_types(df_full_agg)

    y = df_full_agg['target']
    X = df_full_agg.drop(['target','client_id'], axis=1)

    models = (
        LogisticRegression(C=1,
        class_weight='balanced',
        penalty='l1',
        solver='liblinear',
        max_iter=1000,
        random_state=42),
        RandomForestClassifier(n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1),
        MLPClassifier(random_state=42, max_iter=500)
    )

    best_score = 0.0
    best_pipe = None

    for model in models:
        pipe = Pipeline([
            ('preprocessor', ColumnTransformer([
                    ('num', Pipeline([
                        ('imputer', SimpleImputer(strategy='median')),
                        ('scaler', StandardScaler())
                    ]), make_column_selector(dtype_include=['int64', 'float64'])),

                    ('cat', Pipeline([
                        ('imputer', SimpleImputer(strategy='most_frequent')),
                        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
                    ]), make_column_selector(dtype_include=['object']))
            ])),
            ('classifier', model)
        ])

        score = cross_val_score(pipe, X, y, cv=4, scoring='average_precision')
        print(
            f'model: {type(model).__name__}, '
            f'average_precision_mean: {score.mean():.4f}, '
            f'average_precision_std: {score.std():.4f}'
        )

        if score.mean() > best_score:
            best_score = score.mean()
            best_pipe = pipe

    best_pipe.fit(X, y)
    print(f'best model: {type(best_pipe.named_steps["classifier"]).__name__}, average_precision: {best_score:.4f}')
    with open('cars_pipe.pkl', 'wb') as file:
        dill.dump({
        'model': best_pipe,
        'metadata': {
            'name': 'Sberbank car prediction pipeline',
            'author': 'Elizaveta Belyankina',
            'version': 1,
            'date': datetime.datetime.now(),
            'type': type(best_pipe.named_steps["classifier"]).__name__,
            'average_precision': best_score
        }

    }, file)



# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

