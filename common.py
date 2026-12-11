# Общие загрузчики для ноутбуков: плотная сетка час x зона и календарь редких дней.
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

DATA = Path(__file__).parent / 'data'
SEED = 7
SEEDS = [7, 11, 23, 42, 101]  # 5 запусков для mean ± std


def load_tracts():
    return pd.read_csv(DATA / 'tracts.csv', dtype={'geoid': str}).set_index('geoid')


def load_matrix(col='dep'):
    """Матрица час x tract. 0 = станции были, поездок не было. NaN = в зоне ещё (или уже) нет станций."""
    th = pd.read_parquet(DATA / 'tract_hour.parquet')
    hours = pd.date_range('2022-01-01', '2026-11-30 23:00', freq='h')
    mat = th.pivot(index='hour', columns='tract', values=col).reindex(hours).fillna(0).astype('float32')

    # зона активна в месяце, если хоть одна её станция сделала поездку в этом месяце
    st = pd.read_csv(DATA / 'stations.csv', dtype={'tract': str})
    sm = pd.read_csv(DATA / 'station_month.csv').merge(st[['pid', 'tract']], on='pid')
    active = sm.groupby(['tract', 'month']).size().unstack(0).notna()
    month_of_hour = hours.to_period('M').astype(str)
    mask = active.reindex(index=month_of_hour, columns=mat.columns).fillna(False).to_numpy()
    mat = mat.where(mask)

    # весной час 2:00 не существует (переход на летнее время), там ноль из-за шкалы, а не из-за спроса
    spring = [d for d in pd.date_range('2022-03-01', '2026-03-31', freq='D')
              if d.month == 3 and d.weekday() == 6 and 8 <= d.day <= 14]
    holes = [d + pd.Timedelta(hours=2) for d in spring]
    mat.loc[holes] = np.nan
    mat = mat.interpolate(limit=1, limit_area='inside')
    return mat


def calendar():
    """Тип каждого дня: обычный будний/выходной + редкие дни (праздник, метель, марафон, 4 июля)."""
    days = pd.date_range('2022-01-01', '2026-11-30', freq='D')
    w = pd.read_csv(DATA / 'weather_daily.csv', parse_dates=['date']).set_index('date').reindex(days)
    hol = USFederalHolidayCalendar().holidays(days[0], days[-1])
    # Patriots' Day = третий понедельник апреля, в этот день Бостонский марафон
    patriots = [d for d in days if d.month == 4 and d.weekday() == 0 and 15 <= d.day <= 21]
    cal = pd.DataFrame(index=days)
    cal['weekend'] = days.weekday >= 5
    cal['holiday'] = days.isin(hol)
    cal['marathon'] = days.isin(patriots)
    cal['snow'] = w['snowfall_sum'].fillna(0) >= 10  # см за день
    cal['temp_max'] = w['temperature_2m_max']
    cal['precip'] = w['precipitation_sum']
    cal['snowfall'] = w['snowfall_sum']
    cal['day_type'] = np.select(
        [cal['snow'], cal['marathon'], cal['holiday'], cal['weekend']],
        ['snow', 'marathon', 'holiday', 'weekend'], 'weekday')
    return cal
