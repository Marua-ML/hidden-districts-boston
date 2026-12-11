# Сборка данных для проекта: поездки Bluebikes -> спрос по census tract и часу + доход по tract (ACS).
# Запуск: python prepare_data.py   (скачает всё сам в data/raw, ~1.2 ГБ, в git не идёт)
# Результат в data/: tract_hour.parquet, tracts.csv, tracts.geojson, stations.csv, quality_log.csv

import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen, urlretrieve

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape
from shapely.strtree import STRtree

DATA = Path(__file__).parent / 'data'
RAW = DATA / 'raw'
RAW.mkdir(parents=True, exist_ok=True)

MONTHS = pd.period_range('2022-01', '2026-11', freq='M')
BUCKET = 'https://s3.amazonaws.com/hubway-data/'
# округа, по которым ходит Bluebikes: Suffolk (Бостон), Middlesex (Кембридж, Сомервилл), Norfolk (Бруклайн), Essex (Салем)
COUNTIES = ['05000US25025', '05000US25017', '05000US25021', '05000US25009']
CR = 'https://api.censusreporter.org/1.0'
ACS = 'acs2024_5yr'  # ACS 2020-2024, фиксирую выпуск


def cached(url, path):
    if not path.exists():
        print('скачиваю', url)
        # census reporter отвечает 403 на питоновский user-agent по умолчанию
        path.write_bytes(urlopen(Request(url, headers={'User-Agent': 'rk2-ml-course-project'}), timeout=300).read())
    return path


def load_tracts():
    geo_ids = ','.join('140|' + c for c in COUNTIES)
    geo = json.loads(cached(f'{CR}/geo/show/tiger2024?geo_ids={geo_ids}', RAW / 'tracts_geo.json').read_text())
    # доход (B19013) и население (B01003) по каждому tract, вместе с погрешностью (MOE 90%)
    rows = []
    for c in COUNTIES:
        d = json.loads(cached(f'{CR}/data/show/{ACS}?table_ids=B19013,B01003,B14001&geo_ids=140|{c}',
                              RAW / f'{ACS}_B14001_{c}.json').read_text())
        for gid, t in d['data'].items():
            rows.append({'geoid': gid,
                         'income': t['B19013']['estimate']['B19013001'],
                         'income_moe': t['B19013']['error']['B19013001'],
                         'population': t['B01003']['estimate']['B01003001'],
                         # доля студентов колледжа и аспирантов: у них низкий измеренный доход, но это не бедность
                         'students': (t['B14001']['estimate']['B14001008'] or 0) + (t['B14001']['estimate']['B14001009'] or 0),
                         'pop3plus': t['B14001']['estimate']['B14001001']})
    acs = pd.DataFrame(rows)
    # правило для дохода: нет оценки -> tract без дохода (в анализ bias не идёт);
    # 250001 = верхняя граница шкалы ACS ("250k+"), помечаю отдельно; MOE пригодится для проверки устойчивости
    acs['income'] = pd.to_numeric(acs['income'])
    acs['income_moe'] = pd.to_numeric(acs['income_moe'])
    acs['student_share'] = acs['students'] / acs['pop3plus'].where(acs['pop3plus'] > 0)
    acs = acs.drop(columns=['students', 'pop3plus'])
    acs['income_topcoded'] = acs['income'] >= 250001
    acs['income_rel_moe'] = acs['income_moe'] / acs['income']
    shapes = {f['properties']['geoid']: shape(f['geometry']) for f in geo['features']}
    names = {f['properties']['geoid']: f['properties']['name'] for f in geo['features']}
    aland = {f['properties']['geoid']: float(f['properties']['aland']) for f in geo['features']}
    return geo, shapes, names, aland, acs


def read_month(m):
    stem = f'{m.strftime("%Y%m")}-bluebikes-tripdata'
    # у bluebikes файлы названы по-разному: .zip, .csv.zip или просто .csv
    for name in [stem + '.zip', stem + '.csv.zip', stem + '.csv']:
        path = RAW / name
        if not path.exists():
            try:
                urlretrieve(BUCKET + name, path)
            except Exception:
                path.unlink(missing_ok=True)
                continue
        if name.endswith('.zip'):
            with zipfile.ZipFile(path) as z:
                inner = [n for n in z.namelist() if n.endswith('.csv') and not n.startswith('__MACOSX')][0]
                df = pd.read_csv(io.BytesIO(z.read(inner)), low_memory=False)
        else:
            df = pd.read_csv(path, low_memory=False)
        return name, df
    raise FileNotFoundError(stem)


def normalize(df):
    # до апреля 2023 старая схема (tripduration, starttime, usertype), потом схема Lyft как у других городов
    if 'starttime' in df.columns:
        out = pd.DataFrame({
            'start': pd.to_datetime(df['starttime']), 'end': pd.to_datetime(df['stoptime']),
            's_id': 'o' + df['start station id'].astype(str), 'e_id': 'o' + df['end station id'].astype(str),
            's_name': df['start station name'],
            's_lat': df['start station latitude'], 's_lng': df['start station longitude'],
            'e_lat': df['end station latitude'], 'e_lng': df['end station longitude'],
            'casual': df['usertype'].eq('Customer')})
    else:
        out = pd.DataFrame({
            'start': pd.to_datetime(df['started_at'], format='mixed'),
            'end': pd.to_datetime(df['ended_at'], format='mixed'),
            's_id': 'n' + df['start_station_id'].astype(str), 'e_id': 'n' + df['end_station_id'].astype(str),
            's_name': df['start_station_name'],
            's_lat': df['start_lat'], 's_lng': df['start_lng'], 'e_lat': df['end_lat'], 'e_lng': df['end_lng'],
            'casual': df['member_casual'].eq('casual')})
        out.loc[df['start_station_id'].isna(), 's_id'] = np.nan
        out.loc[df['end_station_id'].isna(), 'e_id'] = np.nan
    return out


def km(lat1, lng1, lat2, lng2):
    # на масштабе города хватает плоского приближения
    return np.hypot((lat1 - lat2) * 111.32, (lng1 - lng2) * 82.0)


def transit_features(tracts, shapes):
    # инфраструктура общественного транспорта из MBTA GTFS: метро, электрички, автобусные остановки
    z = zipfile.ZipFile(cached('https://cdn.mbta.com/MBTA_GTFS.zip', RAW / 'MBTA_GTFS.zip'))
    stops = pd.read_csv(z.open('stops.txt'), low_memory=False)
    platforms = stops[stops['location_type'] == 0]
    rapid = platforms[platforms['vehicle_type'].isin([0, 1])]  # light rail + subway
    rapid = rapid.groupby(rapid['parent_station'].fillna(rapid['stop_id']))[['stop_lat', 'stop_lon']].mean()
    rail = platforms[platforms['vehicle_type'] == 2]
    rail = rail.groupby(rail['parent_station'].fillna(rail['stop_id']))[['stop_lat', 'stop_lon']].mean()
    bus = platforms[platforms['vehicle_type'] == 3][['stop_lat', 'stop_lon']]

    def count_in(points, gid):
        poly = shapes[gid]
        return sum(poly.contains(Point(x, y)) for y, x in points[['stop_lat', 'stop_lon']].values)

    rows = []
    for _, t in tracts.iterrows():
        rows.append({'geoid': t['geoid'],
                     'n_rapid': count_in(rapid, t['geoid']),
                     'n_rail': count_in(rail, t['geoid']),
                     'n_bus_stops': count_in(bus, t['geoid']),
                     'dist_rapid_km': km(t['lat'], t['lng'], rapid['stop_lat'], rapid['stop_lon']).min(),
                     'dist_downtown_km': km(t['lat'], t['lng'], 42.3555, -71.0603)})  # Downtown Crossing
    return pd.DataFrame(rows)


def weather():
    url = ('https://archive-api.open-meteo.com/v1/archive?latitude=42.36&longitude=-71.06'
           '&start_date=2022-01-01&end_date=2026-11-30&timezone=America%2FNew_York'
           '&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,snowfall_sum,wind_speed_10m_max')
    d = json.loads(cached(url, RAW / 'weather_boston.json').read_text())['daily']
    return pd.DataFrame(d).rename(columns={'time': 'date'})


def main():
    geo, shapes, names, aland, acs = load_tracts()
    gids = list(shapes)
    tree = STRtree([shapes[g] for g in gids])

    def tract_of(lng, lat):
        p = Point(lng, lat)
        for i in tree.query(p):
            if shapes[gids[i]].contains(p):
                return gids[i]
        return None

    # в апреле 2023 bluebikes сменил id станций (178 -> A32011), поэтому одну и ту же
    # физическую станцию узнаю по координатам: всё, что ближе 60 м к известной, это она же
    phys, key2pid, parts, quality, activity = [], {}, [], [], []

    def resolve(key, lat, lng, name):
        if key in key2pid:
            return
        if phys:
            lats = np.array([q['lat'] for q in phys]); lngs = np.array([q['lng'] for q in phys])
            d = km(lat, lng, lats, lngs)
            if d.min() < 0.06:
                key2pid[key] = phys[int(d.argmin())]['pid']
                return
        pid = len(phys)
        phys.append({'pid': pid, 'name': name, 'lat': lat, 'lng': lng, 'tract': tract_of(lng, lat)})
        key2pid[key] = pid

    for m in MONTHS:
        name, df = read_month(m)
        n0 = len(df)
        t = normalize(df)
        # в части файлов 2022 года время записано в UTC, а не по Бостону: вечерний пик будней уезжает на 21–22 ч.
        # Проверяю каждый файл: если пик выездов будней позже 20 ч, перевожу время в America/New_York
        wd = t['start'].dt.dayofweek < 5
        pm_peak = t.loc[wd, 'start'].dt.hour.value_counts().reindex(range(13, 24), fill_value=0).idxmax()
        utc = pm_peak >= 20
        if utc:
            for col in ['start', 'end']:
                t[col] = t[col].dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
        dur = (t['end'] - t['start']).dt.total_seconds()
        no_station = t['s_id'].isna() | t['e_id'].isna()
        bad = (dur < 60) | (dur > 24 * 3600)
        t = t[~bad & ~no_station]

        # координаты станции = медиана по её поездкам за месяц
        for side in ['s', 'e']:
            g = t.groupby(f'{side}_id').agg(lat=(f'{side}_lat', 'median'), lng=(f'{side}_lng', 'median'))
            for key, r in g.iterrows():
                resolve(key, r['lat'], r['lng'], key)
        for key, nm in t.groupby('s_id')['s_name'].first().items():
            if phys[key2pid[key]]['name'] == key:
                phys[key2pid[key]]['name'] = nm

        tract_of_pid = {q['pid']: q['tract'] for q in phys}
        t = t.assign(s_pid=t['s_id'].map(key2pid), e_pid=t['e_id'].map(key2pid))
        t = t.assign(s_tract=t['s_pid'].map(tract_of_pid), e_tract=t['e_pid'].map(tract_of_pid))
        act = t.groupby('s_pid').size()
        activity.append(pd.DataFrame({'pid': act.index, 'month': str(m), 'trips': act.values}))

        dep = (t.dropna(subset=['s_tract'])
               .groupby(['s_tract', t['start'].dt.floor('h')])
               .agg(dep=('casual', 'size'), dep_casual=('casual', 'sum')))
        dep.index.names = ['tract', 'hour']
        arr = t.dropna(subset=['e_tract']).groupby(['e_tract', t['end'].dt.floor('h')]).size().rename('arr')
        arr.index.names = ['tract', 'hour']
        parts.append(dep.join(arr, how='outer').fillna(0).astype('int32').reset_index())

        quality.append({'file': name, 'rows': n0, 'utc_fixed': bool(utc), 'no_station': int(no_station.sum()),
                        'short_or_long': int((bad & ~no_station).sum()), 'kept': len(t),
                        'start_outside_tracts': int(t['s_tract'].isna().sum()),
                        'end_outside_tracts': int(t['e_tract'].isna().sum())})
        print(quality[-1], 'physical stations:', len(phys))

    # поездка, начатая в конце месяца, может закончиться в следующем: groupby складывает такие куски
    th = pd.concat(parts).groupby(['tract', 'hour'], as_index=False).sum()
    th.to_parquet(DATA / 'tract_hour.parquet', index=False)

    st = pd.DataFrame(phys)
    act = pd.concat(activity)
    st = st.merge(act.groupby('pid')['month'].agg(first_month='min', last_month='max'), on='pid')
    st.to_csv(DATA / 'stations.csv', index=False)
    act.to_csv(DATA / 'station_month.csv', index=False)
    pd.DataFrame(quality).to_csv(DATA / 'quality_log.csv', index=False)

    used = sorted(th['tract'].unique())
    tracts = acs[acs['geoid'].isin(used)].copy()
    tracts['name'] = tracts['geoid'].map(names)
    tracts['area_km2'] = tracts['geoid'].map(aland) / 1e6
    c = [shapes[g].centroid for g in tracts['geoid']]
    tracts['lat'], tracts['lng'] = [p.y for p in c], [p.x for p in c]
    tracts = tracts.merge(transit_features(tracts, shapes), on='geoid')
    tracts.to_csv(DATA / 'tracts.csv', index=False)
    weather().to_csv(DATA / 'weather_daily.csv', index=False)
    geo['features'] = [f for f in geo['features'] if f['properties']['geoid'] in set(used)]
    (DATA / 'tracts.geojson').write_text(json.dumps(geo))
    print('tracts:', len(used), 'stations:', len(st), 'rows:', len(th))


if __name__ == '__main__':
    main()
