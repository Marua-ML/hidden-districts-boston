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
        d = json.loads(cached(f'{CR}/data/show/latest?table_ids=B19013,B01003&geo_ids=140|{c}',
                              RAW / f'acs_{c}.json').read_text())
        for gid, t in d['data'].items():
            rows.append({'geoid': gid,
                         'income': t['B19013']['estimate']['B19013001'],
                         'income_moe': t['B19013']['error']['B19013001'],
                         'population': t['B01003']['estimate']['B01003001']})
    acs = pd.DataFrame(rows)
    shapes = {f['properties']['geoid']: shape(f['geometry']) for f in geo['features']}
    names = {f['properties']['geoid']: f['properties']['name'] for f in geo['features']}
    return geo, shapes, names, acs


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


def main():
    geo, shapes, names, acs = load_tracts()
    gids = list(shapes)
    tree = STRtree([shapes[g] for g in gids])

    def tract_of(lng, lat):
        p = Point(lng, lat)
        for i in tree.query(p):
            if shapes[gids[i]].contains(p):
                return gids[i]
        return None

    station_tract, station_rows, parts, quality = {}, [], [], []
    for m in MONTHS:
        name, df = read_month(m)
        n0 = len(df)
        t = normalize(df)
        dur = (t['end'] - t['start']).dt.total_seconds()
        no_station = t['s_id'].isna() | t['e_id'].isna()
        bad = (dur < 60) | (dur > 24 * 3600)
        t = t[~bad & ~no_station]

        # координаты станции = медиана по её поездкам за месяц, станцию кладу в tract один раз
        for key, g in t.groupby('s_id'):
            if key not in station_tract:
                lat, lng = g['s_lat'].median(), g['s_lng'].median()
                station_tract[key] = tract_of(lng, lat)
                station_rows.append({'station': key, 'name': g['s_name'].iloc[0], 'lat': lat, 'lng': lng,
                                     'tract': station_tract[key], 'first_month': str(m)})
        for key, g in t.groupby('e_id'):
            if key not in station_tract:
                station_tract[key] = tract_of(g['e_lng'].median(), g['e_lat'].median())

        t = t.assign(s_tract=t['s_id'].map(station_tract), e_tract=t['e_id'].map(station_tract))
        dep = (t.dropna(subset=['s_tract'])
               .groupby(['s_tract', t['start'].dt.floor('h')])
               .agg(dep=('casual', 'size'), dep_casual=('casual', 'sum')))
        dep.index.names = ['tract', 'hour']
        arr = t.dropna(subset=['e_tract']).groupby(['e_tract', t['end'].dt.floor('h')]).size().rename('arr')
        arr.index.names = ['tract', 'hour']
        parts.append(dep.join(arr, how='outer').fillna(0).astype('int32').reset_index())

        quality.append({'file': name, 'rows': n0, 'no_station': int(no_station.sum()),
                        'short_or_long': int((bad & ~no_station).sum()), 'kept': len(t),
                        'outside_tracts': int(t['s_tract'].isna().sum())})
        print(quality[-1])

    th = pd.concat(parts).groupby(['tract', 'hour'], as_index=False).sum()
    # поездка, начатая в конце месяца, может закончиться в следующем: arr уже сложились groupby
    th.to_parquet(DATA / 'tract_hour.parquet', index=False)

    st = pd.DataFrame(station_rows)
    st.to_csv(DATA / 'stations.csv', index=False)
    pd.DataFrame(quality).to_csv(DATA / 'quality_log.csv', index=False)

    used = sorted(th['tract'].unique())
    tracts = acs[acs['geoid'].isin(used)].copy()
    tracts['name'] = tracts['geoid'].map(names)
    tracts['area_km2'] = [shapes[g].area * 111.32 * 82.0 for g in tracts['geoid']]  # грубо: градусы -> км на 42° с.ш.
    c = [shapes[g].centroid for g in tracts['geoid']]
    tracts['lat'], tracts['lng'] = [p.y for p in c], [p.x for p in c]
    tracts.to_csv(DATA / 'tracts.csv', index=False)
    geo['features'] = [f for f in geo['features'] if f['properties']['geoid'] in set(used)]
    (DATA / 'tracts.geojson').write_text(json.dumps(geo))
    print('tracts:', len(used), 'stations:', len(st), 'rows:', len(th))


if __name__ == '__main__':
    main()
