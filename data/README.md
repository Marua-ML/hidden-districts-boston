# Данные

Все данные открытые. Собирает их `notebooks/00_data.ipynb`: скачивает сырьё в `data/raw/` и строит готовые таблицы в `data/`. Ноутбуки 01–04 читают только готовые таблицы, поэтому шаг 00 можно не запускать.

## Источники

| что | откуда | период / версия | скачано |
|---|---|---|---|
| поездки Bluebikes (Бостон) | `https://s3.amazonaws.com/hubway-data/YYYYMM-bluebikes-tripdata.zip` | 2022-01 … 2026-11, 59 файлов | 2026-12-11 |
| границы census tracts | Census Reporter API, `geo/show/tiger2024`, округа Suffolk, Middlesex, Norfolk, Essex (MA) | TIGER 2024 | 2026-12-11 |
| доход, население, студенты | Census Reporter API, `data/show/acs2024_5yr`, таблицы B19013, B01003, B14001 | ACS 5-year 2020–2024 | 2026-12-11 |
| транспорт | MBTA GTFS, `https://cdn.mbta.com/MBTA_GTFS.zip` | версия на дату скачивания | 2026-12-11 |
| погода по дням | Open-Meteo Archive API, точка 42.36, −71.06 | 2022-01-01 … 2026-11-30 | 2026-12-11 |

Лицензии: Bluebikes отдаёт данные по [Bluebikes Data License](https://bluebikes.com/data-license-agreement); ACS и TIGER — данные Бюро переписи США (public domain); MBTA GTFS — MBTA Developers License Agreement; Open-Meteo — CC BY 4.0.

## `data/raw/` — сырьё

- В git лежат мелкие файлы (~2 МБ): `tracts_geo.json`, `acs2024_5yr_B14001_*.json` (4 округа), `weather_boston.json`. По ним можно проверить каждый доход и каждую границу зоны.
- Поездки (986 МБ, самый большой файл 133 МБ) и `MBTA_GTFS.zip` (37 МБ) в git не помещаются (лимит GitHub — 100 МБ на файл). `00_data` скачивает их сам. Их md5 и размеры записаны в `raw/checksums.md5`: так видно, совпадает ли скачанное с нашей версией. GTFS MBTA обновляет постоянно, поэтому нужные Stage 4 линии маршрутов сохранены отдельно в `mbta_shapes.csv`.

## Готовые таблицы

**`tract_hour.parquet`** — спрос по зоне и часу (5.37 млн строк). Строк с нулём нет: нули и пропуски восстанавливает загрузчик `load_matrix` в ноутбуках.

| колонка | смысл |
|---|---|
| `tract` | GEOID census tract, например `14000US25025000101` |
| `hour` | начало часа, время Бостона (America/New_York) |
| `dep` | поездок начато в зоне за час |
| `dep_casual` | из них разовых пользователей (не по подписке) |
| `arr` | поездок закончено в зоне за час |

**`tracts.csv`** — 278 зон, где была хотя бы одна станция.

| колонка | смысл |
|---|---|
| `geoid`, `name` | код и название tract |
| `income`, `income_moe` | медианный доход домохозяйства, $ (B19013), и его погрешность MOE 90% |
| `income_topcoded` | доход на верхней границе шкалы ACS ($250 001 = «250k+») |
| `income_rel_moe` | MOE / доход |
| `population` | население (B01003) |
| `student_share` | доля студентов колледжа и аспирантов среди жителей 3+ лет (B14001) |
| `area_km2` | площадь суши, км² |
| `lat`, `lng` | центр зоны |
| `n_rapid`, `n_rail`, `n_bus_stops` | станций метро/трамвая, электричек и автобусных остановок внутри зоны (MBTA GTFS) |
| `dist_rapid_km` | расстояние от центра зоны до ближайшей станции метро, км |
| `dist_downtown_km` | расстояние до Downtown Crossing, км |

**`stations.csv`** — 639 физических станций. В апреле 2023 Bluebikes сменил id станций, поэтому станция определяется по координатам: старый и новый id ближе 60 м друг к другу = одна станция. Колонки: `pid` (наш id), `name`, `lat`, `lng`, `tract`, `first_month` и `last_month` (месяцы первой и последней поездки).

**`station_month.csv`** — поездок со станции за месяц: `pid`, `month`, `trips`. По этой таблице видно, когда зона «активна»: пока в ней нет станций, спрос в ней не ноль, а пропуск.

**`weather_daily.csv`** — `date`, `temperature_2m_max`, `temperature_2m_min` (°C), `precipitation_sum` (мм), `snowfall_sum` (см), `wind_speed_10m_max` (км/ч).

**`mbta_shapes.csv`** — две линии из GTFS для Stage 4: автобус 28 по Blue Hill Avenue (`280218`) и Orange Line (`903_0029`). Колонки: `shape_id`, `shape_pt_sequence`, `shape_pt_lat`, `shape_pt_lon`.

**`tracts.geojson`** — границы этих 278 зон для карт.

**`quality_log.csv`** — по каждому файлу поездок:

| колонка | смысл |
|---|---|
| `rows` | строк в исходном файле |
| `utc_fixed` | время в файле было в UTC и переведено во время Бостона (январь–август 2022) |
| `no_station` | поездок без станции начала или конца (выброшены) |
| `short_or_long` | поездок короче 1 минуты или длиннее суток (выброшены) |
| `kept` | осталось поездок |
| `start_outside_tracts`, `end_outside_tracts` | станция вне наших округов |

## Кто что читает

```
00_data      сырьё  →  data/*
01_clusters  data/*  →  results/zone_types.csv, zone_profiles.csv, stage1.json, models/zone_type_v1.joblib
02_generative  data/*, results/zone_types.csv  →  results/stage2.json, models/cgan_v1.pt
03_bias      data/*  →  results/stage3.json
04_drift     data/*, models/zone_type_v1.joblib, results/stage1.json  →  results/stage4.json
api/         models/zone_type_v1.joblib
```
