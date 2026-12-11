"""Собирает отчёт report/report.html и report/report.pdf.

Все числа берутся из results/*.json (их пишет последняя ячейка каждого ноутбука),
счётчики зон и поездок из data/ и results/*.csv, рисунки из выходов ноутбуков.
Запуск из корня репозитория:  python report/build_report.py
"""
import base64
import json
import math
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'report'
FIG = OUT / 'figures'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'

S1, S2, S3, S4 = (json.loads((ROOT / f'results/stage{i}.json').read_text()) for i in range(1, 5))


# ---------- форматирование ----------
def n(x, d=2):
    """Число с запятой, как принято в русском тексте."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return '—'
    return f'{x:.{d}f}'.replace('.', ',').replace('-', '−')


def pm(pair_or_dict, d=3):
    if isinstance(pair_or_dict, dict):
        m, s = pair_or_dict['mean'], pair_or_dict['std']
    else:
        m, s = pair_or_dict
    return f'{n(m, d)} ± {n(s, d)}'


def pct(x, d=0):
    return n(100 * x, d) + '%'


def pval(p):
    if p < 0.001:
        return 'p < 0,001'
    return 'p < 0,005' if p < 0.005 else f'p = {n(p, 3)}'


def ci(dct, d=2):
    return f'{n(dct["медиана"], d)} [{n(dct["2.5%"], d)}; {n(dct["97.5%"], d)}]'


# ---------- счётчики из выводов ноутбуков ----------
def nb_text(nb):
    """Весь текстовый вывод ноутбука: счётчики беру оттуда, чтобы они совпадали с ноутбуком."""
    cells = json.loads((ROOT / 'notebooks' / nb).read_text())['cells']
    return ''.join(''.join(o.get('text', '')) for c in cells if c['cell_type'] == 'code' for o in c.get('outputs', []))


def nb_find(text, pattern):
    m = re.search(pattern, text)
    if m is None:
        raise ValueError(f'в выводе ноутбука нет строки: {pattern}')
    return m.groups()


_o1, _o3 = nb_text('01_clusters.ipynb'), nb_text('03_bias.ipynb')
# nb01: матрица с маской активности станций (NaN, где станций ещё нет), отсюда и поездки, и зоны
N_ZONES, N_TRIPS = nb_find(_o1, r'зон: (\d+) \| поездок: ([\d,]+)')
N_ZONES, N_TRIPS = int(N_ZONES), int(N_TRIPS.replace(',', ''))
N_KEPT, N_ACTIVE = map(int, nb_find(_o1, r'зон с ≥ 2500 поездок за год: (\d+) из (\d+)'))
N_NEW = int(nb_find(_o3, r'новых зон \(первая станция с июня 2024\): (\d+)')[0])
_src3 = ''.join(''.join(c['source']) for c in json.loads((ROOT / 'notebooks/03_bias.ipynb').read_text())['cells'])
N_MOE = int(nb_find(_src3, r"income_moe'\] / 1\.645\)\.fillna\(0\)\s+ratios = \[\]\s+for _ in range\((\d+)\)")[0])
zt = pd.read_csv(ROOT / 'results/zone_types.csv')
tracts = pd.read_csv(ROOT / 'data/tracts.csv').set_index('geoid')
assert len(zt) == N_KEPT, 'zone_types.csv и вывод nb01 разошлись'
zt = zt.join(tracts[['income', 'dist_downtown_km', 'student_share']], on='tract')
type_tab = zt.groupby('type').agg(zones=('tract', 'size'), income=('income', 'median'),
                                  dist=('dist_downtown_km', 'median'), students=('student_share', 'median'))
qlog = pd.read_csv(ROOT / 'data/quality_log.csv')
N_UTC = int(qlog['utc_fixed'].sum())
N_FILES = len(qlog)


# ---------- рисунки из выходов ноутбуков ----------
def nb_figure(nb, marker, name):
    """Берёт последнюю картинку из ячейки, исходник которой содержит marker. Нет ячейки — нет рисунка."""
    cells = json.loads((ROOT / 'notebooks' / nb).read_text())['cells']
    for c in cells:
        if c['cell_type'] == 'code' and marker in ''.join(c['source']):
            imgs = [o['data']['image/png'] for o in c.get('outputs', []) if 'image/png' in o.get('data', {})]
            if imgs:
                FIG.mkdir(exist_ok=True)
                path = FIG / f'{name}.png'
                path.write_bytes(base64.b64decode(imgs[-1]))
                return path
    return None


def fig_html(path, caption, width='100%'):
    if path is None:
        return ''
    return (f'<figure><img src="figures/{path.name}" style="width:{width}">'
            f'<figcaption>{caption}</figcaption></figure>')


F_CLUSTERS = nb_figure('01_clusters.ipynb', "gridspec_kw={'width_ratios': [1.2, 1]}", 'fig1_clusters')
F_LATENT = nb_figure('02_generative.ipynb', 'BETA = 0.5', 'fig2_latent')
F_GAP = nb_figure('03_bias.ipynb', 'naive_q = ', 'fig3_gap')

# ---------- Stage 1 ----------
k3 = S1['stage1_k3']
TB = S1['thesis_bal_acc']
infra, infra_nb = TB['инфраструктура'], TB['инфраструктура без станций проката']
people, both = TB['люди (доход, население, студенты)'], TB['всё вместе']
people_ns = TB['люди без доли студентов (доход, население)']
chance = TB['угадывание наугад']['mean']
acc_lo = min(v['mean'] for k, v in TB.items() if k != 'угадывание наугад')
acc_hi = max(v['mean'] for k, v in TB.items() if k != 'угадывание наугад')
wz = S1['work_zone_min_income']
olf = S4['orange_line_api_type_flips']
olf_ctrl = ', '.join(f'{olf[y][0]} из {olf[y][1]} в {y}' for y in sorted(olf) if y != '2022')
OLF_TXT = (f'{olf["2022"][0]} из {olf["2022"][1]} зон вдоль линии сменили тип по API против {olf_ctrl} '
           f'(Фишер {pval(S4["orange_line_api_flips_fisher_p"])})')
trap = S1['trap']
tc = S1['type_change']
ol = S1['orange_line_ratio_by_year']
sig = lambda p: p < 0.05  # noqa: E731

if not sig(infra_nb['p_permutation']) and sig(people['p_permutation']):
    VERDICT = ('В простой форме тезис на моих данных <b>не подтверждается</b>: «чистая» инфраструктура '
               'без плотности станций угадывает тип зоны не лучше случайного, а признаки людей — лучше')
    if not sig(people_ns['p_permutation']):
        VERDICT += (f'. Но без доли студентов признаки людей тоже не лучше случайного ({pm(people_ns)}, '
                    f'{pval(people_ns["p_permutation"])}): почти весь сигнал «людей» — доля студентов, '
                    'то есть землепользование (университеты)')
elif sig(infra_nb['p_permutation']) and not sig(people['p_permutation']):
    VERDICT = 'Тезис <b>подтверждается</b>: инфраструктура угадывает тип зоны, а признаки людей нет'
else:
    VERDICT = 'Данные <b>не различают</b> две гипотезы: обе группы признаков ведут себя похоже'

ari_gap = k3['ari_bootstrap'][0] - k3['null_ari_bootstrap'][0]
type_rows = ''.join(
    f'<tr><td>{t}</td><td>{int(r.zones)}</td><td>{n(r.income / 1000, 0)} тыс. $</td>'
    f'<td>{n(r.dist, 1)} км</td><td>{pct(r.students)}</td></tr>' for t, r in type_tab.iterrows())

# ---------- Stage 2 ----------
bs = S2['beta_sweep']
mmd = S2['mmd']
ts = S2['tstr']
trtr, tstr = ts['real → real (TRTR)'], ts['synthetic → real (TSTR)']
aug_key = [k for k in ts if k.startswith('real +')][0]
aug = ts[aug_key]
tb = S2['tstr_bootstrap_delta_roc_auc']
tb_tstr, tb_aug = tb['TSTR − TRTR'], tb['добавка синтетики − TRTR']


def dci(d):
    return f'{n(d["ΔROC-AUC"], 3)} [{n(d["CI 2.5%"], 3)}; {n(d["CI 97.5%"], 3)}]'


if tb_aug['CI 2.5%'] > 0:
    AUG_TXT = f'добавка синтетики <b>помогла</b>: ΔROC-AUC {dci(tb_aug)}'
elif tb_aug['CI 97.5%'] < 0:
    AUG_TXT = (f'добавка синтетики <b>не помогла, а немного ухудшила</b>: ROC-AUC {pm(aug["ROC-AUC"])} против '
               f'{pm(trtr["ROC-AUC"])} на одних реальных днях, ΔROC-AUC {dci(tb_aug)}')
else:
    AUG_TXT = (f'добавка синтетики <b>не помогла</b>: ΔROC-AUC {dci(tb_aug)}, интервал задевает 0')
dcr = S2['privacy_dcr']
MC_TXT = 'mode collapse нет' if S2['mode_coverage_gan'][0] >= 6 else 'часть режимов генератор не заполняет, это признак частичного mode collapse'
_g, _v, _r = S2['mmd']['cGAN'], S2['mmd']['VAE'], S2['mmd']['реальный train (ориентир)']
if _g['mean'] + _g['std'] < _v['mean'] - _v['std']:
    MMD_TXT = 'cGAN заметно ближе к реальным дням, чем VAE: он генерирует день под календарь и погоду, а VAE — «какой-то» день без условия.'
else:
    MMD_TXT = 'cGAN и VAE по MMD не различаются больше, чем на std.'
if _g['mean'] > _r['mean'] + _r['std']:
    MMD_TXT += ' Но до уровня настоящих дней прошлых лет cGAN не дотягивает: синтетика всё же отличима от реальности.'
else:
    MMD_TXT += ' cGAN на уровне настоящих дней прошлых лет.'
_d = ts['real → real (TRTR)']['ROC-AUC'][0] - ts['synthetic → real (TSTR)']['ROC-AUC'][0]
if tb_tstr['CI 97.5%'] < 0:
    TSTR_TXT = 'TSTR заметно ниже TRTR (интервал Δ целиком ниже нуля): синтетика переносится на реальность лишь частично'
elif _d < 0.08:
    TSTR_TXT = 'синтетика переносится на реальность, интервал Δ задевает 0'
else:
    TSTR_TXT = 'синтетика переносится на реальность плохо'
TSTR_TXT += (f' (ΔROC-AUC {dci(tb_tstr)}; здесь и дальше в скобках 95% bootstrap по дням test, '
             f'{tb["B"]} выборок, редких дней всего {tb["n_rare_test"]})')
_va = S2['mmd_vae_aggregated_posterior']
VAE_PH_TXT = (f'Плохой MMD VAE — не «дыра» в prior: если брать z из aggregated posterior, а не из N(0, 1), '
              f'MMD почти тот же ({pm(_va, 4)}). Скорее виноваты размытые декодированные дни и отсутствие условия.')
mmd_gan, mmd_vae, mmd_ref = mmd['cGAN'], mmd['VAE'], mmd['реальный train (ориентир)']
beta_rows = ''.join(f'<tr><td>{b}</td><td>{pm(v["test_recon_mse"])}</td><td>{pm(v["test_kl"])}</td></tr>'
                    for b, v in bs.items())

# ---------- Stage 3 ----------
MONTHS = ['январь', 'февраль', 'март', 'апрель', 'май', 'июнь', 'июль', 'август', 'сентябрь', 'октябрь', 'ноябрь', 'декабрь']


def period_ru(p):
    """'2024-12 – 2025-08' → 'декабрь 2024 – август 2025'."""
    a, b = [x.strip() for x in p.split('–')]
    return ' – '.join(f'{MONTHS[int(x[5:7]) - 1]} {x[:4]}' for x in (a, b))


gap = S3['gap_Q1_vs_Q5']
inter = S3['intersection']
mit, mit_sd, mval, mval_l2 = S3['mitigation'], S3['mitigation_test_std'], S3['mitigation_val'], S3['mitigation_val_l2']
mchoice, mdiag = S3['mitigation_choice'], S3['mitigation_collapse_diag']
# правило выбора веса задано заранее (mitigation_choice['rule']); повторяю его здесь как проверку
base_v = mval['1']
ok_w = [w for w in mval if mval[w]['WAPE всех зон'] <= base_v['WAPE всех зон'] + 0.01]
best_w = min(ok_w, key=lambda w: mval[w]['WAPE ratio Q1/Q5'])
assert int(best_w) == mchoice['weight'], 'вес в stage3.json не совпадает с правилом'
base, best = mit['1'], mit[best_w]
mit_gain = base['WAPE ratio Q1/Q5'] - best['WAPE ratio Q1/Q5']
ci_width = gap['WAPE ratio']['97.5%'] - gap['WAPE ratio']['2.5%']
N_ITER = max(mval['1']['итераций по seed'])  # полное число итераций бустинга
broke = [w for w in mval if any(i < N_ITER for i in mval[w]['итераций по seed'])]


def mv_row(w, v):
    it = v['итераций по seed']
    nb_broken = sum(i < N_ITER for i in it)
    t = mit.get(w)
    test = (f'<td>{n(t["WAPE ratio Q1/Q5"], 3)} ± {n(mit_sd[w]["WAPE ratio Q1/Q5"], 3)}</td>'
            f'<td>{n(t["bias Q1"], 3)}</td>') if t else '<td>—</td><td>—</td>'
    return (f'<tr><td>{w}{" (выбран)" if w == best_w else ""}</td><td>{pm((v["WAPE всех зон"], v["WAPE всех зон std"]))}</td>'
            f'<td>{n(v["WAPE ratio Q1/Q5"], 3)}</td><td>{nb_broken} из {len(it)}</td>{test}</tr>')


mit_rows = ''.join(mv_row(w, v) for w, v in mval.items())
d1, d6 = mdiag['вес 1, l2 = 0'], mdiag['вес 6, l2 = 0']
l2_6 = mval_l2['6']
_brk = ', '.join(f'{sum(i < N_ITER for i in mval[w]["итераций по seed"])} '
                 f'из {len(mval[w]["итераций по seed"])} seed при весе {w}' for w in broke)
COLLAPSE_TXT = (f'При весе ≥ {min(broke, key=float)} обучение обрывается ({_brk}): вес на тихие зоны снижает стартовый прогноз Poisson-бустинга '
                f'({n(d1["стартовый прогноз (взвеш. среднее y)"], 3)} → {n(d6["стартовый прогноз (взвеш. среднее y)"], 3)}), '
                f'первое дерево перелетает (прогноз до ~{n(d6["макс. прогноз после 1 дерева"] / 1000, 0)} тыс. поездок в час), '
                f'и early stopping замораживает модель на 10-й итерации; с <code>l2_regularization = 1</code> обрыва нет '
                f'(вес 6: WAPE {pm((l2_6["WAPE всех зон"], l2_6["WAPE всех зон std"]))}), но эту конфигурацию я показываю '
                'как диагностику и задним числом не выбираю.')
moe = S3['moe_sensitivity']
proxy_top = max(S3['proxy_single_auc'], key=S3['proxy_single_auc'].get)
# в ноутбуке строка по умолчанию названа «студенческие / нет дохода», но в ней только студенческие зоны:
# 6 зон без дохода попадают в «остальные» (группа не Q1–Q2 и не студенческая)
INTER_LABEL = {'студенческие / нет дохода': 'студенческие'}
inter_rows = ''.join(f'<tr><td>{INTER_LABEL.get(k, k)}</td><td>{n(v["WAPE"], 3)}</td><td>{int(v["zones"])}</td></tr>'
                     for k, v in inter.items())
pn, po = inter['бедные × новые'], inter['бедные × старые']
rn, ro = inter['остальные × новые'], inter['остальные × старые']
poor_old_worse = po['WAPE'] > ro['WAPE']
INTER_TXT = (f'Новизна и доход — <b>два отдельных источника ошибки</b>. Новые зоны (первая станция с июня 2024) '
             f'ошибаются сильнее всех ({n(pn["WAPE"], 3)} и {n(rn["WAPE"], 3)}), но разрыв по доходу ими не '
             f'объясняется: новых зон всего {N_NEW}, бедных среди них только {int(pn["zones"])}, ')
INTER_TXT += (f'а среди старых зон бедные всё равно хуже ({n(po["WAPE"], 3)} против {n(ro["WAPE"], 3)}). '
              if poor_old_worse else f'а среди старых зон бедные не хуже ({n(po["WAPE"], 3)} против {n(ro["WAPE"], 3)}). ')
INTER_TXT += ('Почему бедные старые зоны хуже, я не доказала. Гипотеза: в них меньше станций и поездок '
              '(это и есть главные proxy ниже), сигнал шумнее, относительная ошибка больше.')
gap_real = gap['WAPE ratio']['2.5%'] > 1

# ---------- Stage 4 ----------
bl = S4['bus_lane_sim']
flips = S4['api_type_flips']
olm = S4['orange_line_monitoring']
THR = S4.get('psi_threshold_calibrated')
cal_key = 'тревога_PSI_калибр'
bl_rows = ''.join(f'<tr><td>{pct(float(m))}</td><td>{n(v["PSI"], 3)} ± {n(v["PSI_std"], 3)}</td>'
                  f'<td>{pct(v["тревога_PSI"])}</td><td>{pct(v.get(cal_key, float("nan")))}</td>'
                  f'<td>{pct(v["тревога_KS"])}</td><td>{pct(v.get("тревога_KS_объём", float("nan")))}</td></tr>'
                  for m, v in bl.items())
other = S4.get('no_lane_other_years', {})
other_rows = ''.join(f'<tr><td>{int(y) - 1}→{y}, без полосы</td><td>{n(v["PSI"], 3)} ± {n(v["PSI_std"], 3)}</td>'
                     f'<td>—</td><td>{pct(v[cal_key])}</td><td>{pct(v["тревога_KS"])}</td>'
                     f'<td>{pct(v["тревога_KS_объём"])}</td></tr>' for y, v in other.items())
m_keys = sorted(bl, key=float)
m0, mmax = bl[m_keys[0]], bl[m_keys[-1]]
other_false = sum(v[cal_key] for v in other.values()) / max(len(other), 1)
BL_TXT = (f'PSI растёт с силой эффекта (с {n(m0["PSI"], 3)} при m = 0 до {n(mmax["PSI"], 3)} при '
          f'm = {pct(float(m_keys[-1]))}), но учебный порог 0,1 тревогу не дал ни разу '
          f'({pct(mmax["тревога_PSI"])} окон даже при m = {pct(float(m_keys[-1]))}): утро — лишь несколько часов из 24, '
          'и PSI по всем часам остаётся маленьким. ')
if THR is not None:
    ow_hit, ow_all = S4['other_years_windows_over_threshold']
    thr_o, alarm_o = S4['psi_threshold_other_years'], S4['bus_lane_alarm_other_years_threshold']
    BL_TXT += (f'Порог, откалиброванный по m = 0 (среднее + 3 std), равен {n(THR, 4)}: он ловит m = '
               f'{pct(float(m_keys[-1]))} в {pct(mmax[cal_key])} окон, а 0% ложных тревог при m = 0 получается '
               'по построению: порог подобран на тех же 5 окнах. Вне выборки он не переносится: на парах лет без '
               f'всякой полосы он превышен в {ow_hit} из {ow_all} окон (объём коридора год к году менялся до '
               f'×{n(max(v["объём"] for v in other.values()), 2)}). Порог, откалиброванный на этих других годах, '
               f'равен {n(thr_o, 3)} и ловит m = {pct(float(m_keys[-1]))} лишь в {pct(alarm_o[m_keys[-1]])} окон '
               f'({round(5 * alarm_o[m_keys[-1]])} из 5): обычная разница лет того же размера, что эффект полосы в 50%. ')
KS_TXT = (f'KS по часу выезда тревожит уже при m = 0 в {pct(m0["тревога_KS"])} окон: при тысячах поездок '
          'p-value ловит любую разницу, это тест «есть ли разница», а не «большая ли». KS по дневному объёму '
          f'(около 10 дней) не раздувается, но полосу не видит ({pct(mmax.get("тревога_KS_объём", float("nan")))} окон '
          f'при m = {pct(float(m_keys[-1]))}). Вывод: на этих данных полосу можно отличить от обычной разницы лет только '
          'при очень сильном эффекте; лучше сравнивать коридор с контрольными зонами того же года.')
fb = S4.get('api_type_flips_baseline', {})
FB_TXT = ('; без полосы год к году: ' + ', '.join(f'{k} — коридор {pct(v["коридор"])}, все зоны {pct(v["все зоны"])}'
                                                  for k, v in fb.items())) if fb else ''
f_keys = sorted(flips, key=float)
flips_txt = ', '.join(f'{pct(float(k))} → {pct(flips[k])}' for k in f_keys)
flips_noisy = flips[f_keys[0]] >= flips[f_keys[-1]] - 0.1
ol_years = sorted(olm)
ol_event, ol_ctrl = olm[ol_years[0]], [olm[y] for y in ol_years[1:]]
psi_ctrl_max = max(c['PSI профиля'] for c in ol_ctrl)
vol_ctrl_max = max(c['объём будни, ×'] for c in ol_ctrl)
ol_rows = ''.join(f'<tr><td>{y}</td><td>{n(v["PSI профиля"], 3)}</td><td>×{n(v["объём будни, ×"], 2)}</td>'
                  f'<td>{pval(v["KS p (дневной объём)"])}</td></tr>' for y, v in olm.items())

if ol_event['PSI профиля'] > 0.1 and ol_event['PSI профиля'] > 3 * psi_ctrl_max:
    OL_TXT = (f'В 2022 году изменились и форма дня (PSI {n(ol_event["PSI профиля"], 3)} против не больше '
              f'{n(psi_ctrl_max, 3)} в контрольные годы), и объём (×{n(ol_event["объём будни, ×"], 2)}).')
else:
    OL_TXT = (f'В 2022 году вырос объём будних выездов вдоль линии (19.08–18.09 к 18.07–18.08 того же года: '
              f'×{n(ol_event["объём будни, ×"], 2)} против не больше '
              f'×{n(vol_ctrl_max, 2)} в контрольные годы, +{pct(S4["orange_line_volume_excess_vs_control"])} сверх '
              f'их среднего, KS {pval(ol_event["KS p (дневной объём)"])}), а форма дня <i>по коридору в целом</i> '
              f'почти не изменилась (PSI {n(ol_event["PSI профиля"], 3)}). Но по отдельным зонам сдвиг есть: '
              f'{OLF_TXT}, почти всё — к «вечернему» профилю. Причину по этим данным назвать не могу: это может быть '
              'и закрытие, и что-то ещё в том же окне. Урок: PSI по сумме зон пропускает то, что видно по зонам, '
              'поэтому мониторю три вещи: объём, форму и долю зон, сменивших тип.')

# ---------- HTML ----------
CSS = """
@page { size: A4; margin: 16mm 17mm 15mm 17mm; }
body { font-family: 'Charter', 'Georgia', 'Times New Roman', serif; font-size: 10.2pt; line-height: 1.38;
       color: #111; margin: 0; }
h1 { font-size: 16pt; margin: 0 0 2pt 0; line-height: 1.2; }
.sub { font-size: 11pt; color: #333; margin-bottom: 4pt; }
.meta { font-size: 9pt; color: #555; margin-bottom: 8pt; border-bottom: 0.6pt solid #999; padding-bottom: 5pt; }
h2 { font-size: 12pt; margin: 10pt 0 3pt 0; border-bottom: 0.4pt solid #bbb; padding-bottom: 1pt; }
h3 { font-size: 10.4pt; margin: 6pt 0 2pt 0; }
p { margin: 0 0 4pt 0; text-align: justify; hyphens: auto; }
ul { margin: 0 0 4pt 0; padding-left: 15pt; } li { margin-bottom: 1.5pt; text-align: justify; }
table { border-collapse: collapse; font-size: 8.8pt; margin: 3pt 0 6pt 0; }
th, td { border-top: 0.4pt solid #999; border-bottom: 0.4pt solid #999; padding: 1.5pt 6pt; text-align: left; }
th { background: #f0f0f0; }
figure { margin: 4pt 0 6pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 8.6pt; color: #444; margin-top: 2pt; text-align: left; }
.box { border-left: 2.5pt solid #555; padding: 3pt 8pt; background: #f6f6f6; margin: 4pt 0 6pt 0; }
.newpage { break-before: page; }
.refs { margin: 0; padding-left: 14pt; } .refs li { font-size: 8.2pt; margin: 0; text-align: left; }
td + td, th + th { white-space: nowrap; }
code { font-size: 8.8pt; }
.two { display: flex; gap: 10pt; break-inside: avoid; } .two > div { flex: 1; } .two > div.wide { flex: 1.5; }
table { break-inside: avoid; } h2, h3 { break-after: avoid; }
"""

html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>The Hidden Districts — RK2 report</title>
<style>{CSS}</style></head><body>

<h1>The Hidden Districts: mobility types of Boston from Bluebikes data</h1>
<div class="sub">Скрытые районы: типы мобильности Бостона по данным велопроката</div>
<div class="meta">Machine Learning II, RK2, Project 1 (Urban Mobility) · Маруа Макпыр (Makpyr Marua) ·
Все числа в отчёте подставлены скриптом <code>report/build_report.py</code> из <code>results/stage*.json</code>
и воспроизводятся из репозитория.</div>

<h2>1. Задача и тезис</h2>
<p>Городские службы считают, что в городе есть несколько районов с разными транспортными привычками, но разметки
районов нет. Я хотела проверить, сколько «типов мобильности» видно в данных без учителя, и защитить тезис варианта:
<b>«Кластеры городского поведения отражают инфраструктуру, а не людей»</b>. Вместо Алматы я взяла Бостон:
у Алматы нет открытых данных поездок по зонам, а в Бостоне есть велопрокат Bluebikes с полной историей, доход по
census tracts и два реальных изменения инфраструктуры с датами: закрытие Orange Line в 2022 году и расширение сети
станций в бедные районы в 2023–2026. Кроме того, кейс этапа 5 (Street Bump) тоже бостонский, и вопрос «данные о
городе смещены в сторону богатых районов» я проверяю на том же городе.</p>
<p>Работа состоит из четырёх технических этапов: кластеры зон (Stage 1), генеративные модели дней (Stage 2),
смещение прогноза спроса по доходу (Stage 3) и сервис с мониторингом дрейфа (Stage 4). Где результат зависит от
случайности, даю среднее ± std по 5 seed. Интервалы справедливости (Stage 3) — bootstrap по <i>зонам</i>, а не по
часам, потому что часы одной зоны зависимы; интервалы Stage 2 — bootstrap по дням test.</p>

<h2>2. Данные</h2>
<p><b>Источники.</b> Поездки Bluebikes за январь 2022 – ноябрь 2026 ({N_FILES} месячных файлов,
{f'{N_TRIPS:,}'.replace(',', '&nbsp;')} начатых поездок после очистки, считая только месяцы, когда станции зоны работали) сведены в таблицу
«census tract × час». Зона = tract, в котором стоит хотя бы одна станция; всего {N_ZONES} зон. Доход, население и доля студентов по tract — ACS 2020–2024 (таблицы B19013,
B01003, B14001) вместе с погрешностью MOE; станции метро и остановки — MBTA GTFS; погода — Open-Meteo.
Все данные открытые и агрегированные: отдельных людей в них нет.</p>
<p><b>Проблемы качества, которые я нашла и исправила.</b></p>
<ul>
<li><b>Время в UTC.</b> В {N_UTC} файлах (январь–август 2022) время поездок записано в UTC, а не по Бостону: вечерний
пик будней оказывался после 20 ч. Сборка данных (<code>notebooks/00_data.ipynb</code>) проверяет каждый файл по положению пика, переводит время
и отмечает такие файлы в <code>data/quality_log.csv</code>. До исправления 2022 год выглядел как «дрейф формы дня»,
которого на самом деле не было; после исправления все ноутбуки пересчитаны.</li>
<li><b>Смена id станций.</b> В апреле 2023 Bluebikes поменял идентификаторы станций, поэтому станции разных лет
сопоставляются по координатам (ближе 60 м = та же станция).</li>
<li><b>Метель 23.02.2026.</b> За сутки одна поездка. Скорее всего, прокат на время снежного режима был закрыт, то есть
это отключение сервиса, а не спрос. Это важно для Stage 2: «снег → ноль» генератор частично учит из отключений.</li>
<li><b>Неравные зоны.</b> Объём по зонам различается почти на четыре порядка, поэтому для кластеров я беру форму дня (доли
по часам), а не объём, и только зоны с ≥ 2500 поездок за последний год: таких {N_KEPT} из {N_ACTIVE} зон, где за этот год были поездки.</li>
<li><b>Доход ≠ бедность.</b> В tract с общежитиями (Northeastern, BU, MIT) измеренный доход низкий, хотя это
студенты: самая «бедная» зона типа «работа и учёба» — tract {wz['tract'].split(',')[0]} с медианным доходом
{n(wz['income'] / 1000, 0)}&nbsp;тыс.&nbsp;$. На Stage 3 зоны, где &gt; 30% жителей учатся, выделены в отдельную группу.</li>
</ul>

<h2>3. Методы</h2>
<p><b>Stage 1.</b> Профиль зоны — 48 чисел: доли выездов по часам в будни и в выходные. Снижение размерности: PCA
(3 компоненты объясняют {pct(S1['pca_evr3'], 1)} дисперсии) и UMAP; качество проекций сравниваю через
trustworthiness. Кластеризация: K-Means и GMM в пространстве PCA, k от 2 до 7. Критерии выбора k: silhouette,
Davies–Bouldin, Calinski–Harabasz, BIC и стабильность ARI на 20 bootstrap. Ловушка: те же метрики на трёх
null-моделях (гауссово облако с той же ковариацией, перемешанные часы, только объём). Проверка тезиса: логистическая
регрессия угадывает тип зоны по группам признаков (balanced accuracy, 5 фолдов × 5 seed) плюс permutation test
(200 перестановок). Отдельно проверяю, меняется ли тип зоны по годам, когда в неё добавляют станции.</p>
<p><b>Stage 2.</b> Объект — день города: 3 типа зон × 24 часа = 72 числа, каждое поделено на скользящую медиану
того же часа за 28 дней (сезон и рост сети убраны). Train: январь 2022 – ноябрь 2025, test: декабрь 2025 – ноябрь
2026. VAE с beta sweep; cGAN с WGAN-GP, условие — выходной, праздник, марафон, снег, осадки, температура; редкие дни
при обучении показываются чаще. Mode collapse: доля сгенерированных дней в каждом из 6 режимов реальных дней (K-Means).
Метрика качества: MMD с RBF-ядром. TSTR: классификатор «редкий день или нет», test всегда на реальных днях 2026.
Приватность: расстояние до ближайшего реального дня (DCR).</p>
<p><b>Stage 3.</b> Прогноз выездов зоны на каждый час следующего дня: HistGradientBoosting с Poisson loss на лагах,
календаре, погоде и инфраструктуре зоны; дохода среди признаков нет. Train: декабрь 2024 – ноябрь 2025, test:
следующие 12 месяцев, все зоны. Ошибку считаю по дню. Метрики справедливости для регрессии: <b>WAPE ratio</b>
Q1/Q5 (равенство точности) и <b>bias gap</b> Q1 − Q5 (равенство распределения велосипедов), 95% bootstrap по зонам
(1000 повторов × 5 seed). Пересечение: доход × новизна зоны (первая станция с июня 2024). Proxy: ROC-AUC
«бедная зона» по признакам модели. Митигация: перевзвешивание бедных и новых зон, вес выбираю на валидации внутри периода обучения. Устойчивость к MOE
дохода. Model Card — <code>model_card.md</code>.</p>
<p><b>Stage 4.</b> FastAPI-сервис <code>/predict</code> (профиль зоны → тип, Pydantic проверяет 48 конечных неотрицательных
чисел) и <code>/health</code>, Docker, 7 тестовых функций pytest (12 тестов с параметризацией), GitHub Actions (ruff,
pytest, docker build, проверка <code>/health</code> в контейнере), MLflow (параметры, метрики, файл модели; выгрузка
run — <code>results/mlflow_run.json</code>). Дрейф: симуляция выделенной автобусной
полосы на Blue Hill Avenue (маршрут 28, зоны в 500 м от линии): из реальных поездок сентября–октября 2026 случайно
убираю долю m утренних выездов, эталон — те же месяцы 2025; PSI по 24 часам (учебный порог 0,1 и порог,
калиброванный по m = 0), KS по часу выезда и KS по дневному объёму в окнах по 2 недели; плюс пары лет без полосы как контроль. Реальная проверка: закрытие Orange Line (19.08–18.09.2022) против тех же окон в 2023–2024, в том числе доля зон, у которых API сменил тип.</p>

<h2>4. Результаты</h2>
<h3>4.1 Stage 1: сколько типов мобильности</h3>
<p>Зоны лежат одним вытянутым облаком, а не островами. Внутренние метрики выбирают k = 2, но при k = 2 silhouette
реальных зон {n(S1['stage1_k2_silhouette_vs_null'][0], 3)}, а у гауссова облака без кластеров
{n(S1['stage1_k2_silhouette_vs_null'][1], 3)}; BIC при k = 2 лучше, чем при k = 1, всего на
{n(S1['bic_k1_minus_k2'], 1)}. При k = 3 silhouette {pm(k3['silhouette'])}, превышение над null
{pm(k3['silhouette_excess'])}, то есть в пределах шума. Единственный критерий, где данные явно лучше шума, —
стабильность: ARI на 20 bootstrap {pm(k3['ari_bootstrap'])} против {pm(k3['null_ari_bootstrap'])} на null-облаке
(разница {n(ari_gap, 2)}). Поэтому я взяла <b>k = 3</b>, но честный ответ на вопрос «сколько типов» такой:
есть один главный градиент «утренний выезд ↔ вечерний выезд», и число типов — выбор детализации, а не открытие.
DBSCAN это подтверждает: при малом eps он объявляет шумом большую часть зон, при чуть большем сливает всё в один
кластер. Типов «ночная жизнь» или «аэропорт» нет: в tract аэропорта Logan (через гавань) нет ни одной станции, а ночные
выезды (22–3 ч) — в среднем 4–7% будничных выездов по типам.</p>
<div class="two"><div>
<table><tr><th>Ловушка (k = 3)</th><th>silhouette</th></tr>
{''.join(f'<tr><td>{k}</td><td>{n(v, 3)}</td></tr>' for k, v in trap.items())}</table>
<p style="font-size:9pt">Кластеры «только по объёму» выглядят лучше настоящих, но означают лишь «большие и маленькие
станции».</p></div><div>
<table><tr><th>Тип зоны</th><th>зон</th><th>доход (медиана)</th><th>до центра</th><th>студенты</th></tr>
{type_rows}</table></div></div>
<p>Trustworthiness: UMAP 2D {n(S1['trustworthiness']['UMAP 2D'], 3)}, PCA 2D {n(S1['trustworthiness']['PCA 2D'], 3)},
PCA 3D {n(S1['trustworthiness']['PCA 3D (здесь кластеризую)'], 3)}. UMAP лучше держит соседей, но не расстояния,
поэтому кластеры и метрики я считаю в PCA.</p>
{fig_html(F_CLUSTERS, 'Рис. 1. Средний профиль выездов каждого типа и карта типов зон (из notebooks/01_clusters.ipynb).', '92%')}
<p><b>Проверка тезиса.</b> Balanced accuracy угадывания типа (наугад {n(chance, 3)}):</p>
<table><tr><th>признаки</th><th>balanced accuracy</th><th>permutation test</th></tr>
<tr><td>инфраструктура (центр, метро, остановки, плотность станций)</td><td>{pm(infra)}</td><td>{pval(infra['p_permutation'])}</td></tr>
<tr><td>инфраструктура без плотности станций проката</td><td>{pm(infra_nb)}</td><td>{pval(infra_nb['p_permutation'])}</td></tr>
<tr><td>люди (доход, население, доля студентов)</td><td>{pm(people)}</td><td>{pval(people['p_permutation'])}</td></tr>
<tr><td>люди без доли студентов (доход, население)</td><td>{pm(people_ns)}</td><td>{pval(people_ns['p_permutation'])}</td></tr>
<tr><td>всё вместе</td><td>{pm(both)}</td><td>{pval(both['p_permutation'])}</td></tr></table>
<div class="box"><b>За тезис.</b> (1) Самое сильное: при закрытии Orange Line летом 2022 года {OLF_TXT}, почти всё —
к «вечернему» профилю (Stage 4). Транспорт поменялся, жители те же, но состав пользователей проката изменился (бесплатные
абонементы), а форма дня в зонах сдвинулась. Причина не доказана: в том же окне могло измениться что-то ещё.
(2) Спрос всей сети в окне закрытия относительно 1–18 августа вырос в {n(ol['2022'], 2)} раза против
{n(min(v for y, v in ol.items() if y != '2022'), 2)}–{n(max(v for y, v in ol.items() if y != '2022'), 2)} в другие годы
({'+' if S1['orange_line_excess_vs_other_years'] > 0 else ''}{pct(S1['orange_line_excess_vs_other_years'])} сверх
обычного сезона), но это объём, а не форма дня. (3) Почти весь сигнал «людей» — доля студентов, а студенты живут и
ездят у университетов, то есть это землепользование.<br>
<b>Против тезиса.</b> {VERDICT}. Плотность станций — слабый аргумент «за»: станции ставят туда, где уже ездят.
Эффект новых станций на тип зоны не обнаружен: из {tc['all_years_tracts']} зон, активных все 4 года, тип хотя бы раз менялся у
{pct(tc['changed_share'])}; среди зон, где станций стало больше ({tc['n_grew']}), у {pct(tc['changed_if_grew'])}, у
остальных {pct(tc['changed_if_not_grew'])} (Fisher {pval(tc['fisher_p'])}), а с контролем объёма и расстояния до
границы типов {pval(tc['p_grew_controlled'])}. Но таких зон всего {tc['n_grew']}, мощность теста низкая: это
«не обнаружено», а не «эффекта нет».<br>
<b>Мой вывод.</b> Тип зоны отражает землепользование (работа, учёба, жильё), в котором здания и люди связаны.
Сдвиг типов вдоль Orange Line совместим с тем, что транспорт меняет форму дня; причину я не доказала.</div>

<h3>4.2 Stage 2: генеративные модели</h3>
<div class="two"><div>
<table><tr><th>beta</th><th>MSE реконструкции</th><th>KL</th></tr>{beta_rows}</table>
<p>При росте beta реконструкция ухудшается, а KL падает до нуля: при beta = 4 латент не используется (posterior
collapse), модель выдаёт средний день. Я взяла beta = 0,5: KL {pm(bs['0.5']['test_kl'])}, латент работает.
Без меток латент VAE получился в форме буквы «V»: будни на одной ветке, выходные и праздники на другой, метели в
конце ветки выходных; интерполяция вторник → суббота переключает форму дня резко, у ветки выходных.</p>
</div><div class="wide">{fig_html(F_LATENT, 'Рис. 2. Латентное пространство VAE (beta = 0,5).')}</div></div>
<p><b>cGAN (WGAN-GP)</b> заполняет {n(S2['mode_coverage_gan'][0], 0)} из 6 режимов реальных дней на всех seed
(std {n(S2['mode_coverage_gan'][1], 0)}): {MC_TXT}. MMD к дням test: cGAN {pm(mmd_gan, 4)}, VAE
{pm(mmd_vae, 4)}, реальные дни прошлых лет {pm(mmd_ref, 4)}. {MMD_TXT} {VAE_PH_TXT} Слабости cGAN: метель он рисует как тихий день с сохранёнными пиками, а не как ноль
(реальная метель — скорее отключение сервиса), и не знает салюта 4 июля (такого признака нет в условии).
<b>TSTR</b>: ROC-AUC {pm(tstr['ROC-AUC'])} против {pm(trtr['ROC-AUC'])} у TRTR, PR-AUC {pm(tstr['PR-AUC'])} против
{pm(trtr['PR-AUC'])}: {TSTR_TXT}. Но {AUG_TXT}. <b>Приватность</b>: медиана DCR синтетики
{pm(dcr['медиана DCR синтетики'])} больше, чем у реальных дней test ({n(dcr['медиана DCR реальных test (ориентир)']['mean'], 3)}),
доля «подозрительно близких» {pct(dcr['доля синтетики ближе 5-го перцентиля real']['mean'], 1)}: генератор не копирует дни.</p>

<h3>4.3 Stage 3: хуже ли прогноз в бедных зонах</h3>
<p>Общая WAPE {pm(S3['wape_overall'])}. Если делить зоны на квинтили дохода «в лоб», разрыва нет (WAPE Q1 {n(S3['naive_quintiles_WAPE']['Q1'], 3)},
Q5 {n(S3['naive_quintiles_WAPE']['Q5'], 3)}): студенческие зоны с низким измеренным доходом и точным прогнозом
(WAPE {n(S3['by_group']['студенческие']['WAPE'], 3)}) попадают в Q1 и прячут проблему. Со студенческими зонами отдельно
WAPE от Q1 к Q5: {' → '.join(n(S3['by_group'][g]['WAPE'], 3) for g in ['Q1 бедные', 'Q2', 'Q3', 'Q4', 'Q5 богатые'])}. После выделения студенческих зон:
<b>WAPE ratio Q1/Q5 = {ci(gap['WAPE ratio'])}</b>, <b>bias gap = {ci(gap['bias gap'], 3)}</b> (медиана и 95% bootstrap
по зонам). {'Оба интервала не задевают нейтральное значение: в бедных зонах ошибка больше, и модель там завышает спрос.' if gap_real else 'Интервал WAPE ratio задевает 1, поэтому разрыв не доказан.'}
Если доход каждой зоны случайно сдвигать в пределах MOE ({N_MOE} повторов), медиана WAPE ratio {n(moe['median'], 2)},
90% повторов лежат в диапазоне {n(moe['p5'], 3)}–{n(moe['p95'], 3)} (5-й и 95-й перцентили), ratio &gt; 1 в
{pct(moe['share_above_1'])} повторов.</p>
<div class="two"><div>
<table><tr><th>пересечение</th><th>WAPE</th><th>зон</th></tr>{inter_rows}</table>
<p style="font-size:8.6pt">«Остальные» = Q3–Q5 плюс 6 зон без дохода; 3 новые студенческие зоны — в строке «студенческие».</p>
<p>{INTER_TXT}
Proxy: доход восстанавливается из признаков модели с ROC-AUC {pm(S3['proxy_auc_all'])}; самый сильный отдельный proxy
— <code>{proxy_top}</code> (AUC {n(S3['proxy_single_auc'][proxy_top], 3)}).</p>
</div><div>{fig_html(F_GAP, 'Рис. 3. Ошибка по квинтилям дохода: «в лоб» и со студенческими зонами отдельно.')}</div></div>
<p><b>Митигация.</b> Бедные (Q1–Q2) и новые зоны получают вес w в обучении. Вес выбираю не по тесту, а на валидации,
отрезанной от периода обучения (обучение: {period_ru(mchoice['fit_period'])}, валидация: {period_ru(mchoice['val_period'])}; сетка
{', '.join(mval)}, {len(mchoice['seeds'])} seed) по правилу, заданному заранее: общая WAPE на валидации хуже, чем при
w = 1, не больше чем на 0,01, и среди таких — наименьший разрыв Q1/Q5. Выбран <b>w = {best_w}</b>, и только для него
считаю тест: разрыв {n(base['WAPE ratio Q1/Q5'], 3)} → {n(best['WAPE ratio Q1/Q5'], 3)}, смещение в Q1
{n(base['bias Q1'], 3)} → {n(best['bias Q1'], 3)}, общая WAPE {n(base['WAPE всех зон'], 3)} →
{n(best['WAPE всех зон'], 3)}. Выигрыш ≈ {n(mit_gain, 3)} намного меньше ширины bootstrap-интервала разрыва
({n(ci_width, 2)}): перевзвешивание немного сдвигает модель, но разрыв не убирает и не меняет данные.
{COLLAPSE_TXT}</p>
<table><tr><th>вес w</th><th>WAPE валидации</th><th>ratio Q1/Q5, вал.</th><th>сломалось seed</th><th>ratio Q1/Q5, тест</th><th>bias Q1, тест</th></tr>{mit_rows}</table>

<h3>4.4 Stage 4: сервис и дрейф</h3>
<p>В коридоре автобусной полосы зоны бедные, поэтому поездок в окне мало. {BL_TXT} {KS_TXT}</p>
<div><div>
<table><tr><th>полоса: m (убрано утром)</th><th>PSI</th><th>PSI &gt; 0,1</th><th>PSI &gt; калибр.</th><th>KS час</th><th>KS объём</th></tr>{bl_rows}{other_rows}</table>
</div></div>
<table><tr><th>Orange Line, год</th><th>PSI формы</th><th>объём будни</th><th>KS объёма</th></tr>{ol_rows}</table>
<p>Доля зон коридора, у которых API сменил тип (m → доля): {flips_txt}{FB_TXT}.
{'Тип в коридоре меняется и без полосы, чаще, чем по городу: зоны коридора маленькие и лежат у границы типов, профиль шумный. Смена типа у отдельной зоны сама по себе не сигнал дрейфа (сигнал — когда доля сменивших тип зон заметно выше, чем в контрольные годы, как на Orange Line ниже), и тип зоны с малым объёмом API стоит отдавать с пометкой «неуверенно».' if flips_noisy else 'Чем сильнее эффект, тем чаще API меняет тип.'}
Полоса меняет вход модели, а правило «форма дня → тип» остаётся верным, поэтому это <b>data drift</b>, а не concept drift:
при тревоге сначала проверяю, что изменилось в городе или в данных, и только потом переобучаю. {OL_TXT}
В первой версии, до исправления UTC, PSI здесь выходил завышенным и выглядел как большой дрейф: большой PSI сначала
проверяют на ошибку в данных.
План отката описан в README: прежний файл модели через <code>MODEL_PATH</code> или из MLflow-run.</p>

<h2>5. Ограничения</h2>
<ul>
<li>Велопрокат — не весь транспорт: пользователи Bluebikes моложе и богаче среднего, и зоны без станций (самые
бедные окраины) в данные не попали вообще.</li>
<li>Признаков землепользования (рабочие места, площадь кампусов) у меня нет, поэтому «здания» и «людей» я не могу
полностью разделить; плотность станций отчасти следствие спроса.</li>
<li>Зон для проверки тезиса меньше двухсот, точности угадывания низкие ({n(acc_lo + 1e-9, 2)}–{n(acc_hi + 1e-9, 2)}
при {n(chance, 2)} наугад): выводы только про разницы, которые больше std и проходят permutation test.</li>
<li>Редких дней в test мало, а метели частично — отключения сервиса; выводы Stage 2 по редким дням грубые.</li>
<li>Доход ACS — оценка с погрешностью; студенческие зоны отделены порогом 30%, выбор порога — моё решение.</li>
<li>В прогнозе Stage 3 погода фактическая, а не прогнозная: это завышает точность. Что примерно одинаково для всех
групп, я предполагаю, но не проверяла.</li>
<li>Автобусная полоса — симуляция (убираю утренние поездки случайно), а не наблюдение.</li>
</ul>

<h2>6. Кейс: Boston Street Bump</h2>
<p><b>Что произошло.</b> В 2012 году мэрия Бостона (Mayor's Office of New Urban Mechanics) выпустила приложение
Street Bump: смартфон в машине по акселерометру и GPS замечает удар на дороге и отправляет его в город, чтобы
быстрее находить ямы. Идея — данные собирают сами жители, бесплатно и непрерывно. Kate Crawford в HBR (2013)
показала главную проблему: смартфоны тогда были реже у пожилых и у бедных жителей, поэтому приложение
систематически собирало больше «ям» в богатых и молодых районах. Город, полагаясь на такие данные, рисковал
чинить дороги там, где и так больше ресурсов. Город это понял и сначала раздал приложение своим дорожным службам,
которые ездят по всем районам, и использовал его вместе с другими источниками.</p>
<p>Вторая деталь кейса: при первых тестах большая часть «ударов» оказалась не ямами, а <b>люками и крышками
коммуникаций</b>, просевшими или выступающими над асфальтом. То есть сигнал приложения отражал не только поведение
водителей и не только то, у кого есть смартфон, но и саму инфраструктуру улицы. Пришлось отдельно учиться отделять
«яму» от «люка».</p>
<p><b>Связь с моими результатами.</b></p>
<ul>
<li><b>Смартфон ↔ станция проката.</b> В Street Bump «датчик» — смартфон, у меня — станция Bluebikes. Где станций
нет или они новые, город о спросе почти ничего не знает. На Stage 3 это видно числами: WAPE в новых зонах
({n(inter['остальные × новые']['WAPE'], 3)} и {n(inter['бедные × новые']['WAPE'], 3)}) выше, чем в старых
({n(inter['остальные × старые']['WAPE'], 3)} и {n(inter['бедные × старые']['WAPE'], 3)}). Но разрыв по доходу
(Q1/Q5 = {ci(gap['WAPE ratio'])}) новизной не объясняется: бедные старые зоны тоже хуже богатых старых. Что и там
виновата «плотность датчиков» (меньше станций и поездок, шумнее сигнал), — моя гипотеза, сходство со Street Bump,
а не доказанная причина.</li>
<li><b>Proxy не исчезает.</b> Я не давала модели доход, но он восстанавливается из её признаков с AUC
{n(S3['proxy_auc_all'][0], 2)}. Street Bump тоже не спрашивал доход, но доход «просочился» через владение смартфоном.</li>
<li><b>Люки ↔ инфраструктура в моих кластерах.</b> «Ямы», которые оказались люками, — это пример, когда данные о
поведении на самом деле измеряют инфраструктуру. У меня то же: кластеры «только по объёму» дают silhouette
{n(trap['только объём (без формы)'], 3)} (выше настоящих {n(trap['реальные зоны'], 3)}), но означают только размер
станций, а плотность станций — главный признак «инфраструктуры» в проверке тезиса. Вывод: данные о поведении часто
измеряют сам датчик — то же предостережение, что и в Stage 1, а не довод за тезис.</li>
<li><b>Мониторинг тоже смещён.</b> На Stage 4 коридор автобусной полосы бедный, поездок там мало, и монитор дрейфа там
менее чувствительный. Если бы город проверял эффект полосы по данным проката, он увидел бы его хуже именно в бедном
районе.</li>
</ul>
<p><b>Что я бы сделала как город.</b> (1) Публиковать карту «где у нас мало данных» рядом с картой выводов.
(2) Считать ошибку отдельно для новых и бедных зон и не принимать решения по зонам с короткой историей без
поправки. (3) Дополнять данные проката независимыми источниками, покрывающими все районы (счётчики, опросы,
данные автобусов), как Бостон дополнил Street Bump своими дорожными службами.</p>

<h2 class="newpage">7. Эссе: «My project in 2030»</h2>
<p><b>Foundation models.</b> Самая большая ошибка моего прогноза — в новых зонах (первая станция в июне 2024 или позже): у них короткая история
({n(inter['остальные × новые']['WAPE'], 3)} против {n(inter['остальные × старые']['WAPE'], 3)}); отдельно от этого
хуже и бедные старые зоны. К 2030 году
предобученные модели временных рядов (уже сейчас есть Chronos и TimesFM) смогут давать прогноз для новой зоны
«с нуля», опираясь на похожие зоны в сотнях городов. Это уменьшит проблему холодного старта, но добавит новую:
модель, обученная в основном на богатых городах с хорошими данными, перенесёт их привычки на бедный район. Поэтому
проверку «ошибка по группам с bootstrap-интервалами» из Stage 3 я бы оставила обязательной для любой такой модели.
Такие модели смогли бы перенести мой проект и в Алматы, где истории поездок по зонам почти нет.</p>
<p><b>Регуляция.</b> EU AI Act вступил в силу в 2024 году, и требования к системам высокого риска вводятся поэтапно до
2027 года. Моя система (типы зон и прогноз велосипедов) вряд ли высокого риска сама по себе, но если по её выводам
город распределяет инвестиции в транспорт, требования к документации, качеству данных и надзору человека станут
нормой. Model Card, план отката и мониторинг дрейфа в моём репозитории — это маленькая версия того, что регулятор
будет спрашивать. В Казахстане в 2025 году тоже принят закон об искусственном интеллекте, так что для проекта про
Алматы вопрос «кто отвечает за решение модели» станет юридическим, а не только этическим.</p>
<p><b>Edge AI.</b> Сейчас все поездки уходят на сервер, и только потом считаются профили и PSI. В 2030 году
контроллер станции или сам велосипед сможет считать профиль часов и PSI локально и отправлять только агрегаты.
Это лучше для приватности (поездки отдельных людей вообще не покидают станцию) и быстрее для дрейфа: закрытие
Orange Line станция заметила бы в тот же день по объёму. Но мой Stage 4 показывает и риск: в бедных зонах поездок
мало, и локальный монитор там будет ещё менее чувствительным, чем центральный.</p>
<p><b>Объяснимость.</b> Мои кластеры объяснимы потому, что я рисую главные компоненты как кривые по часам:
«утро против вечера» понятно любому сотруднику города. Для 2030 года я бы требовала, чтобы любой сервис типов
зон объяснял <i>смену</i> типа: «зона стала смешанной, потому что утренний пик упал на столько-то процентов». Это
важно, потому что, как показал Stage 4, тип зоны у границы меняется и без реальной причины, и без объяснения
сотрудник не отличит шум от события.</p>
<p><b>Что останется неизменным.</b> Даже с большими моделями главный вопрос моего проекта останется: <i>что именно
измеряют данные — людей, инфраструктуру или сам датчик?</i> Null-модели, интервалы по зонам и отдельная проверка
групп с малым количеством данных — это дешёвые привычки, которые в 2030 году будут нужны не меньше, чем сейчас.</p>

<h2>8. Использование ИИ-инструментов</h2>
<p>Задание разрешает ИИ-инструменты, если указано, где и как. Я использовала Claude (Anthropic) как помощника: для
поиска и проверки источников данных, при написании и отладке кода ноутбуков и API, и для проверки выводов (не утверждаю
ли я больше, чем показывают числа). Постановка вопросов, выбор данных и методов, интерпретация результатов и все
выводы в отчёте — мои, и каждое число воспроизводится из репозитория.</p>

<h2>Источники</h2>
<ol class="refs">
<li>Bluebikes System Data (поездки 2022–2026): https://bluebikes.com/system-data, файлы https://s3.amazonaws.com/hubway-data/</li>
<li>U.S. Census Bureau, American Community Survey 2020–2024 (B19013, B01003, B14001), TIGER 2024, через Census Reporter API: https://censusreporter.org</li>
<li>MBTA GTFS: https://cdn.mbta.com/MBTA_GTFS.zip</li>
<li>Open-Meteo Historical Weather API: https://open-meteo.com</li>
<li>City of Boston, New Urban Mechanics — Street Bump: https://www.boston.gov/departments/new-urban-mechanics/street-bump</li>
<li>Crawford K. The Hidden Biases in Big Data. Harvard Business Review, April 2013. https://hbr.org/2013/04/the-hidden-biases-in-big-data</li>
<li>Regulation (EU) 2024/1689 (Artificial Intelligence Act). https://eur-lex.europa.eu/eli/reg/2024/1689/oj</li>
</ol>
</body></html>
"""

(OUT / 'report.html').write_text(html, encoding='utf-8')
subprocess.run([CHROME, '--headless', '--disable-gpu', f'--print-to-pdf={OUT / "report.pdf"}',
                '--no-pdf-header-footer', (OUT / 'report.html').as_uri()],
               check=True, capture_output=True)
print('ok:', OUT / 'report.pdf')
