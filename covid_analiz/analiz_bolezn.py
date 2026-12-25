import os
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import rfft, rfftfreq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# Данные выгружены с дашборда Yandex DataLens (вкладка "Статистика: Россия",
# график "Прирост по дням" / "Все случаи по стране за день в динамике"):
# https://datalens.yandex/7o7is1q6ikh23?tab=X1&utm_source=cbmain

papka = os.path.dirname(os.path.abspath(__file__))
fail_dannyh = os.path.join(papka, "dannye_covid.csv")

# грузим табличку с данными
bolezn = pd.read_csv(fail_dannyh, sep=";")
bolezn["data"] = pd.to_datetime(bolezn["Дата"])
bolezn = bolezn.sort_values("data").reset_index(drop=True)

daty = bolezn["data"]
prirost = bolezn["Заражений за день"].astype(float).values
vyzdorov = bolezn["Выздоровлений за день"].astype(float).values
smerti = bolezn["Смертей за день"].astype(float).values

print("Загружено строк:", len(bolezn))
print(f"Период данных: {daty.min().strftime('%d.%m.%Y')} - {daty.max().strftime('%d.%m.%Y')}")
print(f"Всего заражений: {int(prirost.sum()):,}".replace(",", " "))
print()


# ---------------------------------------------------------
# 1. Оценка высокочастотной периодичности прироста по дням
# ---------------------------------------------------------
print("=== 1. ВЫСОКОЧАСТОТНАЯ ПЕРИОДИЧНОСТЬ ===")

# Первые пару недель марта 2020 (где по 10-50 случаев) отбросим для оценки
# относительных колебаний, чтобы мелкий шум старта не портил проценты
kusok = bolezn[bolezn["data"] >= "2020-04-01"].copy().reset_index(drop=True)
prirost_k = kusok["Заражений за день"].astype(float).values

# Считаем 7-дневное центрированное скользящее среднее и вытаскиваем быструю компоненту
# берем логарифм, т.к. амплитуда волн меняется в десятки раз (от 3 тыс. до 200 тыс.)
log_prirost = np.log1p(prirost_k)
log_trend = pd.Series(log_prirost).rolling(7, center=True, min_periods=1).mean().values
ostatok_log = log_prirost - log_trend
ostatok_log = ostatok_log - np.mean(ostatok_log)

# Спектр Фурье (с окном Ханна и дополнением нулями, чтобы точнее поймать период)
okno = np.hanning(len(ostatok_log))
n_fft = 65536
spektr = np.abs(rfft(ostatok_log * okno, n=n_fft))
chastoty = rfftfreq(n_fft, d=1.0)

# Смотрим высокочастотную область: периоды от 2 до 30 дней
maska_vch = (chastoty >= 1.0 / 30.0) & (chastoty <= 0.5)
chastoty_vch = chastoty[maska_vch]
spektr_vch = spektr[maska_vch]
periody_vch = 1.0 / chastoty_vch

piki_sp, _ = signal.find_peaks(spektr_vch, distance=250, prominence=0.12 * spektr_vch.max())
piki_sp = piki_sp[np.argsort(spektr_vch[piki_sp])[::-1]]

glavny_period = periody_vch[piki_sp[0]]
print(f"Главный период по спектру Фурье: {glavny_period:.2f} дн. (частота {chastoty_vch[piki_sp[0]]:.4f} 1/дн)")
print("Топ пиков в высокочастотном спектре:")
for ind in piki_sp[:4]:
    print(f"  T = {periody_vch[ind]:5.2f} дн. | f = {chastoty_vch[ind]:.4f} 1/дн | ампл = {spektr_vch[ind]:.2f}")

# Автокорреляция высокочастотного остатка (убираем медленный тренд фильтром Савицкого-Голея)
trend_sg = signal.savgol_filter(log_prirost, 21, 3)
ost_sg = log_prirost - trend_sg
ost_sg = ost_sg - np.mean(ost_sg)

lagi = np.arange(1, 29)
avtokorr = np.array([np.corrcoef(ost_sg[:-k], ost_sg[k:])[0, 1] for k in lagi])

print("\nАвтокорреляция на кратных недельных лагах:")
for k in [3, 4, 7, 14, 21, 28]:
    print(f"  лаг {k:2d} дн.: r = {avtokorr[k - 1]:+.3f}")

# Профиль по дням недели (относительное отклонение от 7-дневного среднего, %)
bolezn["sglazh7"] = bolezn["Заражений за день"].rolling(7, center=True).mean()
bolezn["otklon"] = (bolezn["Заражений за день"] - bolezn["sglazh7"]) / bolezn["sglazh7"] * 100.0
bolezn["den_ned"] = bolezn["data"].dt.dayofweek
bolezn["god"] = bolezn["data"].dt.year
chist_kusok = bolezn[(bolezn["data"] >= "2020-04-01") & bolezn["otklon"].notna()]

nazv_dney = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
po_dnyam = []
po_godam = {2020: [], 2021: [], 2022: []}

print("\nСреднее отклонение прироста от 7-дневного тренда по дням недели:")
gruppy_dney = []
for d in range(7):
    vyborka = chist_kusok[chist_kusok["den_ned"] == d]["otklon"]
    gruppy_dney.append(vyborka.values)
    sr = vyborka.mean()
    po_dnyam.append(sr)
    sr_g = []
    for g in [2020, 2021, 2022]:
        val_g = chist_kusok[(chist_kusok["den_ned"] == d) & (chist_kusok["god"] == g)]["otklon"].mean()
        po_godam[g].append(val_g)
        sr_g.append(f"{g}: {val_g:+5.1f}%")
    print(f"  {nazv_dney[d]}: {sr:+6.2f}%  (" + ", ".join(sr_g) + ")")

stat_kw, p_val = stats.kruskal(*gruppy_dney)
print(f"\nКритерий Краскела-Уоллиса по дням недели: H = {stat_kw:.1f}, p = {p_val:.2e}")

# Для сравнения глянем еще выздоровления и смерти по дням недели
for kol in ["Выздоровлений за день", "Смертей за день"]:
    tr_tmp = bolezn[kol].rolling(7, center=True).mean()
    otkl_tmp = (bolezn[kol] - tr_tmp) / tr_tmp * 100.0
    tmp_df = bolezn.assign(otkl=otkl_tmp, dn=bolezn["data"].dt.dayofweek)
    tmp_df = tmp_df[(tmp_df["data"] >= "2020-05-01") & tmp_df["otkl"].notna()]
    stroka = ", ".join(f"{nazv_dney[d]} {tmp_df[tmp_df['dn'] == d]['otkl'].mean():+.1f}%" for d in range(7))
    print(f"Для сравнения ({kol}): {stroka}")

print("""
Гипотезы о природе 7-дневной периодичности:
1. Режим работы поликлиник, лабораторий и оперштаба (главная причина):
   в выходные (Сб-Вс) люди реже идут к врачу и сдают плановые ПЦР-тесты,
   часть лабораторий работает не в полную смену. Из-за задержки обработки теста
   и передачи сводки в федеральный регистр (1-2 дня) провал по новым случаям
   приходится на понедельник и особенно вторник (в среднем -6.7%, а в 2022 г. -13.2%),
   а максимум накопленных за будни анализов выходит на пятницу-субботу (+3.3..+3.4%).
   Интересно, что в 2020 г. минимум был в среду (-3.4%), а к 2022 г. сместился
   на вторник — ПЦР и экспресс-тесты стали делать быстрее, и доля амбулаторных
   легких случаев при Омикроне выросла.
2. Подтверждение по смежным метрикам: у выздоровлений и смертей провал идет
   сразу в воскресенье-понедельник (до -24.7% по выпискам в Пн), потому что
   больничные и выписки в выходные почти не закрывают — это чисто административный эффект.
3. Недельный цикл социальной активности (второстепенный вклад):
   в будни контактов больше (офисы, транспорт, учеба), но из-за разброса
   инкубационного периода (2-7 дней) биологическая волна размывается, тогда как
   жестко привязанная к календарю фаза (r = +0.65 даже на лаге 28 дней)
   указывает именно на график тестирования и отчетности.
4. Пик в спектре на ~3.5 дня (и ~2.33 дня) — не самостоятельный цикл,
   а 2-я (и 3-я) гармоника несинусоидальной 7-дневной формы (резкий провал
   во вторник и более широкое плато с четверга по воскресенье).
""")


# ---------------------------------------------------------
# 2. Поиск волн заболеваемости и дат их наивысших точек
# ---------------------------------------------------------
print("=== 2. ПИКИ ВОЛН ЗАБОЛЕВАЕМОСТИ ===")

# Для поиска волн сглаживаем логарифм прироста окном 14 дней:
# так одинаково хорошо ловятся и первая волна (~11 тыс.), и Омикрон (~204 тыс.),
# и небольшая волна в декабре 2022 (~8.5 тыс.).
sglazh7 = pd.Series(prirost).rolling(7, center=True, min_periods=1).mean().values
log_sglazh14 = pd.Series(np.log1p(prirost)).rolling(14, center=True, min_periods=1).mean().values

# distance=50 дней (волны не идут чаще чем раз в полтора-два месяца),
# prominence=0.25 в лог-шкале (~подъем минимум на 28% относительно соседней впадины)
indeksy_voln, svoystva = signal.find_peaks(log_sglazh14, distance=50, prominence=0.25)

# Найдем впадины между соседними пиками, чтобы для каждой волны искать
# точный сырой максимум строго внутри границ своей волны
granicy = [0]
for i in range(len(indeksy_voln) - 1):
    lev = indeksy_voln[i]
    prav = indeksy_voln[i + 1]
    ind_min = lev + int(np.argmin(log_sglazh14[lev:prav + 1]))
    granicy.append(ind_min)
granicy.append(len(prirost) - 1)

rezultaty_voln = []
print(f"{'№':>2} | {'Пик (исх. ряд)':^14} | {'День':^4} | {'Случаев/день':>12} | {'Пик (MA7)':^10} | {'MA7':>8} | {'Примерные границы волны'}")
print("-" * 92)

for nomer in range(len(indeksy_voln)):
    nach = granicy[nomer]
    kon = granicy[nomer + 1]

    # Точный максимум исходного графика "Прирост по дням" в пределах волны
    ind_syroy = nach + int(np.argmax(prirost[nach:kon + 1]))
    # И максимум по 7-дневному среднему (очищенному от недельной пилы)
    ind_ma7 = nach + int(np.argmax(sglazh7[nach:kon + 1]))

    data_syroy = daty.iloc[ind_syroy]
    data_ma7 = daty.iloc[ind_ma7]
    znach_syroy = int(prirost[ind_syroy])
    znach_ma7 = sglazh7[ind_ma7]
    den_ned = nazv_dney[data_syroy.dayofweek]

    rezultaty_voln.append({
        "nomer": nomer + 1,
        "ind_syroy": ind_syroy,
        "data_syroy": data_syroy,
        "znach_syroy": znach_syroy,
        "ind_ma7": ind_ma7,
        "data_ma7": data_ma7,
        "znach_ma7": znach_ma7,
        "nach": nach,
        "kon": kon,
    })

    diap = f"{daty.iloc[nach].strftime('%d.%m.%Y')} .. {daty.iloc[kon].strftime('%d.%m.%Y')}"
    print(f"{nomer + 1:2d} | {data_syroy.strftime('%d.%m.%Y'):^14} | {den_ned:^4} | {znach_syroy:12,d}".replace(",", " ")
          + f" | {data_ma7.strftime('%d.%m.%Y'):^10} | {znach_ma7:8.0f} | {diap}")

print("\nПримечание: волны 1-6 — основные крупные волны пандемии в России;")
print("волна 7 (пик 16.12.2022, 8 451 сл./день) — малая зимняя волна перед")
print("остановкой обновлений дашборда в январе 2023 г.")


# ---------------------------------------------------------
# 3. Рисуем и сохраняем графики
# ---------------------------------------------------------
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

# --- График 1: высокочастотная периодичность ---
fig1, osi1 = plt.subplots(2, 2, figsize=(13, 8.5))

# 1.1 Фрагмент ряда (август-октябрь 2022), где отлично видна недельная пила
frag = bolezn[(bolezn["data"] >= "2022-08-01") & (bolezn["data"] <= "2022-10-15")].copy()
osi1[0, 0].plot(frag["data"], frag["Заражений за день"], color="#1f77b4", marker="o", markersize=2.5, lw=1.2, label="Прирост за день")
osi1[0, 0].plot(frag["data"], frag["sglazh7"], color="#d62728", lw=2.0, label="Скольз. среднее (7 дн.)")
# пометим вторники точками
vtorniki = frag[frag["data"].dt.dayofweek == 1]
osi1[0, 0].scatter(vtorniki["data"], vtorniki["Заражений за день"], color="black", s=26, zorder=5, label="Вторники (провалы)")
osi1[0, 0].set_title("Пример недельной «пилы» (август–октябрь 2022)")
osi1[0, 0].set_ylabel("Заражений в день")
osi1[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
osi1[0, 0].legend(fontsize=8)

# 1.2 Спектр Фурье (высокие частоты)
osi1[0, 1].plot(periody_vch, spektr_vch, color="#2c7fb8", lw=1.5)
osi1[0, 1].axvline(7.0, color="#d62728", ls="--", lw=1.2, label=f"Основной пик: T = {glavny_period:.2f} дн.")
osi1[0, 1].axvline(3.5, color="#ff7f0e", ls=":", lw=1.2, label="2-я гармоника: T = 3.5 дн.")
osi1[0, 1].set_xlim(2, 21)
osi1[0, 1].set_title("Спектр Фурье высокочастотной компоненты")
osi1[0, 1].set_xlabel("Период (дни)")
osi1[0, 1].set_ylabel("Амплитуда спектра")
osi1[0, 1].legend(fontsize=8)

# 1.3 Автокорреляция
cveta_acf = ["#d62728" if k % 7 == 0 else "#4c72b0" for k in lagi]
osi1[1, 0].bar(lagi, avtokorr, color=cveta_acf, width=0.7)
osi1[1, 0].axhline(0, color="black", lw=0.8)
osi1[1, 0].set_xticks([1, 4, 7, 11, 14, 18, 21, 25, 28])
osi1[1, 0].set_title("Автокорреляция высокочастотного остатка (ACF)")
osi1[1, 0].set_xlabel("Лаг (дни)")
osi1[1, 0].set_ylabel("Коэффициент корреляции")

# 1.4 Отклонение по дням недели
x_dni = np.arange(7)
cveta_dni = ["#d62728" if v < 0 else "#2ca02c" for v in po_dnyam]
osi1[1, 1].bar(x_dni, po_dnyam, color=cveta_dni, alpha=0.65, width=0.55, label="Среднее 2020–2022")
osi1[1, 1].plot(x_dni, po_godam[2020], "o--", lw=1.2, color="#1f77b4", label="2020")
osi1[1, 1].plot(x_dni, po_godam[2021], "s--", lw=1.2, color="#9467bd", label="2021")
osi1[1, 1].plot(x_dni, po_godam[2022], "^-", lw=1.6, color="#111111", label="2022")
osi1[1, 1].axhline(0, color="black", lw=0.8)
osi1[1, 1].set_xticks(x_dni)
osi1[1, 1].set_xticklabels(nazv_dney)
osi1[1, 1].set_title("Отклонение прироста от 7-дн. тренда по дням недели")
osi1[1, 1].set_ylabel("Отклонение (%)")
osi1[1, 1].legend(fontsize=8)

fig1.suptitle("Анализ высокочастотной периодичности прироста COVID-19 в России", fontsize=13, fontweight="bold")
fig1.tight_layout()
put_graf1 = os.path.join(papka, "grafik_periodichnost.png")
fig1.savefig(put_graf1, dpi=150)
plt.close(fig1)

# --- График 2: волны и даты пиков ---
fig2, (os_lin, os_log) = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)

# Верхний: линейный масштаб (как на дашборде)
os_lin.plot(daty, prirost, color="#5ba3d0", lw=0.9, alpha=0.75, label="Заражений за день (исх.)")
os_lin.plot(daty, sglazh7, color="#084594", lw=1.8, label="Скольз. среднее (7 дн.)")
for v in rezultaty_voln:
    os_lin.scatter(v["data_syroy"], v["znach_syroy"], color="#d62728", s=45, zorder=5)
    os_lin.axvline(v["data_syroy"], color="#d62728", ls=":", lw=0.9, alpha=0.6)
    smesh_y = 12 if v["nomer"] != 5 else -26
    smesh_x = 0 if v["nomer"] != 5 else 24
    os_lin.annotate(
        f"В{v['nomer']}: {v['data_syroy'].strftime('%d.%m.%Y')}\n({v['znach_syroy']:,})".replace(",", " "),
        xy=(v["data_syroy"], v["znach_syroy"]),
        xytext=(smesh_x, smesh_y),
        textcoords="offset points",
        ha="center" if v["nomer"] != 5 else "left",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d62728", alpha=0.85),
    )
os_lin.set_title("Волны заболеваемости COVID-19 в России и даты пиков (линейная шкала)")
os_lin.set_ylabel("Заражений в день")
os_lin.set_ylim(0, 228000)
os_lin.legend(loc="upper left", fontsize=9)

# Нижний: логарифмический масштаб (четко видно все 7 волн, включая малые)
os_log.plot(daty, prirost, color="#5ba3d0", lw=0.9, alpha=0.7, label="Заражений за день (исх.)")
os_log.plot(daty, sglazh7, color="#084594", lw=1.8, label="Скольз. среднее (7 дн.)")
for v in rezultaty_voln:
    os_log.scatter(v["data_syroy"], v["znach_syroy"], color="#d62728", s=45, zorder=5)
    os_log.axvline(v["data_syroy"], color="#d62728", ls=":", lw=0.9, alpha=0.6)
    os_log.annotate(
        f"В{v['nomer']}: {v['data_syroy'].strftime('%d.%m.%y')}",
        xy=(v["data_syroy"], v["znach_syroy"]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color="#a50f15",
        fontweight="bold",
    )
os_log.set_yscale("log")
os_log.set_ylim(100, 400000)
os_log.set_title("То же в логарифмическом масштабе (хорошо видны все волны, включая В1 и В7)")
os_log.set_ylabel("Заражений в день (log)")
os_log.set_xlabel("Дата")
os_log.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
os_log.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
plt.setp(os_log.get_xticklabels(), rotation=30, ha="right")

fig2.tight_layout()
put_graf2 = os.path.join(papka, "grafik_volny.png")
fig2.savefig(put_graf2, dpi=150)
plt.close(fig2)

print(f"\nГрафики сохранены:\n  {put_graf1}\n  {put_graf2}")
# если нужно открыть окна графиков вручную, убрать matplotlib.use("Agg") и добавить plt.show()
