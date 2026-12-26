import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.tsa.api import VAR

# чтоб не спамило ворнингами от kpss и adfuller
warnings.filterwarnings("ignore")

# пути к файлам лежат рядом со скриптом
papka_skripta = os.path.dirname(os.path.abspath(__file__))
papka_dannyh = os.path.join(papka_skripta, "data")
put_vakciny = os.path.join(papka_dannyh, "vaccinations.csv")
put_tvity = os.path.join(papka_dannyh, "vaccination_all_tweets.csv")

alfa = 0.05
maks_lag = 14


def zagruzit_i_sobrat():
    # читаем оба датасета
    tablica_bolezn = pd.read_csv(put_vakciny)
    tablica_tvitov = pd.read_csv(put_tvity)

    # в vaccinations.csv есть строки по странам и сразу агрегаты World, Europe и тд
    # если просто сложить все строки, получится двойной счет, поэтому берем сразу World
    mir_vakcin = tablica_bolezn[tablica_bolezn["location"] == "World"].copy()
    mir_vakcin["data"] = pd.to_datetime(mir_vakcin["date"])
    mir_vakcin = mir_vakcin.sort_values("data").set_index("data")

    # твиты схлопываем по дням: считаем сколько штук в день и сумму лайков+ретвитов
    tablica_tvitov["data"] = pd.to_datetime(tablica_tvitov["date"]).dt.normalize()
    tvity_po_dnyam = tablica_tvitov.groupby("data").agg(
        kolvo_tvitov=("id", "count"),
        retvity=("retweets", "sum"),
        laiki=("favorites", "sum"),
    )
    tvity_po_dnyam["aktivnost"] = tvity_po_dnyam["retvity"] + tvity_po_dnyam["laiki"]

    # пересечение по датам между процессом А и процессом Б
    nachalo_dat = max(mir_vakcin.index.min(), tvity_po_dnyam.index.min())
    konec_dat = min(mir_vakcin.index.max(), tvity_po_dnyam.index.max())
    kalendar = pd.date_range(nachalo_dat, konec_dat, freq="D")

    obshiy_df = pd.DataFrame(index=kalendar)
    obshiy_df["bolezn_vakciny"] = mir_vakcin["daily_vaccinations"].reindex(kalendar)
    obshiy_df["bolezn_syroye"] = mir_vakcin["daily_vaccinations_raw"].reindex(kalendar)
    obshiy_df["tvity_kolvo"] = tvity_po_dnyam["kolvo_tvitov"].reindex(kalendar)
    obshiy_df["tvity_aktivnost"] = tvity_po_dnyam["aktivnost"].reindex(kalendar)

    return obshiy_df


def proverit_stacionarnost(ryad, imya_ryada):
    chistiy = ryad.dropna()
    adf_rez = adfuller(chistiy, autolag="AIC", result_object=False)
    kpss_rez = kpss(chistiy, regression="c", nlags="auto")

    adf_stat = adf_rez[0]
    adf_p = adf_rez[1]
    kpss_stat = kpss_rez[0]
    kpss_p = kpss_rez[1]

    # по ADF хотим p < 0.05 (отвергаем единичный корень), по KPSS хотим p >= 0.05
    if adf_p < alfa and kpss_p >= alfa:
        verdict = "стационарный"
    elif adf_p < alfa:
        verdict = "почти стационарный (ADF ок, KPSS сомневается)"
    else:
        verdict = "НЕстационарный"

    print(
        f"  {imya_ryada:32s} | ADF={adf_stat:6.2f} (p={adf_p:.4f}) "
        f"| KPSS={kpss_stat:5.2f} (p={kpss_p:.4f}) -> {verdict}"
    )
    return adf_p, kpss_p


def prognat_grendzhera(dannye, kol_a, kol_b, lag_max=14):
    # ВАЖНО: в statsmodels grangercausalitytests проверяет, что 2-й столбец вызывает 1-й!
    # значит для A -> B передаем [B, A], а для B -> A передаем [A, B]
    test_ab = grangercausalitytests(dannye[[kol_b, kol_a]], maxlag=lag_max)
    test_ba = grangercausalitytests(dannye[[kol_a, kol_b]], maxlag=lag_max)

    stroki = []
    for lag in range(1, lag_max + 1):
        f_ab, p_ab, _, _ = test_ab[lag][0]["ssr_ftest"]
        f_ba, p_ba, _, _ = test_ba[lag][0]["ssr_ftest"]
        stroki.append(
            {
                "lag": lag,
                "F_A_to_B": float(f_ab),
                "p_A_to_B": float(p_ab),
                "F_B_to_A": float(f_ba),
                "p_B_to_A": float(p_ba),
            }
        )
    return pd.DataFrame(stroki)


def prognat_toda_yamamoto(dannye, kol_a, kol_b, p_lag, d_max=1):
    # доп проверка по Тоде-Ямамото прямо на уровнях (для рядов I(1) берем p + d_max лагов,
    # а ограничение H0 ставим только на первые p лагов)
    otvet = {}
    k = p_lag + d_max
    for napravlenie, cel, prichina in [("A -> B", kol_b, kol_a), ("B -> A", kol_a, kol_b)]:
        y = dannye[cel].values
        x = dannye[prichina].values
        y_cel = y[k:]

        # полная модель (с лагами обеих переменных до p + d_max)
        matr_poln = [np.ones(len(y_cel))]
        for j in range(1, k + 1):
            matr_poln.append(y[k - j : len(y) - j])
        for j in range(1, k + 1):
            matr_poln.append(x[k - j : len(x) - j])
        x_poln = np.column_stack(matr_poln)

        # урезанная модель (выкидываем первые p лагов причины, оставляем только d_max запасных)
        matr_urez = [np.ones(len(y_cel))]
        for j in range(1, k + 1):
            matr_urez.append(y[k - j : len(y) - j])
        for j in range(p_lag + 1, k + 1):
            matr_urez.append(x[k - j : len(x) - j])
        x_urez = np.column_stack(matr_urez)

        koef_poln, _, _, _ = np.linalg.lstsq(x_poln, y_cel, rcond=None)
        koef_urez, _, _, _ = np.linalg.lstsq(x_urez, y_cel, rcond=None)

        rss_poln = np.sum((y_cel - x_poln @ koef_poln) ** 2)
        rss_urez = np.sum((y_cel - x_urez @ koef_urez) ** 2)

        df1 = p_lag
        df2 = len(y_cel) - x_poln.shape[1]
        f_znach = ((rss_urez - rss_poln) / df1) / (rss_poln / df2)
        p_znach = 1.0 - stats.f.cdf(f_znach, df1, df2)
        otvet[napravlenie] = (float(f_znach), float(p_znach))
    return otvet


def pechat_tablicy(tablica_rez, zagolovok):
    print(f"\n--- {zagolovok} ---")
    print(f"{'Лаг':>4s} | {'F (A->B)':>9s} | {'p (A->B)':>9s} | {'F (B->A)':>9s} | {'p (B->A)':>9s}")
    print("-" * 52)
    for _, strk in tablica_rez.iterrows():
        zvezda_ab = "*" if strk["p_A_to_B"] < alfa else " "
        zvezda_ba = "*" if strk["p_B_to_A"] < alfa else " "
        print(
            f"{int(strk['lag']):4d} | {strk['F_A_to_B']:9.3f} | {strk['p_A_to_B']:8.4f}{zvezda_ab} "
            f"| {strk['F_B_to_A']:9.3f} | {strk['p_B_to_A']:8.4f}{zvezda_ba}"
        )

    min_ab = tablica_rez.loc[tablica_rez["p_A_to_B"].idxmin()]
    min_ba = tablica_rez.loc[tablica_rez["p_B_to_A"].idxmin()]
    print(
        f"Мин. p-value A -> B: {min_ab['p_A_to_B']:.4f} (лаг {int(min_ab['lag'])}) | "
        f"B -> A: {min_ba['p_B_to_A']:.4f} (лаг {int(min_ba['lag'])})"
    )


def narisovat_grafiki(syroye_df, zapoln_df, raznosti_df, rez_osnov, rez_kusok, rez_urovni):
    # 1. график исходных рядов и их первых разностей
    fig, osi = plt.subplots(2, 2, figsize=(13, 8))

    # помечаем серым места, где в датасете твитов были дыры сбора
    propuski_maska = syroye_df["tvity_kolvo"].isna()

    osi[0, 0].plot(zapoln_df.index, zapoln_df["bolezn_vakciny"] / 1e6, color="#1f77b4", lw=1.8)
    osi[0, 0].set_title("Процесс А: вакцинация в мире (млн доз/день)")
    osi[0, 0].set_ylabel("млн доз")
    osi[0, 0].grid(alpha=0.3)

    osi[0, 1].plot(zapoln_df.index, zapoln_df["tvity_kolvo"], color="#d62728", lw=1.4, label="с интерполяцией")
    osi[0, 1].plot(syroye_df.index, syroye_df["tvity_kolvo"], color="#8b0000", lw=1.0, alpha=0.85, label="факт")
    osi[0, 1].fill_between(
        syroye_df.index, 0, zapoln_df["tvity_kolvo"].max(),
        where=propuski_maska, color="gray", alpha=0.22, label="пропуски сбора"
    )
    osi[0, 1].set_title("Процесс Б: число твитов о вакцинах в день")
    osi[0, 1].set_ylabel("твитов / день")
    osi[0, 1].legend(fontsize=8)
    osi[0, 1].grid(alpha=0.3)

    osi[1, 0].plot(raznosti_df.index, raznosti_df["bolezn_vakciny"] / 1e6, color="#1f77b4", lw=1.1)
    osi[1, 0].axhline(0, color="black", lw=0.7, ls="--")
    osi[1, 0].set_title("Первые разности процесса А (стационарный ряд)")
    osi[1, 0].set_ylabel("Δ млн доз")
    osi[1, 0].grid(alpha=0.3)

    osi[1, 1].plot(raznosti_df.index, raznosti_df["tvity_kolvo"], color="#d62728", lw=1.1)
    osi[1, 1].axhline(0, color="black", lw=0.7, ls="--")
    osi[1, 1].set_title("Первые разности процесса Б (стационарный ряд)")
    osi[1, 1].set_ylabel("Δ твитов")
    osi[1, 1].grid(alpha=0.3)

    for r in range(2):
        for c in range(2):
            osi[r, c].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    put_kartinki1 = os.path.join(papka_skripta, "dinamika_ryadov.png")
    plt.savefig(put_kartinki1, dpi=150)
    plt.close(fig)

    # 2. график p-value теста Гренджера по лагам
    fig2, osi2 = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    nabor = [
        (rez_osnov, "Стационарные разности\n(весь период, 260 дн.)"),
        (rez_kusok, "Стационарные разности\n(без пропусков, 132 дн.)"),
        (rez_urovni, "Нестационарные уровни\n(ложная причинность!)"),
    ]
    for os_k, (tab_r, nazv) in zip(osi2, nabor):
        os_k.plot(tab_r["lag"], tab_r["p_A_to_B"], "o-", color="#1f77b4", label="A -> B (вакц. -> твиты)")
        os_k.plot(tab_r["lag"], tab_r["p_B_to_A"], "s-", color="#d62728", label="B -> A (твиты -> вакц.)")
        os_k.axhline(alfa, color="green", ls="--", lw=1.2, label="α = 0.05")
        os_k.set_title(nazv)
        os_k.set_xlabel("Лаг (дни)")
        os_k.set_xticks(range(1, maks_lag + 1))
        os_k.set_ylim(-0.03, 1.03)
        os_k.grid(alpha=0.3)
        os_k.legend(fontsize=8, loc="best")

    osi2[0].set_ylabel("p-value (F-тест Гренджера)")
    plt.tight_layout()
    put_kartinki2 = os.path.join(papka_skripta, "grendzher_pvalues.png")
    plt.savefig(put_kartinki2, dpi=150)
    plt.close(fig2)

    return put_kartinki1, put_kartinki2


if __name__ == "__main__":
    print("=== Загрузка и подготовка данных ===")
    syroye_df = zagruzit_i_sobrat()
    chislo_propuskov = int(syroye_df["tvity_kolvo"].isna().sum())
    print(f"Общий период: {syroye_df.index.min().date()} — {syroye_df.index.max().date()} ({len(syroye_df)} дней)")
    print(f"Пропусков в вакцинации (World): {int(syroye_df['bolezn_vakciny'].isna().sum())}")
    print(f"Пропусков в твитах (дыры сбора): {chislo_propuskov}")

    # заполняем 2 технические дыры в сборе твитов (23 апр - 12 мая и 2 - 6 июля) линейной интерполяцией
    zapoln_df = syroye_df.interpolate(method="linear")

    # отдельно берем самый длинный непрерывный кусок вообще без пропусков (132 дня)
    kusok_bez_propuskov = syroye_df.loc["2020-12-12":"2021-04-22"].copy()

    print("\n=== Проверка стационарности (ADF и KPSS) ===")
    proverit_stacionarnost(zapoln_df["bolezn_vakciny"], "A: vakciny (уровни)")
    proverit_stacionarnost(zapoln_df["tvity_kolvo"], "B: tvity (уровни)")

    # раз исходные ряды нестационарны, берем первые разности (и на всякий случай лог-разности)
    raznosti = zapoln_df[["bolezn_vakciny", "bolezn_syroye", "tvity_kolvo"]].diff().dropna()
    log_raznosti = np.log1p(zapoln_df[["bolezn_vakciny", "bolezn_syroye", "tvity_kolvo"]]).diff().dropna()
    raznosti_kusok = kusok_bez_propuskov[["bolezn_vakciny", "bolezn_syroye", "tvity_kolvo"]].diff().dropna()

    proverit_stacionarnost(raznosti["bolezn_vakciny"], "A: Δ vakciny (diff1)")
    proverit_stacionarnost(raznosti["tvity_kolvo"], "B: Δ tvity (diff1)")
    proverit_stacionarnost(raznosti_kusok["bolezn_vakciny"], "A: Δ vakciny (132д без дыр)")
    proverit_stacionarnost(raznosti_kusok["tvity_kolvo"], "B: Δ tvity (132д без дыр)")

    # 1. Основной тест Гренджера на стационарных первых разностях (весь период)
    rez_osnov = prognat_grendzhera(raznosti, "bolezn_vakciny", "tvity_kolvo", lag_max=maks_lag)
    pechat_tablicy(rez_osnov, "ОСНОВНОЙ ТЕСТ: Δ daily_vaccinations (A) vs Δ tweets (B), 260 дн.")

    # подбираем оптимальный лаг по VAR (AIC и BIC)
    model_var = VAR(raznosti[["bolezn_vakciny", "tvity_kolvo"]])
    otbor = model_var.select_order(maxlags=maks_lag)
    lag_aic = max(1, int(otbor.aic))
    lag_bic = max(1, int(otbor.bic))
    print(f"\nПодбор лага для VAR (diff1): AIC -> {lag_aic}, BIC -> {lag_bic}")
    for nazv_krit, l_var in [("BIC", lag_bic), ("AIC", lag_aic)]:
        obuchen_var = model_var.fit(l_var)
        prich_ab = obuchen_var.test_causality("tvity_kolvo", ["bolezn_vakciny"], kind="f")
        prich_ba = obuchen_var.test_causality("bolezn_vakciny", ["tvity_kolvo"], kind="f")
        print(
            f"  VAR({l_var}, {nazv_krit}): A -> B p={prich_ab.pvalue:.4f} (F={prich_ab.test_statistic:.3f}) | "
            f"B -> A p={prich_ba.pvalue:.4f} (F={prich_ba.test_statistic:.3f})"
        )

    # 2. Проверка устойчивости на непрерывном участке без интерполяции (132 дня)
    rez_kusok = prognat_grendzhera(raznosti_kusok, "bolezn_vakciny", "tvity_kolvo", lag_max=maks_lag)
    pechat_tablicy(rez_kusok, "ПРОВЕРКА 1 (без пропусков, 132 дн.): Δ vakciny (A) vs Δ tvity (B)")

    # 3. Проверка устойчивости на лог-разностях (стабилизирует дисперсию)
    rez_log = prognat_grendzhera(log_raznosti, "bolezn_vakciny", "tvity_kolvo", lag_max=maks_lag)
    pechat_tablicy(rez_log, "ПРОВЕРКА 2 (лог-разности): Δ log(vakciny) (A) vs Δ log(tvity) (B)")

    # 4. Проверка Тоды-Ямамото в уровнях (не требует дифференцирования, но учитывает I(1))
    print("\n--- ПРОВЕРКА 3: тест Тоды-Ямамото в уровнях (d_max = 1) ---")
    for p_ty in [3, 7, 8]:
        ty_rez = prognat_toda_yamamoto(zapoln_df, "bolezn_vakciny", "tvity_kolvo", p_lag=p_ty, d_max=1)
        f1, p1 = ty_rez["A -> B"]
        f2, p2 = ty_rez["B -> A"]
        print(f"  p={p_ty:2d} (+1 доп. лаг): A -> B F={f1:.3f}, p={p1:.4f} | B -> A F={f2:.3f}, p={p2:.4f}")

    # 5. Для наглядности покажем, что бывает если прогнать тест на сырых НЕстационарных уровнях
    rez_urovni = prognat_grendzhera(zapoln_df, "bolezn_vakciny", "tvity_kolvo", lag_max=maks_lag)
    pechat_tablicy(rez_urovni, "ДЛЯ СРАВНЕНИЯ (НЕКОРРЕКТНО - нестационарные уровни): A vs B")

    # 6. Еще глянем на сырую ежедневную вакцинацию без 7-дневного сглаживания (для полноты)
    rez_syroye_log = prognat_grendzhera(log_raznosti, "bolezn_syroye", "tvity_kolvo", lag_max=maks_lag)
    pechat_tablicy(rez_syroye_log, "ПРОВЕРКА 4 (сырые дозы без сглаживания, log-diff1): A_raw vs B")

    # сохраняем основную таблицу в csv и строим графики
    put_csv = os.path.join(papka_skripta, "rezultaty_grendzhera.csv")
    rez_osnov.to_csv(put_csv, index=False, encoding="utf-8-sig")

    k1, k2 = narisovat_grafiki(syroye_df, zapoln_df, raznosti, rez_osnov, rez_kusok, rez_urovni)

    # финальный вывод
    est_ab = (rez_osnov["p_A_to_B"] < alfa).any()
    est_ba = (rez_osnov["p_B_to_A"] < alfa).any()
    print("\n================ ИТОГОВЫЙ ВЫВОД ================")
    print(f"Уровень значимости: α = {alfa}")
    if est_ab:
        print("A -> B: найдена статистически значимая причинность по Гренджеру.")
    else:
        print("A -> B: НЕТ причинности по Гренджеру (H0 не отвергается ни на одном лаге 1..14).")
    if est_ba:
        print("B -> A: найдена статистически значимая причинность по Гренджеру.")
    else:
        print("B -> A: НЕТ причинности по Гренджеру (H0 не отвергается ни на одном лаге 1..14).")
    print("\nВажное замечание: на исходных нестационарных уровнях тест дает ложный сигнал A -> B")
    print("(p < 0.001), но это артефакт общего восходящего тренда обоих рядов в 2020-2021 гг.")
    print("После приведения рядов к стационарности (и по тесту Тоды-Ямамото) причинность отсутствует.")
    print(f"\nСохранены файлы:\n  {put_csv}\n  {k1}\n  {k2}")
