"""
Evaluación del diagnóstico como Detección y Diagnóstico de Fallas (FDI) basada
en residuos, con pruebas de robustez ante degradación, ruido y fallas de sensor.

Aporte propio de la tesis (no está en Kurt, 2024). El artículo construye un
intervalo al 99% y cuenta cuántos motores quedan fuera, pero el EEDB no trae
motores etiquetados como degradados: no hay forma de saber si un motor fuera de
banda es un acierto o una falsa alarma. Aquí se crean fallas sintéticas con
magnitud conocida para medir el detector como lo haría un ingeniero de control:

    residuo     r = y_medido - y_hat(x)
    umbral      |r| > z * sigma       (absoluto, el del artículo)
                |r / y_hat| > z * s   (relativo, propuesta de esta tesis)

Experimentos
    E0  Tasa de falsas alarmas (FAR) con motores sanos no vistos.
    E1  Degradación progresiva: Fuel Flow T/O * (1 + delta), delta = 0..20 %.
    E2  Ruido gaussiano en los sensores (entradas ambientales y caudalímetro).
    E3  Sesgo (deriva) de un sensor ambiental: temperatura y presión.
    E4  Curvas ROC para una degradación del 5 %.

Decisiones de método (y diferencias con el artículo)
    * Cada modelo se elige por MSE de VALIDACIÓN, no de test. El test se reserva
      para la evaluación final.
    * sigma se calibra con los residuos del bloque de VALIDACIÓN. El sigma de
      entrenamiento (el del artículo) se reporta como comparación: en modelos que
      sobreajustan (GPR exponencial) es casi cero y dispara las falsas alarmas.
    * Conjunto de evaluación "sano no visto": test de 2019 (85 motores) + los
      210 motores de la edición 2021 que NO aparecen en la de 2019. Los otros
      563 motores de 2021 ya se usaron para entrenar y no se usan aquí.

Uso:   python run_fdi_robustness.py
Salida: results/fdi/*.csv, results/fdi/salida_fdi.txt, results/figures/fdi_*.png
"""

import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eedb_data as D
from gpr import GaussianProcessRegressor
from metrics import all_metrics
from mlp import MultilayerPerceptron
from splits import MinMaxScaler, Standardizer, divide_random
from svr import SupportVectorRegressor

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "results", "fdi")
FIG_DIR = os.path.join(ROOT, "results", "figures")
SEED = 0
Z_99 = 2.58
N_MONTE_CARLO = 200

# Índices de columnas de entrada (orden de eedb_data.COLUMNS).
I_BARO, I_TEMP, I_HUM = 4, 5, 6

# Incertidumbre supuesta de los sensores (1 sigma). Son valores típicos de
# instrumentación de banco de pruebas; se usan como escala, y el experimento E2
# los multiplica por k = 0, 1, 2 y 4 para ver la sensibilidad.
SENSOR_SIGMA = {
    "temp_K": 0.5,          # termopar / RTD de aire de entrada
    "baro_kPa": 0.1,        # barómetro
    "hum_rel": 0.05,        # higrómetro, 5 % relativo
    "fuel_rel": 0.005,      # caudalímetro de combustible, 0.5 % relativo
}

_lines = []


def say(text=""):
    print(text)
    _lines.append(text)


def rule(title):
    say()
    say("=" * 78)
    say(title)
    say("=" * 78)


def write_csv(name, header, rows):
    with open(os.path.join(OUT_DIR, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------------------
# Modelos (mismas implementaciones desde cero que run_replication.py)
# ---------------------------------------------------------------------------

class Model:
    """Envuelve un regresor con su propio escalado de entradas/salida."""

    def __init__(self, name, predict):
        self.name = name
        self._predict = predict

    def predict(self, X):
        return self._predict(X)


def train_models(X, y, blocks):
    tr, va = blocks["train"], blocks["validation"]
    models = []

    # GPR exponencial (el mejor GPR del artículo y de la réplica).
    std = Standardizer().fit(X[tr])
    t0 = time.time()
    gpr = GaussianProcessRegressor("exponential").fit(
        std.transform(X[tr]), y[tr], restarts=2, seed=SEED)
    say(f"  GPR exponencial ajustado en {time.time() - t0:.1f} s")
    models.append(Model("GPR exponencial", lambda Z, m=gpr, s=std: m.predict(s.transform(Z))))

    # SVM cuadrática (la mejor SVM del artículo y de la réplica).
    t0 = time.time()
    svm = SupportVectorRegressor(degree=2).fit(std.transform(X[tr]), y[tr])
    say(f"  SVM cuadratica ajustada en {time.time() - t0:.1f} s")
    models.append(Model("SVM cuadratica", lambda Z, m=svm, s=std: m.predict(s.transform(Z))))

    # MLP 7-10-8-4-3-1 con Levenberg-Marquardt. Se entrenan 3 semillas y se
    # elige por MSE de VALIDACIÓN (el artículo elige por test).
    xs = MinMaxScaler().fit(X[tr])
    ys = MinMaxScaler().fit(y[tr].reshape(-1, 1))
    Xs, ysc = xs.transform(X), ys.transform(y.reshape(-1, 1)).ravel()
    best, best_val = None, np.inf
    t0 = time.time()
    for seed in (1, 2, 3):
        net = MultilayerPerceptron(D.N_FEATURES, seed=seed)
        net.train_lm(Xs[tr], ysc[tr], Xs[va], ysc[va], epochs=1000)
        val = float(np.mean((net.predict(Xs[va]) - ysc[va]) ** 2))
        if val < best_val:
            best, best_val = net, val
    say(f"  MLP (trainlm, 3 semillas) ajustado en {time.time() - t0:.1f} s")
    models.append(Model(
        "MLP trainlm",
        lambda Z, n=best, a=xs, b=ys: b.inverse_transform(
            n.predict(a.transform(Z)).reshape(-1, 1)).ravel()))
    return models


# ---------------------------------------------------------------------------
# Detector por residuos
# ---------------------------------------------------------------------------

class ResidualDetector:
    """
    Generador de residuos + umbral.

    mode="abs": r = y - y_hat,          alarma si |r| > z * sigma   (artículo)
    mode="rel": r = (y - y_hat)/y_hat,  alarma si |r| > z * sigma_rel
    """

    def __init__(self, model, mode="abs", z=Z_99):
        self.model, self.mode, self.z = model, mode, z
        self.sigma = None

    def residual(self, X, y):
        y_hat = self.model.predict(X)
        r = y - y_hat
        return r / y_hat if self.mode == "rel" else r

    def calibrate(self, X, y, robust=False):
        r = self.residual(X, y)
        if robust:
            # 1.4826 * MAD: estimador de sigma insensible a residuos atípicos.
            self.sigma = float(1.4826 * np.median(np.abs(r - np.median(r))))
        else:
            self.sigma = float(np.std(r, ddof=1))
        return self

    def score(self, X, y):
        """|r| / sigma : el detector alarma cuando supera z."""
        return np.abs(self.residual(X, y)) / self.sigma

    def alarm(self, X, y, z=None):
        return self.score(X, y) > (self.z if z is None else z)


# ---------------------------------------------------------------------------
# Experimentos
# ---------------------------------------------------------------------------

def degrade(y, delta):
    """Degradación: el motor consume (1+delta) veces el combustible nominal."""
    return y * (1.0 + delta)


def add_sensor_noise(X, y, k, rng):
    """Ruido gaussiano en sensores ambientales y caudalímetro, escala k."""
    Xn, yn = X.copy(), y.copy()
    if k == 0:
        return Xn, yn
    n = len(y)
    Xn[:, I_TEMP] += rng.normal(0, k * SENSOR_SIGMA["temp_K"], n)
    Xn[:, I_BARO] += rng.normal(0, k * SENSOR_SIGMA["baro_kPa"], n)
    Xn[:, I_HUM] *= 1 + rng.normal(0, k * SENSOR_SIGMA["hum_rel"], n)
    yn *= 1 + rng.normal(0, k * SENSOR_SIGMA["fuel_rel"], n)
    return Xn, yn


def roc_auc(score_healthy, score_faulty):
    """AUC = P(score_falla > score_sano) (estadístico de Mann-Whitney)."""
    a = np.asarray(score_faulty)[:, None]
    b = np.asarray(score_healthy)[None, :]
    return float(np.mean(a > b) + 0.5 * np.mean(a == b))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    rule("DATOS Y CONJUNTO DE EVALUACION")
    m19, u19 = D.load_2019()
    m21, u21 = D.load_2021()
    X, y = D.split_xy(m19)
    tr, va, te = divide_random(len(y), seed=SEED)
    blocks = {"train": tr, "validation": va, "test": te}

    seen = set(u19)
    new21 = np.array([i for i, u in enumerate(u21) if u not in seen])
    X21, y21 = D.split_xy(m21)
    X_eval = np.vstack([X[te], X21[new21]])
    y_eval = np.concatenate([y[te], y21[new21]])
    say(f"EEDB 2019: {len(y)} motores -> {len(tr)} entrenamiento, {len(va)} validacion, "
        f"{len(te)} test")
    say(f"EEDB 2021: {len(y21)} motores, de los cuales {len(y21) - len(new21)} ya estan "
        f"en 2019 y {len(new21)} son nuevos")
    say(f"Conjunto sano no visto para evaluar el detector: {len(y_eval)} motores "
        f"(test 2019 + nuevos 2021)")

    rule("ENTRENAMIENTO")
    models = train_models(X, y, blocks)

    # ---------------------------------------------------------------- E0 --
    rule("E0. FALSAS ALARMAS CON MOTORES SANOS (z = 2.58, nominal 1 %)")
    say("sigma calibrado con entrenamiento (como el articulo) vs con validacion.")
    say("FAR desglosada: test 2019 / motores nuevos 2021. sigma robusta = 1.4826*MAD.")
    say(f"{'Modelo':<18}{'Res.':<5}{'sig train':>10}{'FAR':>7}{'sig valid':>10}{'FAR':>7}"
        f"{'(19 / 21)':>14}{'sig MAD':>9}{'FAR':>7}{'MAPE%':>7}")
    rows = []
    detectors = {}
    n_te = len(te)
    for model in models:
        mape = all_metrics(y_eval, model.predict(X_eval))["MAPE"]
        for mode in ("abs", "rel"):
            scale = 1 if mode == "abs" else 100
            d_tr = ResidualDetector(model, mode).calibrate(X[tr], y[tr])
            d_va = ResidualDetector(model, mode).calibrate(X[va], y[va])
            d_mad = ResidualDetector(model, mode).calibrate(X[va], y[va], robust=True)
            far_tr = d_tr.alarm(X_eval, y_eval).mean() * 100
            alarms_va = d_va.alarm(X_eval, y_eval)
            far_va = alarms_va.mean() * 100
            far_19, far_21 = alarms_va[:n_te].mean() * 100, alarms_va[n_te:].mean() * 100
            far_mad = d_mad.alarm(X_eval, y_eval).mean() * 100
            say(f"{model.name:<18}{mode:<5}{d_tr.sigma * scale:>10.3g}{far_tr:>6.1f}%"
                f"{d_va.sigma * scale:>10.3g}{far_va:>6.1f}%"
                f"{far_19:>7.1f}/{far_21:<5.1f}{d_mad.sigma * scale:>9.3g}{far_mad:>6.1f}%"
                f"{mape:>7.2f}")
            rows.append([model.name, mode, "kg/s" if mode == "abs" else "%",
                         d_tr.sigma * scale, far_tr, d_va.sigma * scale, far_va,
                         far_19, far_21, d_mad.sigma * scale, far_mad, mape])
            detectors[(model.name, mode)] = d_va
    write_csv("e0_falsas_alarmas.csv",
              ["modelo", "residuo", "unidad_sigma", "sigma_train", "FAR_train_%",
               "sigma_val", "FAR_val_%", "FAR_val_test2019_%", "FAR_val_nuevos2021_%",
               "sigma_MAD", "FAR_MAD_%", "MAPE_eval_%"], rows)

    # ---------------------------------------------------------------- E1 --
    rule("E1. DEGRADACION PROGRESIVA DEL FUEL FLOW T/O (sigma de validacion)")
    deltas = np.arange(0, 21) / 100.0
    curves = {}
    rows = []
    for key, det in detectors.items():
        pd_ = np.array([det.alarm(X_eval, degrade(y_eval, d)).mean() for d in deltas])
        curves[key] = pd_
        for d, p in zip(deltas, pd_):
            rows.append([key[0], key[1], round(d * 100), p * 100])
    write_csv("e1_degradacion.csv", ["modelo", "residuo", "degradacion_%",
                                     "deteccion_%"], rows)

    def first_above(curve, level):
        idx = np.where(curve >= level)[0]
        return f"{deltas[idx[0]] * 100:.0f} %" if len(idx) else "> 20 %"

    say(f"{'Modelo':<18}{'Residuo':<9}{'Pd 2%':>8}{'Pd 5%':>8}{'Pd 10%':>8}"
        f"{'delta Pd>=50%':>15}{'delta Pd>=90%':>15}")
    summary_e1 = []
    for (name, mode), c in curves.items():
        say(f"{name:<18}{mode:<9}{c[2] * 100:>7.1f}%{c[5] * 100:>7.1f}%"
            f"{c[10] * 100:>7.1f}%{first_above(c, .5):>15}{first_above(c, .9):>15}")
        summary_e1.append([name, mode, c[2] * 100, c[5] * 100, c[10] * 100,
                           first_above(c, .5), first_above(c, .9)])
    write_csv("e1_resumen.csv", ["modelo", "residuo", "Pd_2%", "Pd_5%", "Pd_10%",
                                 "delta_Pd50", "delta_Pd90"], summary_e1)

    # Detección por tamaño de motor (residuo absoluto vs relativo, MLP).
    say("\nDeteccion de una degradacion del 5 % por tamano de motor (MLP):")
    bins = [(0, 1.0, "pequeno  (<1 kg/s)"), (1.0, 2.0, "mediano (1-2 kg/s)"),
            (2.0, 99, "grande   (>2 kg/s)")]
    rows = []
    for lo, hi, label in bins:
        mask = (y_eval >= lo) & (y_eval < hi)
        line = f"  {label:<20} n={mask.sum():>4}"
        for mode in ("abs", "rel"):
            det = detectors[("MLP trainlm", mode)]
            p = det.alarm(X_eval[mask], degrade(y_eval[mask], 0.05)).mean() * 100
            line += f"   {mode}: {p:5.1f}%"
            rows.append([label.strip(), int(mask.sum()), mode, p])
        say(line)
    write_csv("e1_por_tamano.csv", ["tamano", "n", "residuo", "deteccion_5%"], rows)

    # ---------------------------------------------------------------- E2 --
    rule(f"E2. RUIDO EN SENSORES (Monte Carlo, {N_MONTE_CARLO} repeticiones)")
    say("Sigma base: T=%.1f K, p=%.1f kPa, humedad=%.0f %% rel, caudal=%.1f %% rel"
        % (SENSOR_SIGMA["temp_K"], SENSOR_SIGMA["baro_kPa"],
           SENSOR_SIGMA["hum_rel"] * 100, SENSOR_SIGMA["fuel_rel"] * 100))
    say(f"{'Modelo':<18}{'Residuo':<9}{'k':>4}{'FAR':>9}{'Pd 5%':>9}{'Pd 10%':>9}")
    rows = []
    for key, det in detectors.items():
        for k in (0, 1, 2, 4):
            reps = 1 if k == 0 else N_MONTE_CARLO
            far, pd5, pd10 = [], [], []
            for _ in range(reps):
                Xn, yn = add_sensor_noise(X_eval, y_eval, k, rng)
                far.append(det.alarm(Xn, yn).mean())
                pd5.append(det.alarm(Xn, degrade(yn, 0.05)).mean())
                pd10.append(det.alarm(Xn, degrade(yn, 0.10)).mean())
            r = [np.mean(far) * 100, np.mean(pd5) * 100, np.mean(pd10) * 100]
            say(f"{key[0]:<18}{key[1]:<9}{k:>4}{r[0]:>8.1f}%{r[1]:>8.1f}%{r[2]:>8.1f}%")
            rows.append([key[0], key[1], k] + r)
    write_csv("e2_ruido.csv", ["modelo", "residuo", "k", "FAR_%", "Pd_5%", "Pd_10%"], rows)

    # ---------------------------------------------------------------- E3 --
    rule("E3. SESGO DE UN SENSOR AMBIENTAL (falla de sensor, motor sano)")
    say("Falsas alarmas cuando el sensor reporta un valor desplazado.")
    temp_bias = [0, 2, 5, 10, 15, 20]
    baro_bias = [0, 1, 2, 5, 10]
    rows = []
    for key, det in detectors.items():
        line_t = f"{key[0]:<18}{key[1]:<5} T sesgo (K) -> "
        for b in temp_bias:
            Xb = X_eval.copy()
            Xb[:, I_TEMP] += b
            far = det.alarm(Xb, y_eval).mean() * 100
            line_t += f"{b:>3}:{far:5.1f}% "
            rows.append([key[0], key[1], "temperatura_K", b, far])
        say(line_t)
        line_p = f"{'':<18}{'':<5} p sesgo (kPa)-> "
        for b in baro_bias:
            Xb = X_eval.copy()
            Xb[:, I_BARO] += b
            far = det.alarm(Xb, y_eval).mean() * 100
            line_p += f"{b:>3}:{far:5.1f}% "
            rows.append([key[0], key[1], "presion_kPa", b, far])
        say(line_p)
    write_csv("e3_sesgo_sensor.csv", ["modelo", "residuo", "sensor", "sesgo", "FAR_%"], rows)

    # ---------------------------------------------------------------- E4 --
    rule("E4. CURVAS ROC PARA UNA DEGRADACION DEL 5 %")
    rocs = {}
    rows = []
    z_grid = np.linspace(0, 12, 601)
    say("AUC y deteccion con el umbral que da 5 % de falsas alarmas (comparacion")
    say("justa: todos los detectores operan con la misma FAR).")
    say(f"{'Modelo':<18}{'Res.':<5}{'AUC 2%':>8}{'AUC 5%':>8}{'AUC 10%':>9}"
        f"{'Pd 5%@FAR5':>12}{'Pd 10%@FAR5':>13}")
    for key, det in detectors.items():
        s0 = det.score(X_eval, y_eval)
        z5 = np.quantile(s0, 0.95)          # umbral con FAR = 5 %
        aucs, pds = [], {}
        for d in (0.02, 0.05, 0.10):
            s1 = det.score(X_eval, degrade(y_eval, d))
            aucs.append(roc_auc(s0, s1))
            pds[d] = (s1 > z5).mean() * 100
            if d == 0.05:
                fpr = np.array([(s0 > z).mean() for z in z_grid])
                tpr = np.array([(s1 > z).mean() for z in z_grid])
                rocs[key] = (fpr, tpr, aucs[-1])
        say(f"{key[0]:<18}{key[1]:<5}{aucs[0]:>8.3f}{aucs[1]:>8.3f}{aucs[2]:>9.3f}"
            f"{pds[0.05]:>11.1f}%{pds[0.10]:>12.1f}%")
        rows.append([key[0], key[1]] + aucs + [pds[0.05], pds[0.10]])
    write_csv("e4_auc.csv", ["modelo", "residuo", "AUC_2%", "AUC_5%", "AUC_10%",
                             "Pd_5%_FAR5", "Pd_10%_FAR5"], rows)

    # ------------------------------------------------------------ figuras --
    colors = {"GPR exponencial": "tab:blue", "SVM cuadratica": "tab:orange",
              "MLP trainlm": "tab:green"}
    styles = {"abs": "--", "rel": "-"}

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for (name, mode), c in curves.items():
        ax.plot(deltas * 100, c * 100, styles[mode], color=colors[name],
                label=f"{name} ({'absoluto' if mode == 'abs' else 'relativo'})")
    ax.axhline(90, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Degradación simulada del Fuel Flow T/O (%)")
    ax.set_ylabel("Motores detectados (%)")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 101)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fdi_degradacion.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    for (name, mode), (fpr, tpr, auc) in rocs.items():
        ax.plot(fpr * 100, tpr * 100, styles[mode], color=colors[name],
                label=f"{name} ({mode}), AUC={auc:.3f}")
    ax.plot([0, 100], [0, 100], color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Tasa de falsas alarmas (%)")
    ax.set_ylabel("Tasa de detección (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fdi_roc.png"), dpi=200)
    plt.close(fig)

    # Residuo del MLP en el conjunto sano vs degradado 5 %.
    det = detectors[("MLP trainlm", "rel")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    r0 = det.residual(X_eval, y_eval) * 100
    r5 = det.residual(X_eval, degrade(y_eval, 0.05)) * 100
    idx = np.arange(len(y_eval))
    ax.scatter(idx, r0, s=8, color="tab:green", label="sano")
    ax.scatter(idx, r5, s=8, color="tab:red", marker="x", label="degradado 5 %")
    lim = Z_99 * det.sigma * 100
    ax.axhline(lim, color="k", lw=1)
    ax.axhline(-lim, color="k", lw=1, label=f"umbral ±{lim:.1f} %")
    ax.set_xlabel("Motor (conjunto sano no visto)")
    ax.set_ylabel("Residuo relativo (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fdi_residuo_mlp.png"), dpi=200)
    plt.close(fig)

    say("\nFiguras: results/figures/fdi_degradacion.png, fdi_roc.png, fdi_residuo_mlp.png")
    with open(os.path.join(OUT_DIR, "salida_fdi.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(_lines))


if __name__ == "__main__":
    main()
