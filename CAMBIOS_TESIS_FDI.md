# Cambios propuestos a la tesis: detección de fallas (FDI) y pruebas de robustez

Este documento reúne los cambios propuestos para la tesis. **La tesis no se modificó**: ni en el repo ni en Overleaf. Cada sección de abajo dice en qué archivo va el texto y trae el LaTeX listo para pegar.

- Código nuevo: [`run_fdi_robustness.py`](run_fdi_robustness.py) (usa los mismos modelos desde cero de `src/`).
- Resultados: [`results/fdi/salida_fdi.txt`](results/fdi/salida_fdi.txt) y los CSV de `results/fdi/`.
- Figuras: `results/figures/fdi_degradacion.png`, `fdi_roc.png`, `fdi_residuo_mlp.png`.
- Ejecución: `python run_fdi_robustness.py` (unos 80 s; casi todo es el ajuste del GPR).

El LaTeX de abajo ya se probó: con estos cambios la tesis compila con `latexmk` sin errores ni referencias rotas (47 páginas).

---

## 1. Resumen de lo que se encontró

1. **El artículo valida con motores que ya usó para entrenar.** De los 773 motores de la edición 2021, 563 ya están en la de 2019 con el mismo identificador. Solo 210 son nuevos. Para evaluar el detector se usaron 295 motores sanos no vistos: los 85 del bloque de prueba de 2019 y los 210 nuevos de 2021.
2. **La σ de entrenamiento (criterio del artículo) no sirve para el GPR.** El GPR exponencial casi interpola el entrenamiento (σ = 3.1×10⁻⁵ kg/s) y marca el 50 % de los motores sanos. Con la σ de validación la tasa de falsas alarmas (FAR) baja a 0.7 %.
3. **El detector del artículo (MLP, residuo absoluto) tiene una FAR del 6.4 %**, seis veces la nominal del 1 %. Los residuos no son gaussianos: tienen colas pesadas.
4. **Con el umbral 2.58σ, ningún detector ve de forma confiable una degradación del 2–5 %.** El mejor caso (MLP absoluto) detecta el 50 % de los motores con un 12 % de degradación.
5. **El umbral absoluto favorece a los motores grandes.** Con un 5 % de degradación, el MLP detecta el 52.6 % de los motores grandes (>2 kg/s) y el 2.4 % de los pequeños (<1 kg/s).
6. **El mejor regresor no es el mejor detector.** Por AUC, el GPR exponencial es el mejor detector en todos los casos (AUC 0.915 con 5 % de degradación; 94.6 % de detección con 10 % de degradación a FAR = 5 %). El MLP, el mejor regresor del artículo, tiene AUC 0.72.
7. **El ruido de los sensores casi no importa.** Con 4 veces el ruido base, la FAR sube como máximo 2.4 puntos. Lo que limita el detector es el error del modelo, no la instrumentación.
8. **Un sesgo del barómetro sí produce falsas alarmas.** Un sesgo de 5 kPa lleva la FAR al 22–61 % en la mayoría de los detectores. Un sesgo de temperatura de 10 K casi no afecta. Esto justifica una etapa de aislamiento (validar el sensor de presión) como trabajo futuro.

### Limitaciones que conviene declarar en la tesis

- Las fallas son **sintéticas** (Fuel Flow × (1+δ)). El EEDB no trae motores degradados reales.
- Las entradas del EEDB son datos de diseño y del banco de certificación, no mediciones de vuelo. El diagrama con FADEC es la **integración propuesta**, no algo validado en vuelo.
- La detección a FAR = 5 % (tabla E4) usa un umbral fijado con los mismos motores sanos de la evaluación, así que es optimista. Sirve para comparar modelos, no como cifra de operación.
- La desviación del ruido de cada sensor es un valor supuesto (típico de banco de pruebas), no tomado de una norma.

---

## 2. Otros puntos detectados (no se cambiaron)

- **La Metodología describe una implementación con `scikit-learn`** (`MLPRegressor`, `SVR`, `GaussianProcessRegressor`, `RANDOM_STATE = 42`, edición 31 del EEDB). El código real de `src/` está hecho desde cero con NumPy, usa las ediciones 2019 y 2021, Levenberg–Marquardt propio y `SEED = 0`. Conviene alinear el capítulo con el código real antes de entregar.
- **El modelo se elige por MSE de prueba** (igual que el artículo). Para la tesis es mejor elegir por validación y dejar la prueba para la evaluación final. El script FDI ya lo hace así para el MLP.
- **Falta la sección de Antecedentes.** El documento no tiene un capítulo o sección de antecedentes, y el capítulo 2 (Estado del arte) sigue con el texto de la plantilla. **Pendiente:** hacer la búsqueda bibliográfica para Antecedentes y aprovecharla para ver qué más se ha hecho de forma similar. Líneas de búsqueda sugeridas:
  - Predicción de consumo de combustible o de desempeño de motores con aprendizaje automático sobre el ICAO EEDB (trabajos que citan a Kurt, 2024).
  - Monitoreo de la salud del motor (EHM) y diagnóstico de gas path con modelos basados en datos.
  - Detección de fallas basada en residuos (FDI) con modelos aprendidos: GPR, SVM y redes neuronales como generadores de residuos.
  - Detección de degradación por ensuciamiento o erosión del compresor a partir del flujo de combustible o de la EGT.
  - Validación de sensores y redundancia analítica en motores turbofán (relacionado con el hallazgo del sesgo del barómetro).

  Con esa búsqueda se puede situar el aporte propio (evaluación del detector con fallas simuladas, FAR, curvas ROC y robustez ante sensores) frente a lo que ya existe.
- **La versión de Overleaf está detrás del repo** en Introducción, Resumen, Glosario y otros capítulos (en Overleaf siguen con el texto de la plantilla). Marco teórico, Metodología, Objetivos y la bibliografía sí coinciden.

---

## 3. Cambios en LaTeX

### 3.1 Preámbulo (`main.tex` en el repo, `Ejemplo.tex` en Overleaf)

Agregar después de `\usepackage{float}` (lo necesita el diagrama de bloques):

```latex
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,fit,backgrounds}
```

### 3.2 Bibliografía (`bibliografia.bib`)

Agregar al final:

```bibtex
@book{Isermann2006,
  author    = {Isermann, Rolf},
  title     = {Fault-Diagnosis Systems: An Introduction from Fault Detection to Fault Tolerance},
  publisher = {Springer},
  address   = {Berlin, Heidelberg},
  year      = {2006},
  doi       = {10.1007/3-540-30368-5}
}

@book{ChenPatton1999,
  author    = {Chen, Jie and Patton, Ron J.},
  title     = {Robust Model-Based Fault Diagnosis for Dynamic Systems},
  publisher = {Springer},
  address   = {Boston, MA},
  year      = {1999},
  doi       = {10.1007/978-1-4615-5149-2}
}

@article{Fawcett2006,
  author  = {Fawcett, Tom},
  title   = {An introduction to {ROC} analysis},
  journal = {Pattern Recognition Letters},
  year    = {2006},
  volume  = {27},
  number  = {8},
  pages   = {861--874},
  doi     = {10.1016/j.patrec.2005.10.010}
}
```

### 3.3 Objetivos (`Docs/5_Objetivos.tex`)

Agregar este punto después de «Validar la detección de anomalías»:

```latex
    \item \textbf{Evaluar el detector como sistema de detección de fallas:} El trabajo formula el diagnóstico como un esquema de detección de fallas basado en residuos (FDI). Con fallas simuladas de magnitud conocida, el trabajo mide la tasa de falsas alarmas, la probabilidad de detección en función de la degradación y la robustez ante ruido y sesgo de los sensores.
```

### 3.4 Marco teórico (`Docs/3_MarcoTeorico.tex`)

Agregar al final del capítulo, después de la sección de intervalos de confianza. Incluye el diagrama de bloques en TikZ (sensores → FADEC → EHM → modelo → residuo → umbral → alarma).

```latex
\section{El diagnóstico como detección de fallas basada en residuos}
\label{sec:fdi}

El mecanismo de la Sección~\ref{sec:intervalos} tiene la estructura de un esquema clásico de la teoría de control: la detección y el aislamiento de fallas (\textit{Fault Detection and Isolation}, FDI) basada en modelos~\cite{Isermann2006,ChenPatton1999}. Esta sección usa la terminología de FDI para describir el sistema. Esta terminología permite evaluar el detector con criterios cuantitativos de ingeniería de control y no solo con las métricas de regresión.

\subsection{Generación del residuo}

Un esquema FDI tiene dos etapas. La primera etapa es la \textbf{generación del residuo}. Un modelo del comportamiento nominal del sistema predice la salida esperada $\hat{y}$ a partir de las entradas medidas $\mathbf{x}$. El residuo es la diferencia entre la salida medida y la salida esperada:

\begin{equation}
r = y - \hat{y}(\mathbf{x}).
\label{eq:residuo}
\end{equation}

Si el sistema no tiene falla, el residuo se aproxima a cero y solo contiene el error del modelo y el ruido de medición. Si el sistema tiene una falla, el residuo se aleja de cero. En este trabajo, el modelo nominal es el regresor de aprendizaje automático (GPR, SVM o MLP). La salida es el \textit{Fuel Flow T/O}. Por esta razón, el esquema es un \textbf{generador de residuos basado en datos} (\textit{data-driven residual generator}): el modelo nominal se aprende de los datos y no se deduce de las ecuaciones termodinámicas del motor.

Este trabajo también define un residuo relativo:

\begin{equation}
r_{rel} = \frac{y - \hat{y}(\mathbf{x})}{\hat{y}(\mathbf{x})}.
\label{eq:residuo_relativo}
\end{equation}

Una degradación del motor aumenta el consumo de combustible en una proporción, no en una cantidad fija de kg/s. Un aumento del 5\% en un motor grande (3~kg/s) equivale a 0.15~kg/s. El mismo aumento en un motor pequeño (0.3~kg/s) equivale a 0.015~kg/s. El residuo absoluto de la Ecuación~\eqref{eq:residuo} trata de forma distinta estos dos casos. El residuo relativo los trata igual.

\subsection{Evaluación del residuo y umbral de decisión}

La segunda etapa es la \textbf{evaluación del residuo}. Una regla de decisión compara el residuo con un umbral $J_{th}$ y genera una alarma:

\begin{equation}
\text{alarma} =
\begin{cases}
1 & \text{si } |r| > J_{th}, \\
0 & \text{si } |r| \le J_{th}.
\end{cases}
\label{eq:regla_decision}
\end{equation}

El intervalo de confianza de la Ecuación~\eqref{eq:intervalo_confianza_teorico} es un caso particular de esta regla, con $J_{th} = z_{\alpha/2}\,\sigma$. El valor de $z_{\alpha/2}$ fija el compromiso entre dos tipos de error:

\begin{itemize}
    \item \textbf{Falsa alarma} (falso positivo): el detector marca un motor sano como degradado. La tasa de falsas alarmas (FAR) es la fracción de motores sanos con alarma. Si los residuos son gaussianos y $\sigma$ está bien estimada, un umbral al 99\% da una FAR del 1\%.
    \item \textbf{Falla no detectada} (falso negativo): el detector no marca un motor degradado. La probabilidad de detección $P_d$ es la fracción de motores degradados con alarma.
\end{itemize}

Un umbral alto reduce la FAR pero también reduce $P_d$. La curva ROC (\textit{Receiver Operating Characteristic}) muestra este compromiso para todos los umbrales posibles~\cite{Fawcett2006}. El área bajo la curva (AUC) resume la capacidad del detector en un solo número. Un AUC de 0.5 indica un detector equivalente al azar. Un AUC de 1 indica un detector perfecto. El AUC no depende del umbral elegido. Por esta razón, el AUC permite comparar modelos con dispersiones de residuo distintas.

La estimación de $\sigma$ es crítica. Si $\sigma$ se calcula con los residuos de entrenamiento, un modelo con sobreajuste da una $\sigma$ demasiado pequeña. El umbral resultante es demasiado estrecho y la FAR real es mucho mayor que la nominal. La práctica de FDI calibra el umbral con datos que el modelo no usó para su ajuste~\cite{Isermann2006}.

\subsection{Ubicación del detector en la arquitectura del motor}

La Figura~\ref{fig:fdi_arquitectura} muestra cómo se integraría el detector en la arquitectura de monitoreo de un motor turbofán. Los sensores del motor y del ambiente alimentan a la unidad de control digital del motor (\textit{Full Authority Digital Engine Control}, FADEC). El FADEC regula el empuje con el flujo de combustible. Los datos de las mediciones pasan al sistema de monitoreo de la salud del motor (\textit{Engine Health Monitoring}, EHM). El detector de este trabajo funcionaría dentro del EHM. El detector no actúa sobre el control. El detector solo genera una alarma para el mantenimiento.

\begin{figure}[H]
\centering
\begin{tikzpicture}[
    font=\footnotesize,
    blk/.style={draw, rounded corners=2pt, align=center, minimum height=9mm, minimum width=20mm, fill=white},
    sig/.style={-{Latex[length=2mm]}, thick},
    node distance=6mm and 8mm]
  % Motor, sensores y control
  \node[blk, fill=gray!15] (motor) {Motor\\turbofán};
  \node[blk, right=of motor] (sens) {Sensores\\$T_{amb}$, $p_{amb}$, $H$\\caudalímetro};
  \node[blk, above=10mm of sens] (fadec) {FADEC\\(control)};
  % Detector
  \node[blk, right=10mm of sens, fill=blue!8] (modelo) {Modelo nominal\\GPR / SVM / MLP\\$\hat{y}(\mathbf{x})$};
  \node[draw, circle, inner sep=1pt, right=7mm of modelo] (suma) {$\Sigma$};
  \node[blk, right=7mm of suma, fill=orange!12] (eval) {Evaluación\\$|r| > J_{th}$};
  \node[blk, below=of eval, fill=red!10] (alarma) {Alarma de\\mantenimiento};
  % Conexiones
  \draw[sig] (motor) -- (sens);
  \draw[sig] (sens) -- node[right]{datos} (fadec);
  \draw[sig] (fadec.west) -| node[pos=0.3, above]{combustible} (motor.north);
  \draw[sig] (sens) -- node[above]{$\mathbf{x}$} (modelo);
  \draw[sig] (modelo) -- node[above]{$\hat{y}$} node[below, pos=0.85]{$-$} (suma);
  \draw[sig] (sens.south) -- ++(0,-10mm) -| node[pos=0.8, left]{$y$} node[pos=0.97, right]{$+$} (suma.south);
  \draw[sig] (suma) -- node[above]{$r$} (eval);
  \draw[sig] (eval) -- (alarma);
  % Marco del EHM
  \begin{scope}[on background layer]
    \node[draw, dashed, rounded corners, inner sep=3mm, fit=(modelo)(suma)(eval)(alarma),
          label={[font=\footnotesize]above:Monitoreo de la salud del motor (EHM)}] {};
  \end{scope}
\end{tikzpicture}
\caption{Esquema FDI basado en residuos dentro de la arquitectura de monitoreo del motor. El modelo nominal genera el residuo $r = y - \hat{y}$ y la evaluación lo compara con el umbral $J_{th} = z_{\alpha/2}\,\sigma$. La figura muestra la integración propuesta; este trabajo valida el detector con datos de certificación y no con datos de vuelo.}
\label{fig:fdi_arquitectura}
\end{figure}

Las entradas del EEDB no son mediciones de vuelo. Son variables de diseño (tipo de motor, relación de derivación, relación de presión y empuje nominal) y las condiciones ambientales del banco de pruebas de certificación. Por esta razón, este trabajo no valida el detector en vuelo. Este trabajo valida el principio del detector: un modelo aprendido de una flota de motores sanos detecta un motor cuyo consumo se aleja del consumo esperado para su diseño. La Sección~\ref{sec:met_fdi} describe cómo se evalúa el detector con fallas simuladas.
```

### 3.5 Metodología (`Docs/5.1_Metodologia.tex`; en Overleaf `Docs/5.1_Metodología.tex`)

Agregar al final del capítulo:

```latex
\section{Evaluación del detector ante fallas simuladas}
\label{sec:met_fdi}

El EEDB no contiene motores etiquetados como degradados. Por esta razón, un motor fuera del intervalo de confianza no se puede clasificar como acierto o como falsa alarma. Esta sección describe un protocolo propio para medir el detector de la Sección~\ref{sec:fdi}. El protocolo crea fallas sintéticas de magnitud conocida en motores sanos. Así, el resultado correcto de cada caso es conocido. El script \texttt{run\_fdi\_robustness.py} implementa el protocolo con los mismos modelos de la réplica.

\subsection{Modelos y calibración del umbral}

El protocolo evalúa el mejor modelo de cada familia: el GPR con kernel exponencial, la SVM cuadrática y el MLP 7-10-8-4-3-1 entrenado con Levenberg--Marquardt. Cada modelo usa la partición 70/15/15 de la edición 2019. El protocolo tiene dos diferencias con el artículo:

\begin{enumerate}
    \item El MLP se elige por el MSE de \textbf{validación}, no por el MSE de prueba. El conjunto de prueba queda reservado para la evaluación final.
    \item La desviación $\sigma$ del umbral se calcula con los residuos del bloque de \textbf{validación}. El artículo usa los residuos de entrenamiento. El protocolo reporta las dos versiones para comparar.
\end{enumerate}

El protocolo usa dos tipos de residuo: el absoluto (Ecuación~\eqref{eq:residuo}) y el relativo (Ecuación~\eqref{eq:residuo_relativo}). El umbral es $J_{th} = 2.58\,\sigma$ (99\%).

\subsection{Conjunto de motores sanos no vistos}

La edición 2021 del EEDB tiene 773 motores. De estos, 563 motores ya están en la edición 2019 con el mismo identificador. Solo 210 motores son nuevos. El artículo usa los 773 motores para validar el modelo. Sin embargo, 563 de esos motores ya contribuyeron al entrenamiento. El protocolo de esta tesis evita esta fuga de información. El conjunto de evaluación tiene 295 motores: los 85 motores del bloque de prueba de 2019 y los 210 motores nuevos de 2021. El protocolo supone que estos motores están sanos.

\subsection{Experimentos}

\begin{description}
    \item[E0. Falsas alarmas.] El detector se aplica a los 295 motores sanos. La FAR medida se compara con la FAR nominal del 1\%.
    \item[E1. Degradación progresiva.] El \textit{Fuel Flow T/O} medido de cada motor se multiplica por $(1+\delta)$, con $\delta$ de 0\% a 20\% en pasos de 1\%. Este aumento simula un motor que consume más combustible para el mismo empuje, por ensuciamiento o erosión. El experimento mide $P_d$ para cada $\delta$ y la degradación mínima con $P_d \ge 50\%$.
    \item[E2. Ruido en los sensores.] El experimento agrega ruido gaussiano a las mediciones. La Tabla~\ref{tab:sigma_sensores} muestra la desviación base de cada sensor. La desviación se multiplica por un factor $k \in \{0, 1, 2, 4\}$. Cada caso se repite 200 veces (Monte Carlo). El experimento mide la FAR y $P_d$ para $\delta = 5\%$ y $\delta = 10\%$.
    \item[E3. Sesgo de un sensor.] El experimento simula una falla de sensor en un motor sano: el sensor de temperatura ambiente reporta un valor desplazado entre 0 y 20~K, o el barómetro reporta un valor desplazado entre 0 y 10~kPa. El experimento mide la FAR que produce cada sesgo.
    \item[E4. Curvas ROC.] El experimento calcula la curva ROC y el AUC para $\delta = 2\%$, $5\%$ y $10\%$. También calcula $P_d$ con el umbral que da una FAR del 5\% en cada detector. Esta comparación es justa porque todos los detectores operan con la misma FAR.
\end{description}

\begin{table}[H]
\centering
\footnotesize
\caption{Desviación estándar base del ruido de cada sensor (experimento E2). Son valores típicos de instrumentación de banco de pruebas y se usan como escala de referencia.}
\label{tab:sigma_sensores}
\begin{tabular}{@{}llr@{}}
\toprule
\textbf{Sensor} & \textbf{Variable} & \textbf{Desviación base} \\
\midrule
Termómetro de aire de entrada & Temperatura ambiente & 0.5 K \\
Barómetro & Presión ambiente & 0.1 kPa \\
Higrómetro & Humedad ambiente & 5\% relativo \\
Caudalímetro de combustible & \textit{Fuel Flow T/O} & 0.5\% relativo \\
\bottomrule
\end{tabular}
\end{table}
```

### 3.6 Resultados (`Docs/6_Resultados.tex`)

Reemplazar el contenido del archivo por el siguiente. Antes, copiar `results/figures/fdi_degradacion.png`, `fdi_roc.png` y `fdi_residuo_mlp.png` a la carpeta `Imag/` de la tesis.

```latex
\chapter{Resultados}

% PENDIENTE: presentar aquí los resultados de la réplica (Tablas 4-18 del
% artículo) a partir de results/salida_replicacion.txt.

\section{Evaluación del detector de fallas}
\label{sec:res_fdi}

Esta sección presenta los resultados del protocolo de la Sección~\ref{sec:met_fdi}. Todas las cifras provienen de \texttt{results/fdi/salida\_fdi.txt}. El conjunto de evaluación tiene 295 motores sanos no vistos.

\subsection{Falsas alarmas con motores sanos (E0)}

La Tabla~\ref{tab:fdi_far} muestra la FAR de cada detector con un umbral al 99\%. La FAR nominal es del 1\%.

\begin{table}[H]
\centering
\footnotesize
\caption{Tasa de falsas alarmas (FAR) con 295 motores sanos no vistos, umbral $2.58\,\sigma$. Se compara la $\sigma$ de entrenamiento (criterio del artículo) con la $\sigma$ de validación.}
\label{tab:fdi_far}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
\textbf{Modelo} & \textbf{Residuo} & \textbf{$\sigma$ entren.} & \textbf{FAR} & \textbf{$\sigma$ valid.} & \textbf{FAR} & \textbf{MAPE} \\
\midrule
GPR exponencial & absoluto & $3.1\times10^{-5}$ kg/s & 50.5\% & 0.098 kg/s & 0.7\% & 1.57\% \\
GPR exponencial & relativo & 0.14\% & 50.8\% & 9.42\% & 0.3\% & 1.57\% \\
SVM cuadrática  & absoluto & 0.093 kg/s & 2.7\% & 0.106 kg/s & 2.4\% & 10.00\% \\
SVM cuadrática  & relativo & 25.2\% & 2.4\% & 29.2\% & 2.4\% & 10.00\% \\
MLP \texttt{trainlm} & absoluto & 0.046 kg/s & 6.4\% & 0.050 kg/s & 6.4\% & 4.11\% \\
MLP \texttt{trainlm} & relativo & 3.90\% & 6.1\% & 5.87\% & 4.4\% & 4.11\% \\
\bottomrule
\end{tabular}
\end{table}

Los resultados muestran tres hechos:

\begin{enumerate}
    \item \textbf{La $\sigma$ de entrenamiento no sirve para el GPR.} El GPR exponencial casi interpola los datos de entrenamiento. Su $\sigma$ de entrenamiento es $3.1\times10^{-5}$~kg/s. Con este umbral, el detector marca el 50\% de los motores sanos. La $\sigma$ de validación corrige el problema y da una FAR del 0.7\%.
    \item \textbf{El detector del artículo (MLP, residuo absoluto) tiene una FAR del 6.4\%.} Este valor es seis veces mayor que la FAR nominal del 1\%. La causa es que los residuos no son gaussianos: la mayoría de los motores tienen un residuo pequeño y unos pocos tienen un residuo grande (colas pesadas).
    \item \textbf{El residuo relativo reduce la FAR del MLP} de 6.4\% a 4.4\%.
\end{enumerate}

\subsection{Degradación progresiva (E1)}

La Figura~\ref{fig:fdi_degradacion} muestra la probabilidad de detección $P_d$ en función de la degradación simulada. La Tabla~\ref{tab:fdi_degradacion} resume los valores principales.

\begin{figure}[H]
\centering
\includegraphics[width=0.85\textwidth]{fdi_degradacion.png}
\caption{Motores detectados en función de la degradación simulada del \textit{Fuel Flow T/O}, con umbral $2.58\,\sigma$ y $\sigma$ de validación. Línea discontinua: residuo absoluto. Línea continua: residuo relativo.}
\label{fig:fdi_degradacion}
\end{figure}

\begin{table}[H]
\centering
\footnotesize
\caption{Probabilidad de detección con umbral $2.58\,\sigma$ (experimento E1).}
\label{tab:fdi_degradacion}
\begin{tabular}{@{}llrrrc@{}}
\toprule
\textbf{Modelo} & \textbf{Residuo} & \textbf{$P_d$ 2\%} & \textbf{$P_d$ 5\%} & \textbf{$P_d$ 10\%} & \textbf{$\delta$ con $P_d \ge 50\%$} \\
\midrule
GPR exponencial & absoluto & 1.0\% & 3.4\% & 22.4\% & $>20\%$ \\
GPR exponencial & relativo & 0.3\% & 0.3\% & 0.3\% & $>20\%$ \\
SVM cuadrática  & absoluto & 2.4\% & 3.4\% & 16.6\% & $>20\%$ \\
SVM cuadrática  & relativo & 2.4\% & 2.4\% & 2.7\% & $>20\%$ \\
MLP \texttt{trainlm} & absoluto & 7.8\% & 22.7\% & 44.1\% & 12\% \\
MLP \texttt{trainlm} & relativo & 5.4\% & 5.8\% & 7.5\% & 16\% \\
\bottomrule
\end{tabular}
\end{table}

Con el umbral $z\sigma$ del artículo, ningún detector alcanza $P_d \ge 90\%$ con una degradación de hasta 20\%. El mejor caso es el MLP con residuo absoluto: detecta la mitad de los motores con una degradación del 12\%. Una degradación del 2\% al 5\%, que es la escala típica del desgaste entre revisiones, no se detecta de forma confiable.

El residuo absoluto favorece a los motores grandes. Con una degradación del 5\%, el MLP con residuo absoluto detecta el 52.6\% de los motores grandes ($>2$~kg/s) y solo el 2.4\% de los motores pequeños ($<1$~kg/s). Con residuo relativo, la detección es más uniforme entre tamaños (7.3\%, 1.8\% y 6.0\%), pero más baja. Por lo tanto, el umbral absoluto del artículo no protege por igual a todos los motores de la flota.

\subsection{Capacidad de discriminación: curvas ROC (E4)}

Los resultados de E1 dependen de dos factores: la calidad del residuo y la calibración del umbral. Las curvas ROC separan estos factores porque evalúan todos los umbrales posibles. La Figura~\ref{fig:fdi_roc} y la Tabla~\ref{tab:fdi_auc} muestran los resultados.

\begin{figure}[H]
\centering
\includegraphics[width=0.6\textwidth]{fdi_roc.png}
\caption{Curvas ROC de los seis detectores para una degradación del 5\%.}
\label{fig:fdi_roc}
\end{figure}

\begin{table}[H]
\centering
\footnotesize
\caption{Área bajo la curva ROC y probabilidad de detección con el umbral que da una FAR del 5\% en cada detector (experimento E4).}
\label{tab:fdi_auc}
\begin{tabular}{@{}llrrrrr@{}}
\toprule
\textbf{Modelo} & \textbf{Residuo} & \textbf{AUC 2\%} & \textbf{AUC 5\%} & \textbf{AUC 10\%} & \textbf{$P_d$ 5\%} & \textbf{$P_d$ 10\%} \\
 & & & & & \multicolumn{2}{c}{\textbf{(FAR = 5\%)}} \\
\midrule
GPR exponencial & absoluto & 0.811 & 0.898 & 0.944 & 30.5\% & 46.1\% \\
GPR exponencial & relativo & \textbf{0.840} & \textbf{0.915} & \textbf{0.962} & 10.5\% & \textbf{94.6\%} \\
SVM cuadrática  & absoluto & 0.504 & 0.607 & 0.744 & 7.5\% & 29.5\% \\
SVM cuadrática  & relativo & 0.502 & 0.561 & 0.674 & 5.8\% & 7.1\% \\
MLP \texttt{trainlm} & absoluto & 0.591 & 0.723 & 0.866 & 14.6\% & 43.4\% \\
MLP \texttt{trainlm} & relativo & 0.578 & 0.722 & 0.887 & 6.8\% & 18.3\% \\
\bottomrule
\end{tabular}
\end{table}

El \textbf{GPR exponencial} es el mejor detector en todos los casos. Con residuo relativo y una FAR del 5\%, detecta el 94.6\% de los motores con una degradación del 10\%. El MLP, que es el mejor regresor según el artículo, tiene un AUC de 0.72 para una degradación del 5\%. La SVM cuadrática está cerca del azar para degradaciones del 2\% (AUC = 0.50).

Este resultado tiene dos consecuencias:

\begin{enumerate}
    \item \textbf{El mejor regresor no es necesariamente el mejor detector.} El artículo elige el modelo por su error de predicción. Para diagnóstico, el criterio correcto es la capacidad de discriminación (AUC) con una FAR fija.
    \item \textbf{El GPR con residuo relativo tiene el mejor residuo, pero el peor umbral.} Su $\sigma$ relativa de validación es 9.4\% porque unos pocos motores pequeños tienen un error relativo grande. El umbral $2.58\,\sigma \approx 24\%$ es tan ancho que el detector casi nunca alarma (Tabla~\ref{tab:fdi_degradacion}). Con un umbral calibrado por cuantil empírico, el mismo residuo da $P_d = 94.6\%$. Este umbral se fijó con los mismos motores sanos de la evaluación, por lo que la cifra es optimista; en una aplicación real el cuantil se debe fijar con un conjunto de calibración independiente. Por lo tanto, la regla $z\sigma$, que supone residuos gaussianos, no es adecuada para estos datos.
\end{enumerate}

La buena discriminación del GPR tiene una explicación física. El EEDB contiene muchas variantes de un mismo motor base con empujes nominales distintos. El kernel exponencial da un peso alto a los motores vecinos en el espacio de entrada. Así, el GPR compara cada motor con sus variantes hermanas de la flota. Para un motor sin variantes cercanas en la base de datos, la incertidumbre del GPR aumenta y el detector pierde sensibilidad.

\subsection{Ruido en los sensores (E2)}

La Tabla~\ref{tab:fdi_ruido} muestra el efecto del ruido de medición con la desviación base ($k=1$) y con cuatro veces la desviación base ($k=4$).

\begin{table}[H]
\centering
\footnotesize
\caption{Efecto del ruido de los sensores (200 repeticiones Monte Carlo). $k$ multiplica la desviación base de la Tabla~\ref{tab:sigma_sensores}.}
\label{tab:fdi_ruido}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
 & & \multicolumn{3}{c}{\textbf{$k = 0$ (sin ruido)}} & \multicolumn{3}{c}{\textbf{$k = 4$}} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
\textbf{Modelo} & \textbf{Residuo} & \textbf{FAR} & \textbf{$P_d$ 5\%} & \textbf{$P_d$ 10\%} & \textbf{FAR} & \textbf{$P_d$ 5\%} & \textbf{$P_d$ 10\%} \\
\midrule
GPR exponencial & absoluto & 0.7\% & 3.4\% & 22.4\% & 1.5\% & 4.9\% & 19.8\% \\
GPR exponencial & relativo & 0.3\% & 0.3\% & 0.3\% & 1.2\% & 0.7\% & 1.0\% \\
SVM cuadrática  & absoluto & 2.4\% & 3.4\% & 16.6\% & 4.2\% & 6.1\% & 18.9\% \\
SVM cuadrática  & relativo & 2.4\% & 2.4\% & 2.7\% & 2.0\% & 2.3\% & 2.6\% \\
MLP \texttt{trainlm} & absoluto & 6.4\% & 22.7\% & 44.1\% & 8.8\% & 23.8\% & 45.2\% \\
MLP \texttt{trainlm} & relativo & 4.4\% & 5.8\% & 7.5\% & 4.8\% & 6.0\% & 12.3\% \\
\bottomrule
\end{tabular}
\end{table}

El ruido de los sensores tiene un efecto pequeño. Con la desviación base ($k=1$), la FAR cambia como máximo 0.7 puntos porcentuales en todos los detectores. Con $k=4$, la FAR aumenta como máximo 2.4 puntos (MLP con residuo absoluto, de 6.4\% a 8.8\%). El error del modelo (variabilidad entre motores) domina sobre el ruido de medición. Por lo tanto, para mejorar el detector es más útil mejorar el modelo nominal que mejorar la instrumentación.

\subsection{Sesgo de un sensor ambiental (E3)}

La Tabla~\ref{tab:fdi_sesgo} muestra la FAR cuando un sensor ambiental tiene un sesgo y el motor está sano.

\begin{table}[H]
\centering
\footnotesize
\caption{FAR producida por un sesgo en un sensor ambiental, con el motor sano (experimento E3).}
\label{tab:fdi_sesgo}
\begin{tabular}{@{}llrrrrrrr@{}}
\toprule
 & & \multicolumn{3}{c}{\textbf{Sesgo de temperatura}} & \multicolumn{4}{c}{\textbf{Sesgo de presión}} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-9}
\textbf{Modelo} & \textbf{Residuo} & \textbf{0 K} & \textbf{10 K} & \textbf{20 K} & \textbf{1 kPa} & \textbf{2 kPa} & \textbf{5 kPa} & \textbf{10 kPa} \\
\midrule
GPR exponencial & absoluto & 0.7\% & 4.1\% & 8.5\% & 0.7\% & 9.8\% & 41.4\% & 69.8\% \\
GPR exponencial & relativo & 0.3\% & 1.0\% & 5.8\% & 2.4\% & 6.8\% & 35.6\% & 58.0\% \\
SVM cuadrática  & absoluto & 2.4\% & 6.1\% & 30.5\% & 3.7\% & 12.5\% & 60.7\% & 96.9\% \\
SVM cuadrática  & relativo & 2.4\% & 4.1\% & 13.2\% & 0.0\% & 0.0\% & 0.0\% & 8.8\% \\
MLP \texttt{trainlm} & absoluto & 6.4\% & 5.8\% & 10.5\% & 7.5\% & 8.8\% & 35.9\% & 71.2\% \\
MLP \texttt{trainlm} & relativo & 4.4\% & 4.1\% & 12.5\% & 5.1\% & 6.1\% & 21.7\% & 57.6\% \\
\bottomrule
\end{tabular}
\end{table}

El detector es poco sensible a un sesgo de temperatura: un sesgo de 10~K cambia la FAR menos de 4 puntos en todos los detectores. En cambio, el detector es muy sensible a un sesgo del barómetro. Un sesgo de 5~kPa lleva la FAR a valores entre 22\% y 61\% en la mayoría de los detectores. La causa es que la presión ambiente del EEDB varía poco (desviación de 1.7~kPa en 2021). Un sesgo de 5~kPa lleva la entrada fuera del rango de entrenamiento y el modelo extrapola.

Este resultado tiene una consecuencia práctica. Una falla del barómetro produce alarmas que parecen una degradación del motor. Para aislar las dos causas, el sistema necesita validar el sensor de presión, por ejemplo con redundancia analítica o con la comparación contra la presión del aeropuerto. Este paso corresponde a la etapa de aislamiento (la ``I'' de FDI) y queda como trabajo futuro.

\subsection{Residuo del MLP: motores sanos y degradados}

La Figura~\ref{fig:fdi_residuo} muestra el residuo relativo del MLP para los 295 motores, sanos y con una degradación del 5\%. La degradación desplaza todos los residuos hacia arriba unos 5 puntos. Sin embargo, la dispersión de los residuos sanos es del mismo orden. Por esta razón, una degradación del 5\% no cruza el umbral en la mayoría de los motores.

\begin{figure}[H]
\centering
\includegraphics[width=0.9\textwidth]{fdi_residuo_mlp.png}
\caption{Residuo relativo del MLP en los 295 motores sanos no vistos (círculos) y con una degradación del 5\% (cruces). Las líneas horizontales marcan el umbral $\pm 2.58\,\sigma$.}
\label{fig:fdi_residuo}
\end{figure}
```
