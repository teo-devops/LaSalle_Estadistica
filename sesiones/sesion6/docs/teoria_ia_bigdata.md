# Sesión 6: Clasificación Supervisada I — KNN, Naive Bayes, Ensambles y Validación
## Del Vecino más Próximo a la Búsqueda Vectorial, los Filtros Bayesianos y la Evaluación Honesta de Modelos

> **Materia**: Clasificación Supervisada, K Vecinos más Próximos (KNN), Naive Bayes, Suavizado de Laplace, Error de Bayes, Bagging y Boosting, Validación Cruzada y Métricas de Clasificación  
> **Programa**: Máster Universitario en Big Data & Data Science (MUBD) — LaSalle Campus Barcelona  
> **Conexión Tecnológica**: Búsqueda de Vecinos Aproximados (ANN) y Bases de Datos Vectoriales, kNN-LM y Recuperación en LLMs, Filtros Antispam y Clasificación de Texto a Gran Escala, Gradient Boosting (XGBoost/LightGBM), Fuga de Información (*Data Leakage*) en Pipelines de ML.

---

## 1. Fundamentos Teóricos de la Sesión 6

### 1.1. El Problema de Clasificación
En entrenamiento se dispone de pares $\mathcal{D} = \{(x_1, c_1), \dots, (x_n, c_n)\}$ con predictores $x_i \in \mathbb{R}^p$ y una clase $c_i \in \{1, \dots, G\}$ **definida antes de entrenar**. Se aprende una regla $\hat{f}: \mathbb{R}^p \to \{1, \dots, G\}$ para casos nuevos.

| Tarea | Información | Objetivo |
|---|---|---|
| Regresión | $X$ y respuesta numérica $y$ | Predecir un valor |
| Clasificación | $X$ y etiquetas conocidas | Asignar una clase a un caso nuevo |
| Clustering | Solo $X$ | Descubrir grupos por similitud |

Codificar las clases como 0, 1, 2 **no** las convierte en una magnitud numérica. La regresión logística (sesión 4) es también un clasificador: binaria para dos clases, multinomial para varias sin orden y ordinal si hay orden.

---

### 1.2. K Vecinos más Próximos (KNN)
#### A. Aprendizaje Basado en Instancias
KNN es un método **perezoso** (*lazy learning*): el «entrenamiento» consiste en almacenar los casos (y, opcionalmente, un índice de búsqueda). Toda la computación ocurre al predecir.

**Algoritmo** para cada caso nuevo $x_0$:
1. Calcular $d_j = d(x_0, x_j)$ para cada caso de $\mathcal{D}$.
2. Ordenar las distancias de menor a mayor.
3. Seleccionar el conjunto $\mathcal{N}_K(x_0)$ de los $K$ casos más cercanos.
4. Asignar la clase más frecuente:
   $$\hat{c}(x_0) = \arg\max_{g} \sum_{j \in \mathcal{N}_K(x_0)} \mathbb{1}(c_j = g)$$
   La proporción de vecinos de cada clase, $\hat{P}(C = g \mid x_0) = \frac{1}{K}\sum_{j \in \mathcal{N}_K} \mathbb{1}(c_j = g)$, actúa como probabilidad estimada.

#### B. Escala y Distancia
Los vecinos dependen de las unidades. Antes de buscar vecinos se estandariza cada predictor:
$$z_{ij} = \frac{x_{ij} - \mu_j}{s_j}$$
con $\mu_j$ y $s_j$ estimados **solo con el entrenamiento**. Si el escalado se ajusta con todos los datos, la información del test se filtra al modelo (*data leakage*). En scikit-learn, el `Pipeline(StandardScaler(), KNeighborsClassifier())` garantiza que el escalador se reajuste dentro de cada fold.

#### C. Elección de K: Sesgo frente a Varianza
| | $K$ pequeño | $K$ grande |
|---|---|---|
| Frontera | Más local, irregular | Más suave |
| Sesgo | Menor | Mayor |
| Varianza | Mayor | Menor |
| Riesgo | Sobreajustar ruido y casos aislados | Ocultar clases minoritarias |

No existe un $K$ universal. El protocolo correcto: reservar el test; comparar valores de $K$ con **validación cruzada** usando la misma métrica y los mismos folds; elegir el menor error medio (si gana un extremo, ampliar el rango); reajustar con todo el entrenamiento y evaluar el test **una sola vez**. Un $K$ impar no evita todos los empates cuando hay más de dos clases.

#### D. Variantes
- **Con rechazo**: solo asigna clase si un porcentaje mínimo de los $K$ vecinos la comparte.
- **Ponderado por distancia**: cada vecino vota con peso $w_j = 1/d_j$.
- **Distancia mínima a un representante** (baricentro de clase): equivale al clasificador del **centroide más cercano** y reduce drásticamente el coste.
- **Ponderación de variables**: pesos en la distancia que cambian qué vecinos resultan cercanos; deben ajustarse dentro de cada fold.

#### E. Variables Irrelevantes y Maldición de la Dimensionalidad
Las variables sin relación con la clase añaden ruido a la distancia. En alta dimensión, además, la distancia al vecino más próximo y al más lejano tienden a igualarse:
$$\frac{\max_j d(x_0, x_j) - \min_j d(x_0, x_j)}{\min_j d(x_0, x_j)} \xrightarrow{p \to \infty} 0$$
Remedios: **selección** de variables, **ponderación** o **ACP**, siempre validados con CV y con el test reservado.

#### F. KNN con Kernel
La distancia en un espacio transformado $\varphi$ se calcula solo con la función kernel:
$$d_\varphi(x, z)^2 = K(x, x) + K(z, z) - 2K(x, z), \qquad K(x, z) = \langle \varphi(x), \varphi(z) \rangle$$

---

### 1.3. Naive Bayes
#### A. Teorema de Bayes y Supuesto de Independencia Condicional
$$P(C \mid x) = \frac{f(x \mid C)\, P(C)}{f(x)}$$
El supuesto «ingenuo» factoriza la verosimilitud conjunta en producto de marginales dentro de cada clase:
$$f(x \mid C) = \prod_{j=1}^{p} f(x_j \mid C) \quad \Longrightarrow \quad \hat{c}(x) = \arg\max_{g} \; P(C = g) \prod_{j=1}^{p} f(x_j \mid C = g)$$
El denominador $f(x)$ es común a todas las clases y se omite al decidir. En la práctica se suman logaritmos para evitar el desbordamiento numérico por defecto (*underflow*):
$$\hat{c}(x) = \arg\max_g \left[ \log P(C = g) + \sum_{j=1}^{p} \log f(x_j \mid C = g) \right]$$

#### B. Variantes según el Tipo de Predictor
- **GaussianNB**: $f(x_j \mid C=g) = \mathcal{N}(\mu_{jg}, \sigma_{jg}^2)$. Supone normalidad por clase.
- **MultinomialNB**: recuentos (frecuencias de palabras en texto).
- **BernoulliNB**: presencia/ausencia binaria.
- **CategoricalNB**: predictores categóricos.

**Ejemplo de la sesión.** Con 10 casos, $P(\text{Sí}) = 0{,}4$, $P(\text{Mujer} \mid \text{Sí}) = 1/4$, $P(\text{Mujer} \mid \text{No}) = 5/6$ y edad normal por clase, para una mujer de 30 años:
$$\text{Sí}: 0{,}4 \times 0{,}25 \times 0{,}00724 \approx 0{,}000724; \qquad \text{No}: 0{,}6 \times \tfrac{5}{6} \times 0{,}01158 \approx 0{,}005788$$
Normalizando, $P(\text{No} \mid \text{Mujer}, 30) \approx 88{,}9\,\%$: predicción «No comprar», con una razón No/Sí $\approx 8$ (**factor de Bayes**).

#### C. Probabilidades Nulas: Suavizado de Laplace
Si una categoría $v$ no aparece en la clase $c$, $\hat{P}(x_j = v \mid c) = 0$ anula todo el producto. El **suavizado aditivo** añade $\alpha$ pseudoconteos:
$$\hat{P}(x_j = v \mid c) = \frac{N_{jvc} + \alpha}{N_c + \alpha V}$$
con $V$ categorías posibles ($\alpha = 1$: Laplace). En GaussianNB, `var_smoothing` resuelve un problema distinto: añade una fracción de la mayor varianza a todas las varianzas para evitar densidades degeneradas.

#### D. Ventajas y Limitaciones
- **Ventajas**: rapidez (coste lineal en $p$, ajuste no iterativo), escalabilidad (guarda parámetros, no casos), pocos parámetros y buen rendimiento de referencia en texto.
- **Limitaciones**: cuenta dos veces la evidencia redundante si hay dependencia; produce probabilidades **demasiado extremas** (conviene calibrarlas, como en la sesión 4); un muestreo sesgado altera las probabilidades previas $P(C)$.

#### E. Error de Bayes
Con las probabilidades verdaderas, el clasificador que elige la clase más probable es óptimo. Su error mínimo en un punto $x$ es $e^*(x) = 1 - \max_j P(Y = j \mid X = x)$, y el **error de Bayes** global:
$$R^* = 1 - E\left[\max_j P(Y = j \mid X)\right]$$
Es una cota inferior irreducible con esos predictores: ningún modelo puede bajar de $R^*$ sin información adicional. La tasa observada ($1 - \text{accuracy}$ en test) estima el error del modelo concreto.

---

### 1.4. KNN frente a Naive Bayes
| Criterio | KNN | Naive Bayes |
|---|---|---|
| Coste al predecir | Alto (busca vecinos) | Bajo |
| Muchas variables | Degrada las distancias | Escala bien |
| Independencia condicional | No la exige | La exige |
| Interacciones | Puede captarlas | No las modela |
| Fronteras | Flexibles, no paramétricas | Dependen del modelo de densidad |
| Datos ausentes | Requiere imputación | GaussianNB requiere imputación |

Ninguno garantiza menor error: **decide la validación**.

---

### 1.5. Ensambles: Bagging y Boosting
- **Bagging** (*bootstrap aggregating*): ajusta $B$ modelos sobre muestras bootstrap en paralelo y promedia sus votos o probabilidades:
  $$\hat{f}_{\text{bag}}(x) = \frac{1}{B}\sum_{b=1}^{B} \hat{f}^{*b}(x)$$
  Reduce **varianza**: si los modelos tienen varianza $\sigma^2$ y correlación $\rho$, la varianza del promedio es $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$. Ayuda con modelos **inestables** (árboles profundos). Random Forest añade selección aleatoria de predictores para reducir $\rho$ (sesión 7).
- **Boosting**: ajusta modelos sencillos **en secuencia**; cada uno corrige los errores del conjunto anterior y se combinan con pesos. Reduce **sesgo**. Se controla con el número de etapas, la tasa de aprendizaje y la complejidad de cada modelo base; sin ese control, sobreajusta.

---

### 1.6. Recordatorio: Validación y Métricas
#### A. Tres Salidas, Tres Evaluaciones
- **Clase predicha** → matriz de confusión, accuracy, sensibilidad, precisión, F1.
- **Probabilidad** → log-loss, Brier, calibración.
- **Puntuación ordenable** → ROC-AUC, PR-AUC (independientes del umbral).

El **umbral** convierte probabilidades en clases y debe fijarse con entrenamiento/validación, nunca mirando el test.

#### B. Métricas Multiclase
- **Balanced accuracy**: media de las sensibilidades por clase; no premia predecir siempre la clase mayoritaria.
- **F1 macro**: media no ponderada de F1 por clase; cada clase pesa igual.
- **F1 ponderado (*weighted*)**: pondera por el soporte de cada clase.

#### C. Protocolo Honesto
1. Partición estratificada **entrenamiento / test** antes de explorar.
2. Selección de hiperparámetros con **validación cruzada** (`GridSearchCV`) solo en entrenamiento, con todo el preprocesado dentro del pipeline.
3. Reajuste del modelo elegido con todo el entrenamiento.
4. Evaluación **única** en test.

---

## 2. Aplicación Directa a Big Data e Inteligencia Artificial

### 2.1. Vecinos Aproximados (ANN): KNN a Escala de Miles de Millones
El KNN exacto cuesta $O(np)$ por consulta: inviable con $10^9$ vectores. Los índices **ANN** sacrifican un poco de *recall* a cambio de órdenes de magnitud de velocidad:
- **HNSW** (*Hierarchical Navigable Small World*): grafo multicapa en el que la búsqueda salta de forma voraz entre vecinos; coste aproximadamente $O(\log n)$.
- **IVF + PQ**: particiona el espacio con K-means (sesión 5) y comprime los vectores.
- **LSH** (*Locality-Sensitive Hashing*): funciones hash que hacen colisionar con alta probabilidad los vectores cercanos.

Son la base de las **bases de datos vectoriales** (FAISS, Milvus, Qdrant, pgvector) y de los sistemas de recomendación (*item-to-item*).

### 2.2. KNN en la Era de los LLMs: RAG y kNN-LM
- **RAG**: la consulta se convierte en un embedding y se recuperan sus $K$ vecinos más próximos (pasajes) para incluirlos en el contexto del modelo. Elegir $K$ es el mismo compromiso sesgo/varianza: pocos pasajes pierden información; demasiados añaden ruido y coste.
- **kNN-LM** (Khandelwal et al., 2020): interpola la distribución del modelo de lenguaje con una distribución construida a partir de los vecinos más próximos del contexto en un almacén de datos:
  $$p(y \mid x) = \lambda\, p_{\text{kNN}}(y \mid x) + (1 - \lambda)\, p_{\text{LM}}(y \mid x)$$
- **Similitud coseno**: con embeddings normalizados, $\lVert u - v \rVert^2 = 2(1 - \cos(u, v))$; euclídea y coseno producen los mismos vecinos.

### 2.3. Naive Bayes en Producción: Texto, Spam y Streaming
- **Filtros antispam** (Graham, 2002) y clasificación de documentos con MultinomialNB sobre bolsas de palabras o TF-IDF: siguen siendo una referencia (*baseline*) difícil de batir con pocos datos.
- **Entrenamiento incremental**: los parámetros son recuentos y sumas, de modo que se actualizan con `partial_fit` sobre flujos de datos (*streaming*) y se agregan trivialmente en MapReduce/Spark: cada nodo cuenta, el reductor suma.
- **Calibración**: las probabilidades extremas de NB deben calibrarse (Platt o isotónica) antes de usarlas para decisiones con costes asimétricos.

### 2.4. Gradient Boosting: el Estándar en Datos Tabulares
XGBoost, LightGBM y CatBoost implementan *boosting* por gradiente: cada árbol nuevo ajusta el gradiente negativo de la pérdida respecto a la predicción actual:
$$F_m(x) = F_{m-1}(x) + \eta\, h_m(x), \qquad h_m \approx -\frac{\partial L(y, F)}{\partial F}\Big|_{F_{m-1}}$$
con tasa de aprendizaje $\eta$. Incorporan regularización $L_1/L_2$ de las hojas, submuestreo de filas y columnas, y parada temprana con un conjunto de validación. En competiciones y en la industria siguen superando a las redes profundas en la mayoría de problemas tabulares.

### 2.5. Fuga de Información (*Data Leakage*) en Pipelines de ML
Los errores más frecuentes que inflan la evaluación:
1. **Escalar, imputar o seleccionar variables con todos los datos** antes de partir: el test influye en el preprocesado.
2. **Elegir hiperparámetros mirando el test**: el test deja de ser una estimación honesta.
3. **Duplicados o casi duplicados** entre entrenamiento y test (frecuente en imágenes y texto web).
4. **Variables posteriores al evento** (por ejemplo, usar la fecha de baja para predecir la baja).
5. **Partición aleatoria en datos temporales o agrupados**: debe respetarse el orden temporal o el grupo (`GroupKFold`, `TimeSeriesSplit`).

La regla práctica: todo lo que «aprende» de los datos va **dentro** del `Pipeline` y se reajusta en cada fold.
