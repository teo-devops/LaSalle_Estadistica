# Sesión 7: Clasificación Supervisada II — Árboles, Random Forest y Máquinas de Vectores Soporte
## De la Impureza de Gini y el Margen Máximo a la Explicabilidad (SHAP), los Modelos Tabulares a Escala y los Kernels en Deep Learning

> **Materia**: Árboles de Decisión (Inferencia Condicional y CART), Poda por Coste-Complejidad, Random Forest (OOB, Jackknife, Proximidades, Importancia), Support Vector Machines (Margen Máximo, Margen Blando, Kernels) y Comparación de Clasificadores  
> **Programa**: Máster Universitario en Big Data & Data Science (MUBD) — LaSalle Campus Barcelona  
> **Conexión Tecnológica**: Random Forest Distribuido en Spark MLlib, Explicabilidad con SHAP (TreeSHAP) y Permutation Importance, Isolation Forest para Anomalías, Pérdida Hinge y Teoría de Kernels en Redes Neuronales (NTK), Selección de Modelos en AutoML.

---

## 1. Fundamentos Teóricos de la Sesión 7

### 1.1. Árboles de Decisión
#### A. Partición Recursiva
Un árbol divide el espacio de predictores en regiones rectangulares $R_1, \dots, R_M$ mediante reglas binarias sucesivas. Tipos de nodo:
- **Raíz**: contiene toda la muestra.
- **Decisión**: aplica una regla del tipo $x_j \le s$ (numérica) o $x_j \in A$ (categórica).
- **Hoja (terminal)**: devuelve la predicción. En clasificación, la clase mayoritaria y las proporciones de clase; en regresión, la media.

Un árbol con la raíz como única hoja es **trivial**: predice lo mismo para todos los casos.

#### B. Ventajas y Límites
- **Ventajas**: admiten variables numéricas y categóricas, seleccionan variables automáticamente, representan **interacciones** sin especificarlas, y los árboles pequeños dan reglas legibles. Los árboles profundos tienen bajo sesgo.
- **Límites**: **alta varianza** (pequeños cambios en los datos cambian el árbol), fronteras escalonadas y paralelas a los ejes, y peor capacidad predictiva que los ensambles.

#### C. CART y la Impureza de Gini
CART (Breiman et al., 1984) elige en cada nodo la variable y el punto de corte que más reducen la **impureza ponderada** de los hijos. Para un nodo con proporciones de clase $p_1, \dots, p_G$:
$$\text{Gini} = 1 - \sum_{g=1}^{G} p_g^2 \qquad \left(\text{binario: } 1 - p^2 - (1-p)^2 = 2p(1-p)\right)$$
Gini vale 0 en un nodo puro y $0{,}5$ con dos clases al 50 %. Alternativa: **entropía** $-\sum_g p_g \log p_g$. La división óptima maximiza:
$$\Delta = \text{Imp}(t) - \frac{n_L}{n_t}\text{Imp}(t_L) - \frac{n_R}{n_t}\text{Imp}(t_R)$$

#### D. Árboles de Inferencia Condicional (`ctree`)
Hothorn, Hornik y Zeileis (2006) separan **selección de variable** y **elección del corte**: en cada nodo contrastan la hipótesis de independencia entre cada predictor y la respuesta mediante pruebas de permutación, con corrección por multiplicidad (Bonferroni por defecto en `partykit`). Si ningún p-valor ajustado supera el umbral (`mincriterion = 0,95` exige $p_{\text{aj}} < 0{,}05$), el nodo queda como hoja. Ventaja: evitan el **sesgo de selección** de CART hacia variables con muchos posibles puntos de corte.

#### E. Criterios de Parada y Poda
| Límite | `ctree` (partykit) | CART (scikit-learn) |
|---|---|---|
| Profundidad máxima | `maxdepth` | `max_depth` |
| Mínimo para dividir | `minsplit` | `min_samples_split` |
| Mínimo por hoja | `minbucket` | `min_samples_leaf` |
| Mejora mínima | `mincriterion` (sobre $1 - p$) | `min_impurity_decrease` |

La **poda por coste-complejidad** hace crecer un árbol grande $T_0$ y busca, para cada $\alpha \ge 0$, el subárbol que minimiza:
$$R_\alpha(T) = R(T) + \alpha |T|$$
donde $R(T)$ es el error (o impureza) del árbol y $|T|$ su número de hojas. `cost_complexity_pruning_path` devuelve la secuencia de valores críticos de $\alpha$, y la **validación cruzada** elige `ccp_alpha`. Un $\alpha$ mayor da árboles más pequeños.

---

### 1.2. Random Forest
#### A. Algoritmo
Random Forest (Breiman, 2001) combina **bagging** con selección aleatoria de predictores:
1. Para $b = 1, \dots, B$:
   - Extraer una **muestra bootstrap** de tamaño $n$ con reemplazo. En promedio, una fracción $(1 - 1/n)^n \approx e^{-1} \approx 36{,}8\,\%$ de las observaciones queda fuera (**OOB**, *out-of-bag*).
   - Hacer crecer un árbol eligiendo, **antes de cada división**, $m \le p$ predictores candidatos al azar.
2. Predecir promediando: en scikit-learn, se promedian las **probabilidades** de clase y se elige la mayor; otros bosques usan voto mayoritario.

#### B. Por qué Funciona: Correlación entre Árboles
Para $B$ árboles con varianza $\sigma^2$ y correlación por pares $\rho$:
$$\mathrm{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2$$
Aumentar $B$ solo elimina el segundo término; el primero se reduce **decorrelacionando** los árboles con $m$ pequeño. Orientación inicial: $m = \sqrt{p}$ en clasificación y $m \approx p/3$ en regresión. Más árboles estabilizan el promedio con rendimientos decrecientes, pero **no compensan un mal ajuste** ni sustituyen la regularización.

#### C. Error OOB
Para cada observación $i$, se promedian solo los $B_i$ árboles cuya muestra bootstrap no la incluye ($w^*_{bi} = 0$):
$$\hat{r}_{\text{OOB}}(x_i) = \frac{1}{B_i}\sum_{b:\, w^*_{bi} = 0} \hat{r}_b(x_i), \qquad \text{Error}_{\text{OOB}} = \frac{1}{n}\sum_{i=1}^{n} L\big(y_i, \hat{r}_{\text{OOB}}(x_i)\big)$$
Es una estimación casi insesgada del error de generalización **sin reservar datos**, útil para elegir $m$ y $B$. No sustituye al test final.

#### D. Error Estándar Jackknife
Cuantifica la estabilidad de una predicción concreta $x_0$: se reentrena excluyendo cada observación $i$ y se mide la dispersión de las predicciones $\hat{r}_{-i}$:
$$\hat{V}_{\text{jack}} = \frac{n-1}{n}\sum_{i=1}^{n}\left(\hat{r}_{-i} - \bar{r}\right)^2$$
No es un intervalo de predicción. Con pocos árboles sobrestima la incertidumbre; las versiones corregidas (Wager, Hastie y Efron, 2014) reducen ese sesgo y pueden calcularse con los propios árboles del bosque.

#### E. Proximidades
$$\text{Prox}(i, j) = \frac{1}{B}\sum_{b=1}^{B}\mathbb{1}\left[\text{hoja}_b(x_i) = \text{hoja}_b(x_j)\right] \in [0, 1]$$
Define una **similitud supervisada** entre observaciones: sirve para detectar atípicos (casos con baja proximidad a los de su clase), imputar ausentes y visualizar agrupaciones ($1 - \text{Prox}$ como distancia para un dendrograma o un MDS).

#### F. Importancia de las Variables
- **Importancia por impureza (MDI)**: suma, ponderada por las observaciones del nodo, de las reducciones de impureza atribuidas a cada variable, promediada entre árboles. Rápida, pero **sesgada** hacia variables continuas o con muchas categorías y calculada sobre entrenamiento.
- **Importancia por permutación**: aumento del error (OOB o en validación) al permutar aleatoriamente una variable. Más fiable, aunque reparte la importancia entre variables correlacionadas.

Una variable con importancia cero en un bosque no está demostrado que sea irrelevante en general, y la importancia **no** es un efecto causal.

---

### 1.3. Support Vector Machines (SVM)
#### A. Hiperplano de Margen Máximo
Para clases $y_i \in \{-1, +1\}$, la función $f(x) = \beta_0 + \beta^\top x$ asigna la clase por su signo. La distancia de un punto bien clasificado a la frontera es $d_i = y_i f(x_i)/\lVert\beta\rVert_2$. Con clases **linealmente separables**, la SVM maximiza el semimargen $M$:
$$\max_{\beta_0, \beta} M \quad \text{s.a.} \quad \frac{y_i(\beta_0 + \beta^\top x_i)}{\lVert\beta\rVert} \ge M \;\;\forall i \quad \Longleftrightarrow \quad \min_{\beta_0, \beta} \tfrac{1}{2}\lVert\beta\rVert^2 \;\; \text{s.a.} \;\; y_i f(x_i) \ge 1$$
La anchura total del margen es $2/\lVert\beta\rVert$. Por las condiciones de Karush–Kuhn–Tucker:
$$\beta = \sum_{i \in S} \alpha_i y_i x_i$$
Solo los **vectores de soporte** ($\alpha_i > 0$) determinan la frontera: los demás puntos pueden moverse sin cambiarla mientras queden fuera del margen y en el lado correcto.

#### B. Margen Blando
Cuando las clases se solapan, se introducen holguras $\xi_i \ge 0$, con mínimo $\xi_i = \max(0, 1 - y_i f(x_i))$. Dos formulaciones equivalentes:
- **Con presupuesto $B$**: maximizar el margen sujeto a $\sum_i \xi_i \le B$. Un $B$ mayor admite más violaciones y aumenta el número de vectores de soporte.
- **Penalizada** (pérdida *hinge* con regularización $L_2$):
  $$\min_{\beta_0, \beta} \sum_{i=1}^{n} \max\big(0,\, 1 - y_i f(x_i)\big) + \lambda\lVert\beta\rVert_2^2, \qquad C = \frac{1}{2\lambda}$$
  En `SVC`, **$C$ pequeño** ($\lambda$ grande) da margen ancho y más violaciones; **$C$ grande** ($\lambda$ pequeño) da margen estrecho y riesgo de sobreajuste. Con datos separables, $C \to \infty$ recupera el margen máximo.

#### C. Kernels
Como la solución solo depende de productos escalares, se sustituyen por una función kernel $K(x, z) = \langle\varphi(x), \varphi(z)\rangle$ (**truco del kernel**) sin calcular las coordenadas del espacio ampliado:
$$f(x) = \beta_0 + \sum_{i \in S} \alpha_i y_i K(x, x_i)$$
- **Lineal**: $K(x, z) = x^\top z$.
- **Polinómico**: $K(x, z) = (\gamma\, x^\top z + r)^d$.
- **RBF (gaussiano)**: $K(x, z) = \exp(-\gamma\lVert x - z\rVert^2)$. $\gamma$ grande da fronteras muy locales (sobreajuste); $\gamma$ pequeño, fronteras suaves.

Un kernel válido (de Mercer, semidefinido positivo) mantiene el problema **convexo**, con óptimo global. $C$ y $\gamma$ interactúan y se eligen **conjuntamente** con validación cruzada, con el escalado dentro del pipeline.

#### D. Ventajas y Limitaciones
- **Ventajas**: fronteras no lineales con kernels, buen comportamiento en alta dimensión ($p \gg n$) con regularización, optimización convexa.
- **Limitaciones**: sensible al ruido de etiquetas y a la escala; `decision_function` devuelve **puntuaciones, no probabilidades** (`probability=True` añade una calibración de Platt con validación interna); el caso multiclase combina clasificadores binarios (uno contra uno en `SVC`); coste entre $O(n^2)$ y $O(n^3)$ con kernels.

---

### 1.4. Comparación de Clasificadores
| Criterio | KNN | Naive Bayes | Árbol | Random Forest | SVM |
|---|---|---|---|---|---|
| Supuestos | Escala/distancia | Independencia condicional | Ninguno distribucional | Ninguno distribucional | Escala; kernel adecuado |
| Fronteras | Flexibles | Según densidad | Rectangulares | Rectangulares promediadas | Hiperplano o no lineales |
| Varianza | Alta con $K$ pequeño | Baja | Alta | Baja | Controlada por $C$, $\gamma$ |
| Interpretabilidad | Casos vecinos | Aporte por variable | Reglas (árbol pequeño) | Importancias | Baja con kernels |
| Escalado necesario | Sí | No | No | No | Sí |
| Coste al predecir | Alto | Muy bajo | Muy bajo | Medio | Proporcional a $|S|$ |

Ningún método domina en todos los problemas (*no free lunch*): la elección se hace con validación cruzada y una única evaluación final en test.

---

## 2. Aplicación Directa a Big Data e Inteligencia Artificial

### 2.1. Árboles y Bosques Distribuidos
Spark MLlib (`RandomForestClassifier`, `GBTClassifier`) y los motores de *gradient boosting* (XGBoost, LightGBM) escalan los árboles a miles de millones de filas con dos ideas:
- **Histogramas**: discretizan cada variable continua en, por ejemplo, 256 intervalos. La búsqueda del mejor corte pasa de ordenar $n$ valores a recorrer 256 cubos, y los histogramas parciales de cada nodo del clúster se suman (patrón MapReduce).
- **Paralelismo**: en Random Forest los árboles son independientes (paralelismo trivial, `n_jobs=-1`); en *boosting* se paraleliza dentro de cada árbol.

LightGBM añade crecimiento por hojas (*leaf-wise*) y muestreo basado en gradiente (GOSS). En datos tabulares, los ensambles de árboles siguen siendo el estándar de la industria frente al *deep learning*.

### 2.2. Explicabilidad: de la Importancia MDI a SHAP
La importancia por impureza es global y sesgada. Los **valores SHAP** (Lundberg y Lee, 2017) atribuyen a cada variable su contribución a una predicción individual según el valor de Shapley de la teoría de juegos:
$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(|F| - |S| - 1)!}{|F|!}\left[f_{S \cup \{j\}}(x) - f_S(x)\right]$$
con $f(x) = \phi_0 + \sum_j \phi_j$ (aditividad). **TreeSHAP** los calcula de forma exacta en tiempo polinómico para árboles y bosques. Son la base de las explicaciones individuales exigidas por el RGPD (art. 22) y por el Reglamento Europeo de IA en sistemas de alto riesgo (crédito, empleo, seguros). Cautela: explican el modelo, no el mundo; con variables correlacionadas, la atribución puede repartirse de forma poco intuitiva.

### 2.3. Isolation Forest y Proximidades para Anomalías
- **Isolation Forest** (Liu, Ting y Zhou, 2008): construye árboles con cortes **aleatorios**; los atípicos quedan aislados en pocas divisiones. La puntuación depende de la longitud media del camino $E[h(x)]$, normalizada por la esperada en un árbol binario de búsqueda. Escala linealmente y se usa en fraude, ciberseguridad y monitorización de sensores (IoT).
- Las **proximidades** de Random Forest ofrecen una alternativa supervisada: un caso con baja proximidad media a los de su propia clase es sospechoso de error de etiquetado, un problema clave en la curación de datos de entrenamiento.

### 2.4. SVM, Pérdida Hinge y Kernels en el Deep Learning
- **Pérdida hinge**: la última capa de una red puede entrenarse con $\max(0, 1 - y f(x))$ en lugar de entropía cruzada; es la «SVM lineal sobre características aprendidas». La versión multiclase (Crammer–Singer) se usó en clasificadores de imagen clásicos.
- **Margen y generalización**: la teoría de márgenes explica por qué *boosting* y redes sobreparametrizadas generalizan pese a ajustar perfectamente el entrenamiento: el descenso de gradiente sobre datos separables converge hacia la solución de **margen máximo** (Soudry et al., 2018).
- **Neural Tangent Kernel (NTK)**: en el límite de anchura infinita, entrenar una red equivale a una regresión con un kernel fijo (Jacot et al., 2018), lo que conecta directamente el truco del kernel con el estudio teórico del *deep learning*.
- **Atención como kernel**: la atención *softmax* de los *Transformers* puede leerse como un suavizador de kernel $\sum_j \frac{\exp(q^\top k_j)}{\sum_l \exp(q^\top k_l)} v_j$; las atenciones lineales (Performer) aproximan ese kernel con características aleatorias para pasar de coste cuadrático a lineal en la longitud de la secuencia.
- **Escalabilidad**: el kernel exacto ($O(n^2)$ en memoria) no escala; se usan **características aleatorias de Fourier** (Rahimi y Recht, 2007) o el método de Nyström para aproximar $K$ y entrenar una SVM lineal (`LinearSVC`, SGD) sobre millones de casos.

### 2.5. Selección de Modelos y AutoML
Las plataformas AutoML (Auto-sklearn, H2O, FLAML) automatizan la comparación de esta sesión: buscan algoritmo e hiperparámetros ($m$, $B$, `ccp_alpha`, $C$, $\gamma$) con optimización bayesiana y validación cruzada, y suelen terminar en un **ensamble apilado** (*stacking*). Los riesgos estadísticos no desaparecen: probar cientos de configuraciones sobre los mismos folds provoca **sobreajuste a la validación**, de modo que el test externo debe seguir reservado y evaluarse una sola vez.
