# Sesión 5: Clustering No Supervisado — Jerárquico, K-means, Validación y Sistemas Mixtos
## De la Inercia de Ward a la Segmentación de Clientes, los Embeddings y la Detección de Anomalías

> **Materia**: Distancias, Clustering Jerárquico (AGNES/DIANA, Ward), K-means y K-medoides, Tendencia al Agrupamiento (Hopkins), Medidas Internas y Externas de Validación, Sistemas Mixtos y DBSCAN  
> **Programa**: Máster Universitario en Big Data & Data Science (MUBD) — LaSalle Campus Barcelona  
> **Conexión Tecnológica**: Segmentación de clientes a gran escala, Mini-Batch K-means y k-means‖ en Spark MLlib, Cuantización Vectorial e Índices ANN (IVF) para búsqueda semántica, Clustering de Embeddings en LLMs, Detección de Anomalías por Densidad.

---

## 1. Fundamentos Teóricos de la Sesión 5

### 1.1. Clustering frente a Clasificación
El clustering es **aprendizaje no supervisado**: se dispone de una matriz de predictores $X \in \mathbb{R}^{n \times K}$ pero **no** de una variable respuesta. El objetivo es descubrir grupos tales que las observaciones de un mismo grupo se parezcan entre sí (**cohesión**) y difieran de las de otros grupos (**separación**).

| | Clustering | Clasificación |
|---|---|---|
| Información | Solo $X$ | $X$ y etiquetas $y$ conocidas |
| Pregunta | ¿Qué perfiles aparecen? | ¿A qué clase pertenece un caso nuevo? |
| Salida | Identificadores de grupo arbitrarios | Clases con significado previo |
| Evaluación | Índices internos (y externos solo *a posteriori*) | Métricas sobre un test reservado |

Los números de grupo son **etiquetas nominales**: el grupo «1» de un ajuste no tiene por qué corresponder al «1» de otro. Por eso, para comparar particiones se usan índices invariantes a la renumeración, como el Rand ajustado.

---

### 1.2. Distancias entre Observaciones (Paso 1)
Toda la técnica descansa sobre una **medida de disimilitud** $d(i, l)$. La familia de **Minkowski** con parámetro $p$:
$$d_p(i, l) = \left( \sum_{k=1}^{K} |x_{ik} - x_{lk}|^p \right)^{1/p}$$
- **Manhattan** ($p = 1$): $d(i,l) = \sum_k |x_{ik} - x_{lk}|$. Menos sensible a diferencias extremas en una sola variable.
- **Euclídea** ($p = 2$): $d(i,l) = \sqrt{\sum_k (x_{ik} - x_{lk})^2}$. La métrica natural de la inercia y de Ward.
- **Máxima / Chebyshev** ($p = \infty$): $d(i,l) = \max_k |x_{ik} - x_{lk}|$.

Otras disimilitudes relevantes:
- **Mahalanobis**: $d^2(i,l) = (x_i - x_l)^\top \Sigma^{-1} (x_i - x_l)$. Corrige escalas y correlaciones entre variables.
- **Canberra**: $d(i,l) = \sum_k \frac{|x_{ik} - x_{lk}|}{|x_{ik} + x_{lk}|}$. Pondera diferencias relativas.
- **Gower** y **Jaccard**: para variables categóricas o mixtas. Jaccard para binarias: $d = 1 - \frac{n_{++}}{n_{++} + n_{+-} + n_{-+}}$.

#### La Escala Importa
Con la distancia euclídea, una variable medida en unidades grandes domina la suma de cuadrados. Si una variable tiene varianza $\sigma_1^2 \gg \sigma_k^2$, la distancia, el árbol y la partición dependerán casi exclusivamente de ella. Por ello, salvo que las unidades sean comparables, se **estandariza** cada variable:
$$z_{ik} = \frac{x_{ik} - \bar{x}_k}{s_k}$$
En datos muy asimétricos (gastos, recuentos), es habitual aplicar antes $\log(1 + x)$ para comparar **composición** en lugar de **volumen**.

---

### 1.3. Inercia: Descomposición de la Dispersión
Con $Q$ grupos, $I_q$ observaciones en el grupo $q$, centroide global $\bar{y}$ y centroides de grupo $\bar{y}_q$:
$$\underbrace{\sum_{k=1}^{K}\sum_{q=1}^{Q}\sum_{i=1}^{I_q} (y_{iqk} - \bar{y}_k)^2}_{\text{Inercia Total } (T)} = \underbrace{\sum_{k=1}^{K}\sum_{q=1}^{Q} I_q (\bar{y}_{qk} - \bar{y}_k)^2}_{\text{Inercia Entre-grupos } (B)} + \underbrace{\sum_{k=1}^{K}\sum_{q=1}^{Q}\sum_{i=1}^{I_q} (y_{iqk} - \bar{y}_{qk})^2}_{\text{Inercia Intra-grupo } (W)}$$

El cociente $B/T \in [0, 1]$ mide la **fracción de dispersión explicada** por la partición. Es análogo al $R^2$ del modelo lineal, y como él **aumenta mecánicamente con $Q$**: con $Q = n$ grupos, $W = 0$ y $B/T = 1$. Un aumento de $B/T$ al añadir grupos no basta para justificarlos.

---

### 1.4. Clustering Jerárquico
#### A. Métodos de Agrupación
- **AGNES (aglomerativo, ascendente)**: parte de $n$ grupos unitarios y fusiona en cada paso los dos más próximos hasta llegar a la raíz. Bueno para detectar grupos pequeños.
- **DIANA (divisivo, descendente)**: parte de un único grupo y divide el más heterogéneo. Adecuado para identificar grandes agrupaciones.

#### B. Criterios de Enlace entre Grupos (Paso 4)
- **Simple**: $d(A, B) = \min_{a \in A, b \in B} d(a, b)$. Produce el efecto «cadena».
- **Completo**: $d(A, B) = \max_{a \in A, b \in B} d(a, b)$. Grupos compactos de diámetro similar.
- **Promedio (UPGMA)**: media de todas las distancias cruzadas. Suele dar alta correlación cofenética.
- **Centroides**: distancia entre centros de gravedad.
- **Ward**: no es una distancia, sino el criterio que fusiona los grupos $p$ y $q$ que **minimizan el incremento de inercia intra-grupo**:
  $$\Delta(p, q) = \frac{I_p I_q}{I_p + I_q} \, d^2(g_p, g_q)$$
  Favorece fusionar grupos **cercanos** y **pequeños**, y produce grupos de tamaño equilibrado. Exige distancia euclídea: con Manhattan, las alturas de fusión ya no son incrementos de inercia.

#### C. Algoritmo Aglomerativo
1. Construir la matriz de distancias $D$ ($O(n^2)$ en memoria).
2. Unir los dos grupos más próximos según el enlace.
3. Registrar la **altura** de fusión en el dendrograma.
4. Actualizar $D$ con las distancias del nuevo grupo (fórmula de Lance–Williams).
5. Repetir hasta la raíz.

El coste $O(n^2)$ en memoria y $O(n^2 \log n)$ en tiempo lo hace inviable más allá de unas decenas de miles de observaciones sin muestreo.

#### D. Calidad del Árbol: Correlación Cofenética
La **distancia cofenética** entre dos observaciones es la altura a la que se fusionan por primera vez en el dendrograma. La **correlación cofenética** es la correlación de Pearson entre las distancias originales y las cofenéticas:
$$r_c = \mathrm{corr}\big(d(i,l),\; c(i,l)\big)$$
Valores superiores a **0,75** se consideran aceptables. Limitaciones: mide la fidelidad global del árbol, no la calidad de un corte concreto, y solo es comparable entre árboles construidos sobre la misma matriz de distancias.

#### E. Elección del Número de Grupos
- **Visual**: cortar donde las ramas del dendrograma son largas.
- **Regla del codo**: buscar el punto en que la reducción de $W$ al añadir un grupo deja de ser grande. Formalmente, minimizar $\Delta(q) / \Delta(q+1)$, donde $\Delta(q)$ es el aumento de inercia intra al pasar de $q$ a $q-1$ grupos.
- **Parsimonia e interpretabilidad**: los grupos deben tener sentido para el problema.

---

### 1.5. Tendencia al Agrupamiento: Estadístico de Hopkins
Antes de agrupar conviene comprobar que los datos **no** son uniformes. Se eligen $n$ puntos reales y $n$ puntos uniformes en el mismo rango:
- $w_i$: distancia de cada punto real a su vecino real más próximo.
- $u_i$: distancia de cada punto uniforme a su vecino real más próximo.
$$H = \frac{\sum u_i}{\sum w_i + \sum u_i}$$
$H \approx 0{,}5$ es compatible con el azar; $H \to 1$ indica **tendencia a formar grupos** (los datos reales están mucho más próximos entre sí que a puntos aleatorios). Algunas implementaciones usan la convención complementaria $H_0 = \sum w / (\sum w + \sum u)$, en la que valores próximos a 0 indican agrupamiento. Hopkins **no** indica cuántos grupos hay.

---

### 1.6. K-means
#### A. Problema de Optimización
Para $k$ fijado, K-means busca la partición $\{C_1, \dots, C_k\}$ que minimiza la inercia intra-grupo:
$$J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert^2$$
El problema exacto es NP-difícil; los algoritmos encuentran **mínimos locales**.

#### B. Algoritmo de Lloyd
1. **Inicializar** $k$ centros (aleatorios o **k-means++**, que elige centros alejados con probabilidad proporcional a $d^2$).
2. **Asignar** cada observación al centro más cercano: $z_i = \arg\min_j \lVert x_i - \mu_j \rVert$.
3. **Actualizar** cada centro como la media de su grupo: $\mu_j = \frac{1}{|C_j|} \sum_{x_i \in C_j} x_i$.
4. **Repetir** hasta que los centros se estabilicen. Se cumple $J^{(t+1)} \le J^{(t)}$: la inercia nunca aumenta, pero la convergencia **no** garantiza el óptimo global.

**Hartigan–Wong** reasigna observación a observación evaluando el cambio exacto de $J$, y suele alcanzar mejores mínimos que Lloyd con el mismo inicio. Repetir el ajuste con varios inicios (`n_init`) y quedarse con la menor inercia reduce el riesgo de mínimos locales.

#### C. Limitaciones y Remedios
| Limitación | Remedio |
|---|---|
| Grupos no convexos (anillos, medias lunas) | K-means con kernel, DBSCAN, clustering espectral |
| Sensibilidad al inicio | k-means++, varios `n_init`, inicio desde un corte jerárquico |
| $k$ prefijado | Codo, Silhouette, Calinski–Harabasz, votación de índices |
| Sensibilidad a atípicos (usa medias) | K-medianas, **K-medoides (PAM)** |

#### D. K-medoides: PAM y CLARA
**PAM** sustituye los centroides por **medoides**: observaciones reales del grupo que minimizan la suma de disimilitudes (no cuadráticas). Es más robusto a atípicos y admite cualquier matriz de distancias, pero su coste es $O(k(n-k)^2)$ por iteración. **CLARA** aplica PAM sobre submuestras y asigna el resto al medoide más cercano, haciendo el método escalable.

#### E. K-means con Kernel
Sustituye el producto escalar por una función kernel $K(x, z) = \langle \varphi(x), \varphi(z) \rangle$, por ejemplo la gaussiana $K(x,z) = \exp(-\gamma \lVert x - z \rVert^2)$. La distancia al centro en el espacio transformado se calcula sin construir $\varphi$:
$$\lVert \varphi(x_i) - \mu_j^\varphi \rVert^2 = K(x_i, x_i) - \frac{2}{|C_j|}\sum_{l \in C_j} K(x_i, x_l) + \frac{1}{|C_j|^2}\sum_{l, m \in C_j} K(x_l, x_m)$$
Permite separar grupos no convexos, pero depende fuertemente de $\gamma$.

---

### 1.7. Medidas de Rendimiento
#### A. Medidas Internas (sin etiquetas)
- **Silhouette**: para cada observación, $a_i$ = distancia media a su propio grupo y $b_i$ = distancia media al grupo vecino más cercano:
  $$s_i = \frac{b_i - a_i}{\max(a_i, b_i)} \in [-1, 1]$$
  Valores medios $> 0{,}5$ indican estructura razonable; $< 0{,}3$, estructura débil.
- **Índice de Dunn**: $D = \frac{\min_{p \neq q} \delta(C_p, C_q)}{\max_q \Delta(C_q)}$ (mínima separación entre grupos / máximo diámetro). Mayor es mejor, pero un único punto aislado lo altera.
- **Calinski–Harabasz**: $CH = \frac{B/(k-1)}{W/(n-k)}$. Mayor es mejor.
- **Davies–Bouldin**: promedio de la peor razón (dispersión interna / separación). Menor es mejor.

Distintos índices premian distintas propiedades y **no tienen por qué coincidir**. Paquetes como `NbClust` agregan decenas de índices por votación.

#### B. Medidas Externas (comparación de particiones)
El **Índice de Rand Ajustado (ARI)** compara dos particiones contando pares de observaciones que ambas tratan igual (juntas o separadas), corregido por el acuerdo esperado al azar:
$$\mathrm{ARI} = \frac{\mathrm{RI} - E[\mathrm{RI}]}{\max(\mathrm{RI}) - E[\mathrm{RI}]}$$
$\mathrm{ARI} = 1$: particiones idénticas; $\approx 0$: acuerdo aleatorio. Es invariante a la renumeración de grupos. Si una de las particiones son clases conocidas, el ARI es **evaluación externa *a posteriori***: usarlas para elegir $k$ o el enlace convertiría el análisis en una selección supervisada encubierta.

---

### 1.8. Sistemas Mixtos
- **Jerárquico + K-means (consolidación)**: el corte de Ward proporciona $k$ y los centros iniciales; K-means los refina. Combina la visión global del árbol con la optimización local.
- **ACP/ACM + clustering (HCPC)**: se agrupa sobre las primeras componentes principales (o de correspondencias múltiples para variables categóricas), eliminando ruido y redundancia antes de calcular distancias.

### 1.9. Anexo: DBSCAN
Agrupa por **densidad** sin fijar $k$. Con radio $\varepsilon$ y mínimo `min_samples`:
- **Núcleo**: punto con al menos `min_samples` vecinos en su bola de radio $\varepsilon$.
- **Frontera**: dentro del radio de un núcleo, pero sin vecinos suficientes.
- **Ruido**: ni núcleo ni frontera; queda sin grupo (etiqueta $-1$).

Un clúster crece uniendo núcleos alcanzables por densidad. Detecta formas arbitrarias y atípicos, pero sufre con densidades muy distintas y en alta dimensión. $\varepsilon$ se elige con la curva de distancias al $k$-ésimo vecino (codo).

---

## 2. Aplicación Directa a Big Data e Inteligencia Artificial

### 2.1. K-means a Escala: Mini-Batch, k-means‖ y MapReduce
Lloyd recorre todos los datos en cada iteración ($O(nkKt)$). En Big Data se usan:
- **Mini-Batch K-means** (Sculley, 2010): actualiza los centros con muestras aleatorias pequeñas y una tasa de aprendizaje decreciente por centro. Converge con una fracción del coste y una pérdida de inercia típicamente pequeña.
- **k-means‖** (Bahmani et al., 2012): versión paralela de k-means++ implementada en **Spark MLlib**. Sobremuestrea candidatos en pocas rondas distribuidas y los reduce a $k$ centros.
- **Patrón MapReduce**: la asignación es *map* (cada nodo asigna sus observaciones al centro más cercano y emite sumas parciales) y la actualización es *reduce* (sumar y dividir). Solo viajan $k \times K$ sumas por iteración.

El clustering jerárquico exacto ($O(n^2)$) no escala; se usan variantes como **BIRCH** (resume los datos en un árbol de características CF) o se aplica el árbol sobre los centros de un K-means previo con muchos grupos: el sistema mixto de la sesión llevado a escala.

### 2.2. Cuantización Vectorial e Índices ANN para Búsqueda Semántica
Los sistemas de **RAG** (*Retrieval-Augmented Generation*) y los buscadores semánticos almacenan millones de *embeddings*. Las bases de datos vectoriales (FAISS, Milvus, pgvector) usan K-means como pieza central:
- **IVF (*Inverted File Index*)**: K-means divide el espacio en $k$ celdas (centroides). Cada consulta solo se compara con los vectores de las `nprobe` celdas más cercanas, en lugar de con todos.
- **Product Quantization (PQ)**: parte cada vector en $m$ subvectores y cuantiza cada subespacio con su propio K-means de 256 centros; cada vector se almacena con $m$ bytes.

El compromiso recall/latencia depende directamente de $k$ y de la calidad de la partición: es el mismo dilema de compactación y separación de esta sesión.

### 2.3. Clustering de Embeddings y Descubrimiento de Temas en LLMs
Agrupar *embeddings* de documentos permite descubrir temas sin etiquetas (por ejemplo, el pipeline **BERTopic**: embeddings → UMAP → HDBSCAN → términos representativos por grupo). Consideraciones estadísticas:
- En alta dimensión, las distancias euclídeas se concentran (todas tienden a parecerse); se prefiere la **similitud coseno** o normalizar los vectores ($\lVert x \rVert = 1$, con lo que euclídea y coseno ordenan igual).
- Reducir dimensión antes de agrupar es la versión moderna del sistema **ACP + clustering**.
- Los clústeres se validan con índices internos y con inspección humana; un ARI alto frente a una taxonomía previa no prueba que los temas «existan».

Otro uso: la **deduplicación y curación de corpus de preentrenamiento** (p. ej., SemDeDup) agrupa embeddings con K-means y elimina documentos casi duplicados dentro de cada grupo.

### 2.4. Segmentación de Clientes y Detección de Anomalías
- **Segmentación RFM** (recencia, frecuencia, valor monetario): las variables son muy asimétricas, de modo que se aplica $\log(1+x)$ y estandarización antes de K-means, igual que en el ejercicio del mayorista. Los segmentos son **descriptivos**: su estabilidad (ARI entre ajustes con distintas semillas o algoritmos) debe comprobarse antes de convertirlos en decisiones de negocio.
- **Anomalías**: los puntos de ruido de DBSCAN o las observaciones lejanas de todo centroide (distancia al centro más cercano por encima de un percentil) son candidatos a fraude, fallos de sensores o intrusiones. Isolation Forest y LOF son las alternativas habituales a gran escala.
- **Robustez**: K-means con atípicos extremos puede dedicar un grupo entero a ellos y fusionar los grupos reales; PAM/CLARA o eliminar atípicos antes del ajuste mitiga el problema.

### 2.5. Buenas Prácticas de Gobernanza en Clustering
1. **Separar descubrimiento de validación**: las etiquetas conocidas solo se usan al final, como evaluación externa.
2. **Fijar semillas e informar `n_init`** para que la segmentación sea reproducible.
3. **Documentar escala y distancia**: cambian la partición tanto como el algoritmo.
4. **Medir la estabilidad**: bootstrap de la partición y ARI entre réplicas; un segmento inestable no debe alimentar decisiones automatizadas.
5. **Evitar sesgos**: agrupar con variables sensibles (o sus *proxies*) puede crear segmentos que discriminen en precios o en acceso a servicios; el Reglamento Europeo de IA y el RGPD exigen justificar la finalidad y las variables usadas en la elaboración de perfiles.
