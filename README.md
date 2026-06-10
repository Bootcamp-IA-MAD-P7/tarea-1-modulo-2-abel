# Parte 1: Análisis Exploratorio de Datos (EDA)

---

## 1. ¿Qué es el EDA y cuál es su propósito en el análisis de datos?

**EDA (Exploratory Data Analysis)** es un enfoque de análisis de datos que utiliza métodos visuales y estadísticos para descubrir patrones, detectar anomalías, probar hipótesis y verificar supuestos.

**Propósito principal:** Entender la estructura y las características fundamentales de los datos antes de aplicar modelos complejos o tomar decisiones.

**Beneficios del EDA:**

- Identificar errores en los datos
- Generar preguntas o hipótesis
- Guiar la elección de técnicas estadísticas o de machine learning

> **Ejemplo:** Antes de predecir precios de viviendas, un EDA podría revelar que los precios siguen una distribución asimétrica (sesgo positivo), lo que sugiere aplicar una transformación logarítmica.

---

## 2. Tipos de datos en un EDA

| Tipo | Descripción | Ejemplo |
|------|-------------|---------|
| **Numérico continuo** | Puede tomar cualquier valor dentro de un rango | Altura (1.75 m), temperatura (23.5°C) |
| **Numérico discreto** | Solo valores enteros contables | Número de hijos (0, 1, 2), edad en años |
| **Categórico nominal** | Categorías sin orden | Color (rojo, azul), país, género |
| **Categórico ordinal** | Categorías con orden | Nivel educativo (básico, medio, superior) |
| **Fecha/Hora** | Secuencias temporales | 2024-01-15, 14:30:00 |

```python
# Ejemplo de identificación de tipos en pandas
import pandas as pd

df = pd.DataFrame({
    'edad': [25, 30, 35],                              # numérico
    'nombre': ['Ana', 'Luis', 'Carlos'],               # categórico
    'fecha': ['2024-01-01', '2024-01-02', '2024-01-03']  # fecha
})

print(df.dtypes)
```

---

## 3. Diferencia entre análisis univariado, bivariado y multivariado

| Tipo | Descripción | Técnicas comunes | Ejemplo |
|------|-------------|------------------|---------|
| **Univariado** | Analiza una sola variable | Histograma, boxplot, media, mediana | Distribución de edades |
| **Bivariado** | Analiza relación entre dos variables | Dispersión, correlación, tabla de contingencia | Horas de estudio vs. nota de examen |
| **Multivariado** | Analiza tres o más variables | Mapas de calor, PCA, pairplots | Ingresos + edad + educación + gasto |

```python
# Ejemplo de cada tipo

# Univariado
df['edad'].describe()

# Bivariado
df.plot.scatter(x='horas_estudio', y='nota')

# Multivariado
import seaborn as sns
sns.pairplot(df[['edad', 'ingreso', 'gasto']])
```

---

## 4. Estadística descriptiva

Es la rama de la estadística que resume y describe las características principales de un conjunto de datos.

**Medidas incluidas:**

- **Tendencia central:** media, mediana, moda
- **Dispersión:** rango, varianza, desviación estándar, IQR
- **Forma:** asimetría (skewness), curtosis
- **Posición:** percentiles, cuartiles

```python
# Ejemplo en pandas
import pandas as pd

df = pd.DataFrame({'edad': [18, 22, 25, 25, 30, 35, 80]})
print(df['edad'].describe())

# Salida:
# count     7.00
# mean     33.57
# std      21.32
# min      18.00
# 25%      23.50
# 50%      25.00  # Mediana
# 75%      32.50
# max      80.00
```

> **Interpretación:** La media (33.57) es mayor que la mediana (25) debido al outlier (80 años).

---

## 5. Limpieza de datos

**Definición:** Proceso de detectar y corregir (o eliminar) errores e inconsistencias en un conjunto de datos.

**Tareas principales:**

| Tarea | Descripción | Métodos |
|-------|-------------|---------|
| **Valores nulos** | Datos faltantes | Eliminar, imputar (media / mediana / moda / modelo) |
| **Duplicados** | Filas repetidas | `drop_duplicates()` |
| **Outliers** | Valores extremos | Recorte, winsorización, transformación |
| **Normalización** | Escalar variables | Min-Max, Z-score |
| **Corrección de tipos** | Convertir formatos | `astype()`, `to_datetime()` |
| **Estandarización** | Unificar categorías | `replace()`, `map()` |

```python
# Ejemplo práctico de limpieza
import pandas as pd
import numpy as np

# Datos sucios
df = pd.DataFrame({
    'nombre': ['Ana', 'Ana', 'Luis', None],
    'edad':   [25, 25, 'treinta', 30],
    'ingreso': [3000, 3000, 1000000, 2800]
})

# 1. Eliminar duplicados
df = df.drop_duplicates()

# 2. Manejar nulos
df['nombre'] = df['nombre'].fillna('Desconocido')

# 3. Corregir tipos erróneos
df['edad'] = pd.to_numeric(df['edad'], errors='coerce')

# 4. Tratar outliers (winsorización al percentil 99)
limite = df['ingreso'].quantile(0.99)
df['ingreso'] = np.where(df['ingreso'] > limite, limite, df['ingreso'])

print(df)
```

---

## 6. Papel de pandas, matplotlib y seaborn en un EDA

| Librería | Rol principal | Ejemplos de uso |
|----------|---------------|-----------------|
| **pandas** | Manipulación y análisis | `df.describe()`, `df.isnull().sum()`, `df.groupby()` |
| **matplotlib** | Visualización base | `plt.hist()`, `plt.boxplot()`, `plt.scatter()` |
| **seaborn** | Visualización estadística avanzada | `sns.pairplot()`, `sns.heatmap()`, `sns.boxplot()` |

```python
# Ejemplo integrado de las tres librerías
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# pandas: carga y limpieza
df = pd.read_csv('datos.csv')
df_clean = df.dropna()

# seaborn: gráfico principal
sns.boxplot(data=df_clean, x='categoria', y='valor')

# matplotlib: personalización
plt.title('Distribución de valores por categoría')
plt.xlabel('Categoría')
plt.ylabel('Valor')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

---

## 7. Matriz de correlación

**Definición:** Tabla que muestra los coeficientes de correlación entre múltiples variables numéricas.

**Coeficiente de Pearson (r):**

- `r ≈ 1` → correlación positiva fuerte
- `r ≈ -1` → correlación negativa fuerte
- `r ≈ 0` → sin correlación lineal

**Utilidad en EDA:**

- Identificar redundancias (multicolinealidad)
- Descubrir relaciones inesperadas
- Guiar la selección de features para modelos

```python
# Ejemplo: matriz de correlación con seaborn
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Datos de ejemplo
df = pd.DataFrame({
    'peso':    [70, 80, 90, 100, 110],
    'consumo': [8,  9,  10, 11,  12],
    'mpg':     [30, 25, 20, 18,  15]
})

# Calcular correlación
corr_matrix = df.corr()
print(corr_matrix)

# Visualizar con heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f')
plt.title('Matriz de Correlación')
plt.show()

# Resultado esperado:
# peso vs consumo:  1.00 (positiva perfecta)
# peso vs mpg:     -1.00 (negativa perfecta)
```

---

## 8. Outliers (valores atípicos)

**Definición:** Observaciones que se desvían significativamente del resto de los datos.

### Métodos de detección

| Método | Descripción | Umbral común |
|--------|-------------|--------------|
| **Boxplot (IQR)** | Valores fuera de 1.5 × IQR | Q1 − 1.5×IQR y Q3 + 1.5×IQR |
| **Z-score** | Distancia en desviaciones estándar | \|Z\| > 3 |
| **Isolation Forest** | Modelo de machine learning | Variable según modelo |

### Métodos de tratamiento

| Método | Cuándo usar |
|--------|-------------|
| **Eliminación** | Errores claros o pocos outliers |
| **Winsorización** | Reemplazar por percentil límite (ej. p99) |
| **Transformación** | Aplicar log, raíz cuadrada, Box-Cox |
| **Imputación separada** | Tratar como categoría especial |

```python
# Ejemplo completo de detección y tratamiento
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Datos con outlier
df = pd.DataFrame({'ingreso': [3000, 3200, 3100, 3300, 3150, 100000]})

# 1. Detección visual
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.boxplot(df['ingreso'])
plt.title('Boxplot - Outlier visible')

# 2. Detección con IQR
Q1 = df['ingreso'].quantile(0.25)
Q3 = df['ingreso'].quantile(0.75)
IQR = Q3 - Q1
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

outliers = df[(df['ingreso'] < limite_inferior) | (df['ingreso'] > limite_superior)]
print(f"Outliers detectados:\n{outliers}")

# 3. Tratamiento con winsorización (percentil 99)
p99 = df['ingreso'].quantile(0.99)
df['ingreso_winsorized'] = np.where(df['ingreso'] > p99, p99, df['ingreso'])

# 4. Verificar resultado
plt.subplot(1, 2, 2)
plt.boxplot(df['ingreso_winsorized'])
plt.title('Después de winsorización')
plt.tight_layout()
plt.show()
```

---

## 9. Hipótesis testing (Prueba de hipótesis)

**Definición:** Procedimiento estadístico para decidir si una afirmación sobre una población es plausible, basándose en evidencia muestral.

### Componentes clave

| Componente | Descripción |
|------------|-------------|
| **H₀ (hipótesis nula)** | Afirmación de "no efecto" o "no diferencia" |
| **H₁ (hipótesis alternativa)** | Lo que se quiere demostrar |
| **Valor p** | Probabilidad de observar los datos si H₀ es cierta |
| **α (nivel de significancia)** | Umbral (común: 0.05) |

> **Regla de decisión:** Si `p < α` → Rechazar H₀ (evidencia significativa)

**Utilidad en EDA:**

- Confirmar si diferencias observadas en gráficos son significativas
- Comparar grupos (prueba t, ANOVA)
- Evaluar relaciones bivariadas (chi-cuadrado, correlación con significancia)

```python
# Ejemplo: prueba t para comparar dos grupos
from scipy import stats
import pandas as pd

# Datos: ventas en dos regiones
df = pd.DataFrame({
    'region': ['A']*30 + ['B']*30,
    'ventas': list(range(80, 110)) + list(range(85, 115))
})

# Separar grupos
ventas_A = df[df['region'] == 'A']['ventas']
ventas_B = df[df['region'] == 'B']['ventas']

# Prueba t de dos muestras (independientes)
t_stat, p_value = stats.ttest_ind(ventas_A, ventas_B)

print(f"Estadístico t: {t_stat:.4f}")
print(f"Valor p: {p_value:.4f}")

# Interpretación
alpha = 0.05
if p_value < alpha:
    print("Rechazamos H₀: Diferencia significativa entre regiones")
else:
    print("No rechazamos H₀: No hay evidencia de diferencia significativa")

# Visualización de la comparación
import seaborn as sns
import matplotlib.pyplot as plt

sns.boxplot(data=df, x='region', y='ventas')
plt.title(f"Comparación de ventas por región (p = {p_value:.4f})")
plt.show()
```

---

## Resumen: flujo de trabajo en EDA

```
1. Carga de datos (pandas)
         ↓
2. Limpieza (valores nulos, duplicados, outliers)
         ↓
3. Análisis univariado (estadística descriptiva + histogramas)
         ↓
4. Análisis bivariado (correlaciones + gráficos de dispersión)
         ↓
5. Análisis multivariado (matriz de correlación + pairplots)
         ↓
6. Pruebas de hipótesis (confirmar hallazgos)
         ↓
7. Conclusiones y preparación para modelado
```

---

## Referencias rápidas de código

```python
df.head()                       # Primeras filas
df.info()                       # Info de tipos y nulos
df.describe()                   # Estadística descriptiva
df.isnull().sum()               # Conteo de nulos
df.duplicated().sum()           # Conteo de duplicados
df.corr()                       # Matriz de correlación
df.groupby('categoria').mean()  # Agregaciones
```