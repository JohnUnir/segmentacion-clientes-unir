# Segmentación de clientes con k-means y PCA

Actividad 1 de Machine Learning Aplicado a Negocios (UNIR).

## Cómo ejecutarlo

Requiere Python 3.10 o superior. Con `marketing_campaign.csv` en la misma carpeta que el script:

    pip install -r requirements.txt
    python segmentacion_clientes.py

El script usa la semilla 42 y vuelve a crear las carpetas `imagenes/` y `resultados/`.

## Qué produce

| Archivo | Contenido |
|---|---|
| `resultados/metricas_k.csv` | Inercia, silueta, Davies-Bouldin y tamaño de los grupos para k de 2 a 8 |
| `resultados/perfil_segmentos.csv` | Medias de cada segmento |
| `resultados/clientes_segmentados.csv` | Cada cliente con su segmento |
| `resultados/estabilidad.csv` | Índice de Rand ajustado frente a otras semillas y sin los registros con atributos iguales salvo el ID |
| `resultados/comparacion_k2.csv` | Perfiles con k=2 y de qué segmento de k=4 viene cada cliente |
| `resultados/cargas_pca.csv` | Peso de cada variable en los dos componentes |
| `resultados/log.json` | Conteos de la limpieza |
| `imagenes/atipicos.png` | Ingreso y edad con el límite usado |
| `imagenes/eleccion_k.png` | Las tres métricas por valor de k |
| `imagenes/pca_segmentos.png` | Segmentos proyectados en dos componentes |

## Decisiones de limpieza

No se elimina ningún cliente (2.240).

- **Duplicados:** se define como el mismo ID repetido; no hay ninguno. Hay 182 filas iguales en todo salvo el ID. Eso no prueba que sean la misma persona, así que se conservan.
- **Ingresos nulos (24):** se imputan con la mediana de su nivel educativo.
- **Datos poco plausibles:** un ingreso de 666.666 y tres edades de más de 90 años (114 a 121). Se tratan como probables errores de registro, un supuesto que no puede verificarse, y se imputa solo ese dato.
- **Ingresos altos (7):** se consideran plausibles y se conservan. Solo para calcular distancias se recortan al límite IQR×1,5.

## Elección de k

El codo no muestra un quiebre claro. La silueta es máxima con k=2 (0,252), pero esos dos grupos solo separan por nivel de gasto (`resultados/comparacion_k2.csv`):

| Grupo con k=2 | Clientes | Gasto medio | Respuesta última campaña | Compras con oferta |
|---|---|---|---|---|
| A | 1.040 | 1.128 | 21 % | 2,1 |
| B | 1.200 | 154 | 10 % | 2,6 |

Con k=4 la silueta es la segunda mejor (0,224) y Davies-Bouldin es el menor (1,55). Además aparecen dos grupos que k=2 oculta: 129 clientes con 65 % de respuesta (128 quedaban dentro del grupo A) y las familias con 4,9 compras con oferta (repartidas en 226 en A y 264 en B).

## Segmentos

| Segmento | Clientes | Rasgos principales |
|---|---|---|
| 1. Alto gasto receptivo | 129 | Gasto medio 1.573; 65 % respondió a la última campaña; pocos con hijos |
| 2. Alto gasto habitual | 693 | Gasto medio 1.094; 55,8 % del gasto total |
| 3. Sensibles a promociones | 490 | 4,9 compras con oferta; el 96 % tiene hijos |
| 4. Bajo gasto | 928 | Gasto medio 80; 6,5 visitas web al mes |

La presentación propone una campaña para cada segmento. Son propuestas que no se han ejecutado.

## Limitaciones

- La silueta es baja y los grupos se solapan.
- El resultado depende de las variables elegidas y k-means supone grupos compactos.
- Las campañas aceptadas forman parte del modelo e influyen en que el segmento 1 destaque en respuesta.
- Los dos componentes del PCA muestran el 52 % de la varianza.
- Los clientes se registraron entre 2012 y 2014 y los datos no incluyen márgenes.
- Las imputaciones se basan en supuestos.

## Datos

Patel, A. (2021). *Customer personality analysis* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
