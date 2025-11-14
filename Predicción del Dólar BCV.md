**Predicción del Dólar BCV** 

Este pequeño programa predice cuánto costará el dólar oficial del BCV en el futuro usando inteligencia artificial (IA) y datos reales del BCV\*\*.

**¿Qué hace?**

1\. Obtiene el dólar de hoy del BCV, aplicando tanto finace Yahoo, como el sitio oficial del Banco central.

2\. Usa los últimos 90 días de precios (de Yahoo Finance) para entrenar una IA.

3\. Predice el dólar para una fecha futura (ej: 2025-11-15).

4\. Muestra un gráfica con el pasado, presente y futuro.

5\. Te deja descargar el gráfico en PNG.

**¿Cómo lo hace?**

| 1. Scraping BCV | Va al sitio, lee el dólar oficial. 

| 2. Datos históricos | Usa `USDVES=X` de Yahoo Finance (últimos 90 días). |

| 3. IA (LSTM o GRU) | Entrena una red neuronal para aprender la tendencia. |

| 4. Estabilidad | Si la IA falla (MAPE alto), usa una \*\*línea recta\*\* (más segura). |

| 5. Predicción\*\* | Combina IA + tendencia real + límites para no dar valores fuera de lo común. 


**¿Qué es MSE y MAPE**

| MSE | Error promedio al cuadrado (en Bs²) - Menor = mejor\*\* |

| MAPE| Error en porcentaje (%) < 5% = excelente - >10% = usa línea recta\*\* |



> Ejemplo:  

> MAPE: 2.3%  → La predicción se equivoca solo 2.3% en promedio.  

> MSE: 15.4  → Error pequeño 


**¿Para qué sirve?**


\- Saber cuánto valdrá el dólar oficial mañana, en 3 días, etc.

\- Comparar LSTM vs GRU(qué modelo es mejor).

\- Tener un gráfico profesional para informes.

En el archivo que le estamos pasando colocamos dos código uno que usa Keras y TensorFlow y otro que aplica PyTorch, ambas son lbrerias para entranamiento de aprendizaje pronfundo pero PyTorch es mas actualizada, flexible, moderno y potente para modelos personalizados, sin emabargo ambos condigos funcionan al 70%, aplicando la predicción con Redes Neuronales reccurentes (LSTM Y GRU).

 