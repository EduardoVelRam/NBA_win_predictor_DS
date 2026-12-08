# Foundational Methodology for Data Science (IBM)

## 1. Business understanding

Proveer un sistema de monitoreo y estimación probabilística de resultados de temporada regular de la NBA. Para cada juego: P(home win), P(away win), marcador esperado y estado de actualización. Para el usuario: seguimiento de equipos, jugadores y lesiones con información trazable. No se incluyen cuotas ni recomendaciones de apuestas.

## 2. Analytic approach

Problema supervisado de clasificación binaria y regresión de margen y total. Se distinguen dos contextos: prepartido (sin conocer los eventos del encuentro) y directo (condicionado al marcador, reloj y eventos observados). Se comparan modelos lineales regularizados y árboles boosting. No se presume una relación causal entre variables y victoria.

## 3. Data requirements

Calendario y metadatos: identificadores, fecha, estado, sede, local/visitante, neutralidad, periodo y reloj. Históricos: marcador, box score por equipo y jugador, play-by-play. Actualización: lista de lesiones con identificador, estado, motivo y hora de captura. Las fechas se consultan en Eastern Time, almacenan con zona horaria UTC en PostgreSQL y muestran por defecto en America/Mexico_City. Los endpoints públicos pueden no cubrir todos los partidos o eventos.

## 4. Data collection

Adaptador ESPN Site API con timeout, reintentos ante 429/5xx, rate limit configurable, sesiones por hilo y descarga de históricos reanudable. Cada juego usa un identificador ESPN estable. Se descartan pretemporada, playoffs y eventos especiales cuando la clasificación del proveedor permite identificarlos. Se busca excluir la final de NBA Cup por metadatos; verificar clasificación del proveedor. Los resúmenes finales solo se marcan completos si pasan validación básica. Lesiones y pronósticos son append-only. PostgreSQL utiliza JSONB para preservar datos semiestructurados.

## 5. Data understanding

Las páginas Team analytics y Player analytics permiten analizar distribuciones, tendencias, variabilidad y cobertura de datos. El reporte de entrenamiento identifica juegos excluidos, fechas y filas por modo. Examinar tamaños de muestra, faltantes, datos duplicados, coherencia entre marcador y box score, equipos no cubiertos, y periodos sin eventos. El backfill reporta errores y puede repetirse. Las métricas históricas no deben reportarse sin verificar cobertura.

## 6. Data preparation

Para cada juego, los perfiles solo usan partidos con inicio al menos cuatro horas antes del corte; es una aproximación conservadora al momento de publicación de resultados, no un registro histórico de disponibilidad real. No se usan resultados del partido objetivo. Se emplean ventanas por temporada, últimos 5 y 10 partidos y suavizado fijo para muestras pequeñas; Elo se contrae entre temporadas. Variables de calendario: descanso por día ET, back-to-back, carga reciente, resultado anterior, fuerza Elo del rival anterior, cambio de sede, neutralidad y head-to-head. No se estima distancia de viaje ni se incorporan cambios de zona horaria como variables explícitas.

Fórmulas (estimaciones, no métricas oficiales de tracking):

- Poss = promedio de FGA + 0.44 FTA - OREB + TOV para ambos equipos.
- ORtg = 100 PTS/Poss; DRtg = 100 OppPTS/Poss; Net = ORtg - DRtg; Pace = Poss × 48 / minutos de juego.
- eFG% = (FGM + 0.5 3PM)/FGA; TS% = PTS/[2(FGA + 0.44 FTA)].
- TOV rate = TOV/(FGA + 0.44 FTA + TOV); OREB rate = OREB/(OREB + OppDREB); FTr = FTA/FGA; 3PAr = 3PA/FGA.
- Game Score = PTS + .4 FGM - .7 FGA - .4(FTA-FTM) + .7 OREB + .3 DREB + STL + .7 AST + .7 BLK - .4 PF - TOV.
- USG% aproximado = (FGA+.44FTA+TOV) individual × duración del juego / (MIN × (FGA+.44FTA+TOV) del equipo).
- Elo: K=20, home advantage=65 Elo, regresión de 25% hacia 1500 entre temporadas.

Las estadísticas de jugador se calculan por aparición; la participación reciente se estima como apariciones/juegos en la ventana. Se agregan los perfiles de rotación y top 3 por minutos esperados, de modo que la dimensionalidad no dependa del roster. Los jugadores recién transferidos o sin historial reciente pueden quedar insuficientemente representados. No se estima RAPM, EPM, BPM ni métricas de tracking propietario.

En vivo: elapsed/remaining se ajusta a cuartos de 12 min y prórrogas de 5 min. Cada estado histórico retiene el último evento de un intervalo aproximado de dos minutos y usa únicamente eventos anteriores. Los estados próximos a final con reloj cero se excluyen hasta que exista un estado de prórroga o el partido termine. Los goles/tiros, faltas y pérdidas del box score completo de un partido no se usan como si fueran conocidos antes de tiempo. El box score live sirve para monitoreo, mientras que el modelo utiliza marcador y eventos observados.

## 7. Modeling

Para cada modo se entrena un clasificador (logística vs HGB) y dos regresores (Ridge vs HGB). Variables: perfiles absolutos de ambos equipos, diferencias, localía, y en live el estado actual. Probabilidades calibradas por logística sobre logits de validación. Margen M y total T se convierten a (T+M)/2 y (T-M)/2, con límite inferior de cero para puntos pendientes; en live se suman al score actual. Se presentan expectativas puntuales, no intervalos predictivos. Las prórrogas futuras se reflejan indirectamente en el target histórico de puntos finales.

Ajuste de lesiones: para cada jugador con historial, `incremental = max(0, appearance - (1 - absence_probability))`; `loss = incremental * max(0, GameScore - .15 * MIN) * .45`. Se asigna ausencia 1.0 Out, .75 Doubtful, .5 Questionable/Day-to-day, .25 Probable. El diferencial away_loss - home_loss se limita a ±15 puntos; se suma al margen y se modifica el logit de probabilidad usando una escala de error de margen de validación. En directo se reduce linealmente por tiempo restante. Estos factores son decisiones iniciales explícitas y NO estimaciones clínicas ni coeficientes validados. La lista de lesiones puede omitir jugadores, y una ausencia persistente ya reflejada en los datos recientes no se penaliza dos veces. Solo reportes anteriores al corte y de máximo 24 horas (configurable) se utilizan. No se asume disponibilidad confirmada al faltar un reporte. La calibración histórica no cubre el ajuste de lesiones.

## 8. Evaluation

División cronológica por fecha: primeras ~65% para ajuste, siguiente ~17% para selección y calibración, último ~18% para test. Todas las observaciones de un juego pertenecen a la misma partición. En vivo se ponderan estados para que cada partido tenga peso igual. Se compara el clasificador con Elo prepartido y un baseline de margen/reloj en directo. Se reportan accuracy, Brier, Log Loss, ROC AUC, curva de calibración y MAE de puntos por equipo. Validación también se usa para selección y calibración; test permanece independiente. No se incluyen intervalos de confianza; sería una extensión con bootstrap por partido.

La evaluación test es del modelo base, pues la API no proporciona retrospectiva de lesiones. Las métricas prospectivas evalúan el último pronóstico prepartido almacenado antes de tipoff, incluyendo los ajustes aplicados. No mezclar estas cifras sin reportar muestra y cobertura. El modelo puede recalibrarse o reevaluarse tras acumular reportes reales.

## 9. Deployment

PostgreSQL local, paquete Python instalable y Streamlit. Worker separado de la interfaz; ciclos de ~30 s, calendario futuro y lesiones cada 5 min. Reentrenamiento diario opcional, cambio atómico del artefacto de modelo; los pronósticos almacenan versión, fecha de entrenamiento, timestamp y ajustes. Las pantallas advierten sobre pronósticos desactualizados, fuente de lesiones ausente y falta de modelos. Si la red falla, se conservan datos previos y se reintenta. No se garantiza disponibilidad de tiempo real ni sincronización perfecta del proveedor.

## 10. Feedback

Monitorear errores de adquisición, cobertura de partidos y jugadores, Log Loss, Brier, MAE y desempeño por estado de juego. La pestaña Model evaluation registra resultados retrospectivos y prospectivos. Prioridades de extensión: archivo histórico de lesiones fechado antes de cada tipoff y mapeado a ESPN IDs, validación walk-forward multitemporada, calibración por cuarto, modelo específico para prórrogas, roster/lineups oficiales, distancia de viaje y métricas de jugador durante el directo. Revisar también derechos de uso antes de publicar datos. 
