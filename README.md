# NBA Win Predictor

Sistema de ciencia de datos para pronosticar la probabilidad de victoria y el marcador final esperado de partidos de temporada regular de la NBA, antes del encuentro y durante el juego. Incluye un centro de seguimiento de partidos, estadísticas de jugadores y equipos, lesiones y evaluación de modelos. Proyecto de portafolio con metodología IBM Foundational Methodology for Data Science (FMDS).

**Estado:** implementación local reproducible; requiere adquisición inicial de datos reales y entrenamiento. No incluye predicciones ni métricas reales precalculadas. Las pruebas automatizadas usan únicamente fixtures artificiales y no se incorporan a la aplicación.

## Funcionalidades

| Módulo | Función |
|---|---|
| Game center | Jornada siguiente (hasta 7 días de calendario), marcador actual, probabilidades complementarias, marcador final esperado, historial de predicciones, box score y eventos en vivo. |
| Team analytics | Récord, eficiencia ofensiva/defensiva, Net Rating, Pace, TS%, eFG%, Elo, tendencias y estadísticas por partido. |
| Player analytics | Perfiles de los últimos diez partidos del equipo, minutos, puntos, rebotes, asistencias, robos, tapones, pérdidas, TS%, USG% aproximado, Game Score y +/-; logs individuales de temporada. |
| Injury report | Reportes actuales, hora de adquisición, estados, motivos y pérdida incremental de impacto estimada. |
| Model evaluation | Accuracy, Brier score, Log Loss, ROC AUC, MAE del marcador, calibración, comparación con baselines y evaluación prospectiva. |

## Instalación (Ubuntu / Linux)

Recomendado Python 3.12 o 3.13, Docker Engine con Compose v2 y una conexión a internet. Se declara compatibilidad Python 3.11–3.14, sujeta a disponibilidad de wheels de las dependencias. El sistema no requiere GPU ni claves API. No se incluyen dependencias binarias ni credenciales reales.

```bash
cd nba_win_predictor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp .env.example .env
docker compose up -d --wait
nba-predictor init-db
```

Si ya tienes PostgreSQL, crea una base de datos y un usuario local, actualiza `DATABASE_URL` en `.env` y omite Docker. El usuario debe poder crear tablas e índices. Las credenciales de ejemplo son exclusivamente de desarrollo; no expongas PostgreSQL a internet. El compose enlaza el puerto solamente a localhost.

### 1. Descargar partidos históricos

```bash
nba-predictor backfill --seasons 2
```

Descarga las dos temporadas anteriores más la temporada en curso, según la fecha del sistema. El calendario se solicita por fecha (zona Eastern Time); después se descargan los resúmenes de los partidos finalizados. Es un proceso de miles de peticiones: puede tardar considerablemente según conexión y límites del proveedor. PostgreSQL conserva avances; ejecutar nuevamente recupera resúmenes faltantes. Se reportan fechas y juegos fallidos al final; revisarlos antes de entrenar.

Para empezar con un alcance más reducido de la temporada en curso:

```bash
nba-predictor backfill --seasons 0
```

También puedes elegir fechas arbitrarias (ISO):

```bash
nba-predictor backfill --start 2025-10-01 --end 2026-04-12
```

La cobertura mínima de entrenamiento es 80 juegos válidos y 15 fechas; las particiones necesitan ambas clases. Se recomienda más de una temporada para evaluar generalización. No existe modo demo en producción: si faltan datos, se indica indisponibilidad, no se inventa una probabilidad.

### 2. Entrenar

```bash
nba-predictor train
```

Genera `models/forecast.joblib` y `reports/model_report.json`. Los modelos de victoria y marcador se entrenan por separado para prepartido y directo. Si faltan eventos históricos para el modelo live, el prepartido permanece disponible y el reporte explica el error. Los modelos se seleccionan con validación temporal y se evalúan sobre un período posterior no usado en el ajuste. Para reducir consumo de CPU puedes ejecutar `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nba-predictor train`.

### 3. Actualización automática y aplicación

Terminal 1 (activar el entorno virtual):

```bash
nba-predictor watch --interval 30 --retrain-daily
```

Terminal 2 (activar el mismo entorno virtual):

```bash
python -m streamlit run app/dashboard.py
```

Abre `http://localhost:8501`. La interfaz está en inglés, los comentarios y la documentación en español. El proceso `watch` es un worker local que debe permanecer ejecutándose; Streamlit únicamente consulta PostgreSQL. El worker consulta hoy/ayer aproximadamente cada 30 segundos y el calendario futuro, lesiones y pronósticos prepartido cada cinco minutos. Las frecuencias son objetivos, no garantías: si una petición o entrenamiento tarda más, el siguiente ciclo se retrasa. `--retrain-daily` entrena al arrancar y una vez por fecha ET; conserva el modelo anterior ante errores. Puedes omitir la opción y entrenar manualmente. En ese caso los datos se actualizan, pero los parámetros del modelo permanecen fijos. Un solo ciclo manual: `nba-predictor refresh`.

Para detener, usa Ctrl+C en cada terminal; `docker compose stop` conserva los datos. Para volver al proyecto: `docker compose up -d --wait`, activa `.venv` y ejecuta los dos procesos. No uses `docker compose down -v` salvo que quieras borrar la base.

## Fuentes de datos

ESPN Site API v2 (gratuita, pública, no oficial, sin API key):

- `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates=YYYYMMDD`
- `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event=EVENT_ID`
- `https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries`

Se utiliza un proveedor común para evitar mezclar identificadores de jugadores, equipos y juegos. Referencias técnicas: [SportsDataverse NBA Site API](https://py.sportsdataverse.org/docs/nba/reference/site), [ESPN endpoints](https://github.com/AndrewC776/ESPN-API/blob/main/docs/sports/basketball.md). Para contraste manual de lesiones: [NBA Official Injury Report](https://www.nba.com/players/injury-report). Esta última fuente **no** se descarga automáticamente en esta versión. Los endpoints públicos no tienen SLA ni contrato formal de API, pueden cambiar, limitar peticiones o devolver datos retrasados. Revisa las condiciones de uso y permisos del proveedor antes de redistribuir datos o desplegar comercialmente. No se redistribuyen datos deportivos en el ZIP.

## Modelado y metodología

- Prepartido: perfiles por temporada, últimas 5 y 10 apariciones del equipo, Elo, calendario, localía, sede neutral, descanso, back-to-back, carga de juegos de 4 y 7 días, resultado previo, rival previo, cambio de sede, enfrentamientos recientes, perfiles de rotación y tres jugadores con más minutos esperados. Las diferencias home-away se incluyen junto con variables absolutas.
- Directo: variables previas, marcador y diferencia actuales, periodo, segundos restantes, ritmo anotador, anotación reciente a 2/5 minutos, faltas y pérdidas identificadas en el play-by-play. Los modelos históricos se entrenan con estados observados cada ~2 minutos, ponderados para no sobrerrepresentar juegos con más eventos. La aplicación puede predecir cada ciclo con estados más frecuentes. Las estadísticas individuales en vivo se muestran en la interfaz; no todas se incluyen directamente como variables del modelo live.
- Clasificación: regresión logística regularizada y histogram gradient boosting; selección por Log Loss en validación, calibración sigmoidal. Regresión: Ridge y histogram gradient boosting, selección por MAE; predicción de margen y total (restantes en vivo), convertidos a puntos esperados por equipo. Las probabilidades no se derivan del marcador redondeado, por lo que pueden diferir del ganador sugerido por el score esperado. No es un modelo de apuestas ni garantiza un resultado.
- Lesiones: cada reporte se conserva con hora de captura; se pondera la ausencia según estado y minutos/participación y Game Score previos. El impacto incremental se aplica al margen esperado y a la probabilidad, disminuyendo con el tiempo restante. No se utiliza el resultado final para conocer la disponibilidad futura. **El ajuste es heurístico, no un efecto causal ni un coeficiente aprendido de lesiones históricas**. No se dispone de un archivo retrospectivo de lesiones integrado; la evaluación histórica corresponde al modelo base sin ese ajuste. Los nuevos reportes permitirán medir rendimiento prospectivo. El feed actual no es específico por encuentro futuro; un reporte puede cambiar antes del partido. Un jugador sin historial reciente en ese equipo no tiene pérdida cuantificada. Durante el directo se utiliza el último reporte disponible antes de tipoff y no se modelan nuevas lesiones ocurridas durante el juego.

El documento [FMDS](docs/FMDS.md) explica las diez fases, las decisiones técnicas, las fórmulas, el control temporal y las limitaciones.

## Arquitectura

```text
ESPN API -> NBAClient -> ETL / worker -> PostgreSQL (JSONB + metadatos)
                                |           |
                                |           +--> Streamlit
                                +--> Features -> modelos -> predicciones -> PostgreSQL
                                             ^
                                  backfill / entrenamiento temporal
```

```text
nba_win_predictor/
├── app/dashboard.py              # Interfaz en inglés
├── src/nba_predictor/
│   ├── api.py                    # Adaptador HTTP y normalización
│   ├── config.py                 # Variables de entorno
│   ├── db.py                     # Esquema y consultas PostgreSQL
│   ├── features.py               # Métricas, perfiles y estados live
│   ├── model.py                  # Selección, evaluación y predicción
│   ├── service.py                # ETL / actualización
│   └── cli.py                    # Comandos de consola
├── tests/test_core.py
├── docs/FMDS.md
├── docs/VALIDATION.md
├── compose.yaml
├── .env.example
├── pyproject.toml
└── README.md
```

La base conserva juegos, resúmenes finales, eventos, instantáneas de directo, lesiones y pronósticos. Los modelos serializados son artefactos de ejecución locales, no una segunda base de datos. Nunca cargues archivos joblib de fuentes no confiables.

## Pruebas y límites de esta entrega

```bash
pytest -q
python -m compileall -q src app
```

Se incluye prueba de entrenamiento/predicción extremo a extremo con datos de prueba. El entorno de creación no tiene acceso DNS al endpoint ESPN ni una instancia PostgreSQL/Streamlit instalada; no se verificó la integración real, la apariencia del dashboard ejecutándose ni el rendimiento predictivo real. La guía [VALIDATION](docs/VALIDATION.md) indica cómo comprobarlo en tu equipo. Para portafolio, publicar las métricas solamente después de la adquisición, entrenamiento y validación real.
