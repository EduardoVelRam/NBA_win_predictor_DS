# Validación local y aceptación

## Verificación de la fuente

Antes de descargar miles de juegos, confirmar que la red local accede a ESPN y que el esquema devuelto coincide con el adaptador:

```bash
python - <<'PY'
from datetime import date
from nba_predictor.api import NBAClient
c=NBAClient()
for g in c.scoreboard(date(2025,1,1))[:1]:
    print(g)
    s=c.summary(g['id'])
    print('Boxscore:',list(s['boxscore']), 'Plays:',len(s.get('plays',[])))
print('Injury entries:',len(c.injuries()))
PY
```

Si hay 403/429 o timeout, revisar conectividad, reducir frecuencia (`HTTP_INTERVAL`) y reintentar después; no eludir restricciones. Si el esquema cambia, adaptar `api.py`/`features.py` y actualizar pruebas. El entorno de entrega no permitió conexión DNS con ESPN, por lo que la integración externa no está certificada.

## PostgreSQL y smoke test

```bash
docker compose up -d --wait
nba-predictor init-db
nba-predictor backfill --start 2025-01-01 --end 2025-01-01
docker compose exec postgres psql -U nba -d nba -c 'SELECT state, count(*), count(*) FILTER (WHERE final_summary) AS final FROM games GROUP BY state;'
```

Debe haber partidos finalizados y resúmenes válidos si la fuente responde. Ejecutar backfill de nuevo: `games.id` evita duplicados y los resúmenes completos no se solicitan otra vez. Si no hay filas, revisar logs y la estructura devuelta. Luego ampliar históricos antes de entrenar.

## Pruebas de aceptación con datos reales

| Prueba | Criterio |
|---|---|
| Backfill | Verificar cobertura de fechas, equipos y box scores. Investigar errores. |
| Entrenamiento | `reports/model_report.json` contiene fechas, muestras, candidatos, métricas y calibración. Confirmar modelo live no nulo. |
| Próxima jornada | Dos probabilidades que suman 100% (salvo redondeo) y marcador esperado. Sede y hora correctas. |
| Directo | Cambios de reloj/marcador reflejados en ciclos sucesivos, marcador proyectado no inferior al actual y timeline con versiones. |
| Lesiones | Reporte con timestamp y estados. Comparar manualmente con reporte oficial, probar caso Out con historial y ausencia persistente. |
| Cierre | Tras el final, el encuentro pasa a recientes; las predicciones anteriores quedan almacenadas para evaluación. |
| Falla de API | Detener conectividad temporalmente; no debe generarse un marcador artificial. Verificar advertencia de desactualización. |
| Interfaz | Comprobar las cinco vistas, etiquetas en inglés y ausencia de excepciones. |

El test automatizado incluido comprueba parsing, ausencia de uso del partido objetivo, ajuste de lesiones, reloj de prórroga, partición temporal, serialización y pronóstico de ambas modalidades sobre fixtures artificiales. No constituye una validación de precisión deportiva.
