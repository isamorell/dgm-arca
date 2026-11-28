### Resumen por cerebro

| Métrica | thinking (JSON) | thinking (código) | base (JSON) | base (código) |
|---|---|---|---|---|
| Éxito en las tareas principales | 5/20 (25 %) | 2/20 (10 %) | 1/20 (5 %) | 2/20 (10 %) |
| Éxito fiel (correcto y con las herramientas requeridas) | 1/20 (5 %) | 0/20 (0 %) | 0/20 (0 %) | 0/20 (0 %) |
| Llegan a final_answer | 18/20 (90 %) | 17/20 (85 %) | 14/20 (70 %) | 11/20 (55 %) |
| Casos de borde acertados | 2/5 (40 %) | 0/5 (0 %) | 0/5 (0 %) | 0/5 (0 %) |
| Pasos sin llamada válida | 11/60 (18 %) | 15/67 (22 %) | 3/63 (5 %) | 0/110 (0 %) |
| Respuestas vacías | 0/20 (0 %) | 0/20 (0 %) | 0/20 (0 %) | 0/20 (0 %) |
| Usa la base de conocimiento (si la necesita) | 10/18 (56 %) | 7/18 (39 %) | 3/18 (17 %) | 10/18 (56 %) |
| Pasos medios | 3.0 | 3.4 | 3.1 | 5.5 |
| Tokens medios | 9644 | 14732 | 6819 | 35914 |

### Por qué fallan las tareas principales

| Clase de fallo | thinking (JSON) | thinking (código) | base (JSON) | base (código) |
|---|---|---|---|---|
| No llega a dar una respuesta (se agotan los pasos o no hay llamada válida) | 2/20 (10 %) | 3/20 (15 %) | 6/20 (30 %) | 9/20 (45 %) |
| Llama a final_answer pero sin respuesta | 0/20 (0 %) | 0/20 (0 %) | 0/20 (0 %) | 0/20 (0 %) |
| Responde sin usar las herramientas necesarias | 10/20 (50 %) | 14/20 (70 %) | 13/20 (65 %) | 9/20 (45 %) |
| Usa las herramientas necesarias pero el resultado es incorrecto | 3/20 (15 %) | 1/20 (5 %) | 0/20 (0 %) | 0/20 (0 %) |

### Llamadas a herramientas

| Métrica | thinking (JSON) | thinking (código) | base (JSON) | base (código) |
|---|---|---|---|---|
| Llamadas por tarea | 1.6 | 0.7 | 2.3 | 7.0 |
| Llamadas por paso | 0.52 | 0.21 | 0.73 | 1.27 |
| Pasos con más de una llamada | 0/60 | 1/67 | 0/63 | 41/110 |

### Tareas que solo resuelve uno de los dos

* `thinking`: solo JSON t01, t06, t15; solo código -
* `base`: solo JSON -; solo código t11
