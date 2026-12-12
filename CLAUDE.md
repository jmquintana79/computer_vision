# CLAUDE.md

Guía para Claude Code en este repositorio. Lee `README.md` y `TODO.md` antes de empezar una tarea.

`TODO.md` lista los capítulos pendientes con una breve explicación. Mantenlo al día sin que el
usuario lo pida: cuando un capítulo (o una tarea de la lista) quede terminado, elimínalo de
`TODO.md` en el mismo commit.

## Proyecto

Proyecto para aprender computer vision con deep learning y PyTorch de forma práctica: un capítulo
por aplicación, de menor a mayor complejidad (lista en el README), con código, guía y dashboard.

- Paquete: `src/computer_vision/` · tareas: `tasks/` (invoke) · tests: `tests/` (pytest).
- Python `~3.11`, Poetry 1.8, entorno virtual en `.venv` (`source .venv/bin/activate`).
- Documentación en cuatro piezas:
    - `docs/guide/`: la guía en Markdown. Es la fuente de la web de MkDocs Material
      (`mkdocs.yml`, `invoke docs.build` genera `docs/site/`). Un capítulo pendiente es un archivo
      (`NN_slug.md`); uno con ejemplo es una carpeta `NN_slug/` con `index.md`, `teoria.md`,
      `implementacion.md` y `resultados.md`, más el notebook copiado (ver `nav` en `mkdocs.yml`).
    - `notebooks/NN_slug.ipynb`: la ejecución paso a paso, guardada con sus salidas. Importa el
      código de `src/`, no lo duplica. `invoke docs.build` lo copia como
      `docs/guide/NN_slug/notebook.ipynb`.
    - `dashboards/NN_slug.html`: los resultados del modelo, generados desde
      `data/results/NN_slug/` (`invoke dashboards.build`). Se versionan.
    - `docs/api/`: referencia del código generada con pdoc (`invoke docs.api`).
- Los fragmentos de código de la guía se incluyen desde `src/` con `pymdownx.snippets`
  (`--8<-- "src/...py:seccion"`), delimitados en el código por comentarios
  `# --8<-- [start:seccion]` y `# --8<-- [end:seccion]`. No los borres sin revisar la guía: un
  fragmento que falta rompe `invoke docs.build`.
- No se versionan: `data/` (salvo los `.gitkeep`), `docs/api/`, `docs/site/`,
  `docs/guide/dashboards/` y `docs/guide/*/notebook.ipynb`.

## Trabajo con el usuario

- El usuario escribe en español: responde en español.
- Cuando el usuario diga "solo responde", "responde sin hacer nada" o similar, responde a la
  pregunta sin editar archivos ni ejecutar cambios.
- Commit, push y tags solo cuando el usuario lo pida.

## Idioma

- **Español:** README, la guía y cualquier Markdown, y todo texto de los HTML (dashboards
  incluidos, también las cadenas que les llegan desde Python).
- **Inglés:** el código Python: nombres, comentarios, docstrings y cabeceras.

## Convenciones de código

- Type hints en todo (mypy `strict`), docstrings estilo Google (`Args:`, `Returns:`, `Raises:`) y
  comentarios que expliquen el *porqué*. Sigue el estilo del código de alrededor.
- Las rutas salen de `computer_vision.config` (nunca escritas a mano).
- Los submódulos nuevos de paquetes con `__all__` se añaden a él para que pdoc los documente.
- En la guía, MkDocs (Python-Markdown) exige una línea en blanco antes de cada lista y 4 espacios
  de sangría en las listas anidadas. Fórmulas: `$...$` y `$$...$$`.

## Comandos

```bash
invoke dev.all      # formato, lint, mypy, pytest, API y web de la guía: antes de cada commit
invoke docs.serve   # web de la guía en local
```

Los tests no deben necesitar red (simula las descargas, usa datos sintéticos pequeños y modelos con
`pretrained=False`). Las pruebas con datos reales o pesos preentrenados llevan
`@pytest.mark.slow` y solo se lanzan con `invoke dev.test --slow`.

## Versiones

1. Sube la versión en `pyproject.toml` y `src/computer_vision/__init__.py`.
2. Añade una fila a **Versiones** en el README.
3. `invoke dev.all`, commit con un mensaje Conventional Commits y tag anotado `vX.Y.Z`.

## Detalles

- La shell es bash 3.2: mantén los comandos simples.
- El equipo es un Mac Intel sin GPU NVIDIA: todo se entrena en CPU. PyTorch está fijado en 2.2.2
  (la última con binarios para macOS x86_64), que exige `numpy<2` y por tanto `pyarrow<22`. No
  subas esas versiones.
- Poetry 1.8.3 necesita `pkginfo>=1.12,<2` en su propio entorno para leer paquetes recientes.
