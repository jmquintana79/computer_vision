# CLAUDE.md

Guía para Claude Code en este repositorio. Lee `README.md` antes de empezar una tarea.

## Proyecto

Proyecto para aprender computer vision con deep learning y PyTorch de forma práctica: un capítulo
por aplicación, de menor a mayor complejidad (lista en el README), con código, guía y dashboard.

- Paquete: `src/computer_vision/` · tareas: `tasks/` (invoke) · tests: `tests/` (pytest).
- Python `~3.11`, Poetry 1.8, entorno virtual en `.venv` (`source .venv/bin/activate`).
- Documentación en tres piezas:
    - `docs/guide/`: la guía en Markdown, un archivo por capítulo (`NN_slug.md`). Es la fuente de
      la web de MkDocs Material (`mkdocs.yml`, `invoke docs.build` genera `docs/site/`).
    - `dashboards/`: un HTML por capítulo (`NN_slug.html`) con los resultados del modelo, generado
      desde el código. `invoke docs.build` los copia a `docs/guide/dashboards/` para la web.
    - `docs/api/`: referencia del código generada con pdoc (`invoke docs.api`).
- No se versionan: `data/` (salvo los `.gitkeep`), `docs/api/`, `docs/site/` y
  `docs/guide/dashboards/`.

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

Los tests no deben necesitar red (simula las descargas, usa datos sintéticos pequeños).

## Versiones

1. Sube la versión en `pyproject.toml` y `src/computer_vision/__init__.py`.
2. Añade una fila a **Versiones** en el README.
3. `invoke dev.all`, commit con un mensaje Conventional Commits y tag anotado `vX.Y.Z`.

## Detalles

- La shell es bash 3.2: mantén los comandos simples.
- Poetry 1.8.3 necesita `pkginfo>=1.12,<2` en su propio entorno para leer paquetes recientes.
