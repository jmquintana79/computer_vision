"""Documentation tasks for pyinvoke: the guide website (MkDocs) and the API reference (pdoc).

Examples::

    invoke docs.serve             # live guide website in the browser, reloads on edit
    invoke docs.build             # guide website in docs/site/
    invoke docs.api               # HTML API reference in docs/api/
    invoke docs.api --serve       # live API reference server in the browser
"""

# %% IMPORTS

import shutil
from pathlib import Path

from invoke.context import Context
from invoke.tasks import task

# Every task runs inside the Poetry virtual environment
RUN = "poetry run"

# Generated dashboards and executed notebooks live outside the guide; they are copied into it so
# the website serves them next to the chapters (the copies are not versioned, see .gitignore)
GUIDE_DIR = Path("docs/guide")
DASHBOARDS_DIR = Path("dashboards")
GUIDE_DASHBOARDS_DIR = GUIDE_DIR / "dashboards"
NOTEBOOKS_DIR = Path("notebooks")

# Package documented by pdoc and the folder where the HTML reference is written
API_PACKAGE = "computer_vision"
API_DIR = "docs/api"

# Docstrings follow the Google style (Args:, Returns:, Raises:) and may contain
# LaTeX formulas between $ (inline) or $$ (display), rendered with MathJax
API_OPTIONS = "--docformat google --math"

# %% HELPERS


def _copy_generated() -> None:
    """Copy the current dashboards and chapter notebooks into the guide.

    ``notebooks/<chapter>.ipynb`` becomes ``docs/guide/<chapter>/notebook.ipynb`` for every
    chapter written as a folder.
    """
    shutil.rmtree(GUIDE_DASHBOARDS_DIR, ignore_errors=True)
    GUIDE_DASHBOARDS_DIR.mkdir(parents=True)
    for dashboard in sorted(DASHBOARDS_DIR.glob("*.html")):
        shutil.copy2(dashboard, GUIDE_DASHBOARDS_DIR / dashboard.name)
    for notebook in sorted(NOTEBOOKS_DIR.glob("*.ipynb")):
        chapter_dir = GUIDE_DIR / notebook.stem
        if chapter_dir.is_dir():
            shutil.copy2(notebook, chapter_dir / "notebook.ipynb")


# %% TASKS


@task
def build(ctx: Context) -> None:
    """Build the guide website in docs/site/ (strict: broken links fail)."""
    _copy_generated()
    ctx.run(f"{RUN} mkdocs build --strict")


@task
def serve(ctx: Context) -> None:
    """Serve the guide website locally and open it, reloading on every edit."""
    _copy_generated()
    ctx.run(f"{RUN} mkdocs serve --open")


@task(help={"name": "Notebook to run (file name without .ipynb) or all (default)."})
def notebooks(ctx: Context, name: str = "all") -> None:
    """Execute the chapter notebooks in place, storing their new outputs.

    Run it after changing the code they import or after a new experiment run: the guide shows
    the stored outputs and never executes them.
    """
    paths = f"{NOTEBOOKS_DIR}/*.ipynb" if name == "all" else f"{NOTEBOOKS_DIR}/{name}.ipynb"
    ctx.run(f"{RUN} jupyter nbconvert --to notebook --execute --inplace {paths}")


@task(help={"serve": "Start a live API reference server and open it in the browser instead."})
def api(ctx: Context, serve: bool = False) -> None:
    """Generate the HTML API reference of src/ with pdoc."""
    if not serve:
        # pdoc never deletes pages, so start empty to drop those of removed modules
        ctx.run(f"rm -rf {API_DIR}")
    output = "" if serve else f" --output-directory {API_DIR}"
    # pdoc imports the package; allow the subprocesses some libraries start on import
    ctx.run(f"{RUN} pdoc {API_OPTIONS}{output} {API_PACKAGE}", env={"PDOC_ALLOW_EXEC": "1"})
