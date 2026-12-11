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

# Generated dashboards and the folder of the guide where they are copied, so the website
# serves them next to the chapters (the copy is not versioned, see .gitignore)
DASHBOARDS_DIR = Path("dashboards")
GUIDE_DASHBOARDS_DIR = Path("docs/guide/dashboards")

# Package documented by pdoc and the folder where the HTML reference is written
API_PACKAGE = "computer_vision"
API_DIR = "docs/api"

# Docstrings follow the Google style (Args:, Returns:, Raises:) and may contain
# LaTeX formulas between $ (inline) or $$ (display), rendered with MathJax
API_OPTIONS = "--docformat google --math"

# %% HELPERS


def _copy_dashboards() -> None:
    """Replace the guide's copy of the dashboards with the current ones."""
    shutil.rmtree(GUIDE_DASHBOARDS_DIR, ignore_errors=True)
    GUIDE_DASHBOARDS_DIR.mkdir(parents=True)
    for dashboard in sorted(DASHBOARDS_DIR.glob("*.html")):
        shutil.copy2(dashboard, GUIDE_DASHBOARDS_DIR / dashboard.name)


# %% TASKS


@task
def build(ctx: Context) -> None:
    """Build the guide website in docs/site/ (strict: broken links fail)."""
    _copy_dashboards()
    ctx.run(f"{RUN} mkdocs build --strict")


@task
def serve(ctx: Context) -> None:
    """Serve the guide website locally and open it, reloading on every edit."""
    _copy_dashboards()
    ctx.run(f"{RUN} mkdocs serve --open")


@task(help={"serve": "Start a live API reference server and open it in the browser instead."})
def api(ctx: Context, serve: bool = False) -> None:
    """Generate the HTML API reference of src/ with pdoc."""
    if not serve:
        # pdoc never deletes pages, so start empty to drop those of removed modules
        ctx.run(f"rm -rf {API_DIR}")
    output = "" if serve else f" --output-directory {API_DIR}"
    # pdoc imports the package; allow the subprocesses some libraries start on import
    ctx.run(f"{RUN} pdoc {API_OPTIONS}{output} {API_PACKAGE}", env={"PDOC_ALLOW_EXEC": "1"})
