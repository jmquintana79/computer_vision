"""Dashboard tasks for pyinvoke.

Examples::

    invoke dashboards.open
    invoke dashboards.open --name metrics
"""

# %% IMPORTS

from invoke.context import Context
from invoke.tasks import task

# Folder of the generated dashboards, relative to the project root
DASHBOARDS_DIR = "dashboards"

# %% TASKS


# Exposed as "dashboards.open"; the function name avoids shadowing the builtin
@task(
    name="open",
    help={"name": "Dashboard to open (file name without .html) or all (default)."},
)
def open_dashboards(ctx: Context, name: str = "all") -> None:
    """Open the dashboards in the default browser (macOS)."""
    paths = f"{DASHBOARDS_DIR}/*.html" if name == "all" else f"{DASHBOARDS_DIR}/{name}.html"
    ctx.run(f"open {paths}")
