"""HTML dashboards of the experiment results, one self-contained file per chapter.

Figures and images are embedded as base64 PNG/JPEG, so a dashboard is a single file that opens
offline and can be copied into the guide website. Every text the dashboards show is in Spanish.
"""

import base64
import html
import io
import logging
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # no display: figures are only rendered to PNG

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from computer_vision.config import CHAPTER_01, DASHBOARDS_DIR, results_dir  # noqa: E402
from computer_vision.experiments.classification import load_results  # noqa: E402
from computer_vision.models.backbones import DISPLAY_NAMES  # noqa: E402

logger = logging.getLogger(__name__)

# Display names (Spanish)
STRATEGY_NAMES = {
    "feature_extraction": "Extracción de características",
    "fine_tuning": "Fine-tuning",
}
CLASS_NAMES_ES = {"cat": "gato", "dog": "perro"}
MODEL_NAMES: dict[str, str] = {str(key): value for key, value in DISPLAY_NAMES.items()}

# Validation images shown in the gallery, at most
GALLERY_SIZE = 24
THUMBNAIL_SIZE = (180, 180)

CSS = """
:root { --bg: #ffffff; --fg: #1f2328; --muted: #656d76; --card: #f6f8fa; --border: #d0d7de;
        --ok: #1a7f37; --bad: #cf222e; --accent: #0969da; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d1117; --fg: #e6edf3; --muted: #9198a1; --card: #161b22; --border: #30363d;
          --ok: #3fb950; --bad: #f85149; --accent: #4493f8; }
  img.figure { background: #ffffff; border-radius: 6px; }
}
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
       background: var(--bg); color: var(--fg); margin: 0 auto; max-width: 1200px; padding: 24px;
       line-height: 1.5; }
h1 { margin-bottom: 4px; } h2 { border-bottom: 1px solid var(--border); padding-bottom: 6px;
     margin-top: 36px; }
.muted { color: var(--muted); }
table { border-collapse: collapse; width: 100%; margin: 12px 0; }
th, td { border: 1px solid var(--border); padding: 6px 10px; text-align: right; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
th { background: var(--card); }
.best { font-weight: bold; color: var(--ok); }
img.figure { max-width: 100%; display: block; margin: 12px auto; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px;
        font-size: 13px; }
.card img { width: 100%; border-radius: 4px; }
.card ul { list-style: none; padding: 0; margin: 6px 0 0; }
.ok { color: var(--ok); } .bad { color: var(--bad); }
"""


def _number(value: float, decimals: int = 0) -> str:
    """Format a number the Spanish way: dot for thousands, comma for decimals."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "\0").replace(".", ",").replace("\0", ".")


def _rate(value: float) -> str:
    """Format a learning rate as mantissa and power of ten, e.g. 2e-05 as 2·10<sup>-5</sup>."""
    mantissa, exponent = f"{value:e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".").replace(".", ",")
    power = f"10<sup>{int(exponent)}</sup>"
    return power if mantissa == "1" else f"{mantissa}·{power}"


def _png(figure: Any) -> str:
    """Render a matplotlib figure to an embedded PNG ``<img>`` tag and close it."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=110, bbox_inches="tight")
    plt.close(figure)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<img class="figure" src="data:image/png;base64,{data}" alt="figura">'


def _thumbnail(path: str) -> str:
    """Return an image file as an embedded JPEG thumbnail (empty if the file is missing)."""
    if not Path(path).is_file():
        return ""
    image = Image.open(path).convert("RGB")
    image.thumbnail(THUMBNAIL_SIZE)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    data = base64.b64encode(buffer.getvalue()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" alt="imagen de validación">'


def _run_name(model: str, strategy: str) -> str:
    return f"{MODEL_NAMES.get(model, model)} · {STRATEGY_NAMES.get(strategy, strategy)}"


def _summary_table(runs: Sequence[dict[str, Any]]) -> str:
    best = max(run["accuracy"] for run in runs)
    rows = []
    for run in runs:
        accuracy = _number(100 * run["accuracy"], 1) + " %"
        css = ' class="best"' if run["accuracy"] == best else ""
        rows.append(
            "<tr>"
            f"<td>{html.escape(MODEL_NAMES.get(run['model'], run['model']))}</td>"
            f"<td>{html.escape(STRATEGY_NAMES.get(run['strategy'], run['strategy']))}</td>"
            f"<td{css}>{accuracy}</td>"
            f"<td>{_number(run['loss'], 3)}</td>"
            f"<td>{_number(run['total_params'] / 1e6, 1)} M</td>"
            f"<td>{_number(run['trainable_params'])}</td>"
            f"<td>{_number(run['train_seconds'], 0)} s</td>"
            f"<td>{_number(run['inference_ms'], 1)} ms</td>"
            "</tr>"
        )
    header = (
        "<tr><th>Modelo</th><th>Estrategia</th><th>Precisión</th><th>Pérdida</th>"
        "<th>Parámetros</th><th>Entrenables</th><th>Entrenamiento</th><th>Inferencia / imagen</th></tr>"
    )
    return f"<table>{header}{''.join(rows)}</table>"


def _learning_curves(history: pd.DataFrame) -> str:
    strategies = [s for s in STRATEGY_NAMES if s in set(history["strategy"])]
    figure, axes = plt.subplots(2, len(strategies), figsize=(6 * len(strategies), 7), squeeze=False)
    for col, strategy in enumerate(strategies):
        subset = history[history["strategy"] == strategy]
        for model, runs in subset.groupby("model", sort=False):
            label = MODEL_NAMES.get(str(model), str(model))
            for row, metric, title in ((0, "acc", "Precisión"), (1, "loss", "Pérdida")):
                line = axes[row][col].plot(
                    runs["epoch"], runs[f"val_{metric}"], marker="o", label=f"{label} (validación)"
                )
                axes[row][col].plot(
                    runs["epoch"],
                    runs[f"train_{metric}"],
                    linestyle="--",
                    color=line[0].get_color(),
                    label=f"{label} (entrenamiento)",
                )
                axes[row][col].set_title(f"{title} · {STRATEGY_NAMES[strategy]}")
                axes[row][col].set_xlabel("Época")
                axes[row][col].xaxis.set_major_locator(MaxNLocator(integer=True))
                axes[row][col].grid(alpha=0.3)
        axes[0][col].legend(fontsize=8)
    figure.tight_layout()
    return _png(figure)


def _confusion_matrices(predictions: pd.DataFrame, class_names: Sequence[str]) -> str:
    runs = list(predictions.groupby(["model", "strategy"], sort=False))
    figure, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.6), squeeze=False)
    labels = [CLASS_NAMES_ES.get(name, name) for name in class_names]
    for ax, ((model, strategy), frame) in zip(axes[0], runs):
        matrix = confusion_matrix(frame["label"], frame["pred"], labels=range(len(class_names)))
        ax.imshow(matrix, cmap="Blues")
        rows, cols = matrix.shape
        for i in range(rows):
            for j in range(cols):
                color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicción")
        ax.set_ylabel("Real")
        ax.set_title(_run_name(str(model), str(strategy)), fontsize=9)
    figure.tight_layout()
    return _png(figure)


def _gallery(predictions: pd.DataFrame, class_names: Sequence[str], breeds: Sequence[str]) -> str:
    if "image_path" not in predictions:
        return '<p class="muted">Sin imágenes: los resultados no guardan las rutas.</p>'
    wide = predictions.pivot_table(
        index="sample", columns=["model", "strategy"], values="pred", aggfunc="first"
    )
    labels = predictions.groupby("sample")["label"].first()
    wrong_any = wide.ne(labels, axis=0).any(axis=1)
    disagree = wide.nunique(axis=1) > 1
    samples = list(wide.index[wrong_any | disagree])[:GALLERY_SIZE]
    if not samples:
        return '<p class="muted">Todos los modelos aciertan todas las imágenes de validación.</p>'
    cards = []
    for sample in samples:
        rows = predictions[predictions["sample"] == sample]
        label = int(labels[sample])
        items = []
        for _, row in rows.iterrows():
            ok = int(row["pred"]) == label
            predicted = CLASS_NAMES_ES.get(class_names[int(row["pred"])], "?")
            confidence = _number(100 * float(row["confidence"]), 0)
            items.append(
                f'<li class="{"ok" if ok else "bad"}">{"✔" if ok else "✘"} '
                f"{html.escape(_run_name(row['model'], row['strategy']))}: "
                f"{predicted} ({confidence} %)</li>"
            )
        breed = breeds[sample].replace("_", " ") if sample < len(breeds) else ""
        real = CLASS_NAMES_ES.get(class_names[label], "?")
        cards.append(
            f'<div class="card">{_thumbnail(str(rows.iloc[0]["image_path"]))}'
            f"<div><b>Real: {real}</b> <span class='muted'>({html.escape(breed)})</span></div>"
            f"<ul>{''.join(items)}</ul></div>"
        )
    return f'<div class="gallery">{"".join(cards)}</div>'


def build_classification_dashboard(source: Path, output: Path) -> Path:
    """Build the chapter 1 dashboard from its saved results.

    Args:
        source: Results folder written by ``save_results``.
        output: HTML file to write.

    Returns:
        The written file.
    """
    results = load_results(source)
    metrics = results.metrics
    config, dataset = metrics["config"], metrics["dataset"]
    class_names = metrics["class_names"]
    classes = " y ".join(CLASS_NAMES_ES.get(name, name) for name in class_names)
    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>01 Clasificacion · ResNet-18 vs ViT-B/16</title>
<style>{CSS}</style>
</head>
<body>
<h1>Clasificación de imágenes: ResNet-18 frente a ViT-B/16</h1>
<p class="muted">Capítulo 1 · Transfer learning desde ImageNet · generado el
{date.today().strftime("%d/%m/%Y")}</p>

<h2>Experimento</h2>
<p>Clasificación de {classes} con una muestra equilibrada de
<b>{html.escape(str(dataset.get("name", "")))}</b>: {_number(dataset.get("train_images", 0))}
imágenes de entrenamiento y {_number(dataset.get("val_images", 0))} de validación (del conjunto
oficial de test). Cada modelo se entrena con dos estrategias, una tras otra:</p>
<ol>
<li><b>Extracción de características:</b> backbone congelado; una cabeza lineal se entrena
{config["head_epochs"]} épocas sobre las características guardadas (tasa de aprendizaje
{_rate(config["lr_head"])}).</li>
<li><b>Fine-tuning:</b> partiendo de esa cabeza, se descongela el último bloque del backbone y se
entrena {config["fine_tune_epochs"]} épocas con aumentación de datos (tasas: cabeza
{_rate(config["lr_fine_tune_head"])}, backbone {", ".join(f"{MODEL_NAMES.get(k, k)} {_rate(v)}" for k, v in config["lr_backbone"].items())};
calentamiento y decaimiento coseno).</li>
</ol>

<h2>Resumen</h2>
{_summary_table(metrics["runs"])}
<p class="muted">Precisión y pérdida sobre validación. "Entrenables" son los parámetros que
actualiza cada estrategia. El tiempo de fine-tuning incluye la fase previa de extracción de
características. Tiempos medidos en CPU.</p>

<h2>Curvas de aprendizaje</h2>
{_learning_curves(results.history)}
<p class="muted">Línea continua: validación. Discontinua: entrenamiento (en fine-tuning, con
aumentación de datos, por eso puede quedar por debajo de validación).</p>

<h2>Matrices de confusión</h2>
{_confusion_matrices(results.predictions, class_names)}

<h2>Errores y desacuerdos</h2>
<p>Imágenes de validación que algún modelo falla o en las que los modelos no coinciden.</p>
{_gallery(results.predictions, class_names, dataset.get("val_breeds", []))}
</body>
</html>
"""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    logger.info("Dashboard written to %s", output)
    return output


def build_all() -> list[Path]:
    """Build the dashboard of every chapter that has saved results.

    Returns:
        The written files.
    """
    built = []
    source = results_dir(CHAPTER_01)
    if source.is_dir():
        built.append(build_classification_dashboard(source, DASHBOARDS_DIR / f"{CHAPTER_01}.html"))
    else:
        logger.warning("No results in %s: run the chapter 1 experiment first", source)
    return built
