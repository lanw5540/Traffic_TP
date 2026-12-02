from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from fastmcp import FastMCP
from fastmcp.server.lifespan import lifespan
import numpy as np
from numpy.typing import NDArray
import tensorflow as tf
from samva.DataLoading import NUM_CATEGORIES, preprocess_image

tf.get_logger().setLevel("ERROR")

BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
MODEL_PATH: Path = Path(os.environ.get("SAMVA_MODEL_PATH", str(BASE_DIR / "model.keras"))).resolve()
ALLOWED_DIR: Path = Path(os.environ.get("SAMVA_ALLOWED_DIR", str(BASE_DIR))).resolve()
EXTENSIONS: frozenset[str] = frozenset({".ppm", ".png", ".jpg", ".jpeg", ".bmp"})
SEUIL_CONFIANCE: float = 0.80

CATEGORIES: tuple[str, ...] = (
    "Limitation 20 km/h", "Limitation 30 km/h", "Limitation 50 km/h", "Limitation 60 km/h", "Limitation 70 km/h",
    "Limitation 80 km/h", "Fin limitation 80 km/h", "Limitation 100 km/h", "Limitation 120 km/h", "Interdiction de dépasser",
    "Interdiction de dépasser (> 3,5 t)", "Intersection prioritaire", "Route prioritaire", "Cédez le passage", "Stop",
    "Circulation interdite", "Accès interdit (> 3,5 t)", "Sens interdit", "Danger général", "Virage dangereux à gauche",
    "Virage dangereux à droite", "Double virage", "Chaussée bosselée", "Chaussée glissante", "Rétrécissement à droite",
    "Travaux", "Feux de circulation", "Passage pour piétons", "Traversée d'enfants", "Traversée de cyclistes",
    "Risque verglas/neige", "Animaux sauvages", "Fin de toutes les interdictions", "Tourner à droite obligatoire",
    "Tourner à gauche obligatoire", "Tout droit obligatoire", "Tout droit ou à droite", "Tout droit ou à gauche",
    "Contournement par la droite", "Contournement par la gauche", "Rond-point obligatoire",
    "Fin d'interdiction de dépasser", "Fin d'interdiction de dépasser (> 3,5 t)",
)

model: tf.keras.Model | None = None
etat: str = "non_pret"  # "non_pret" | "pret" | "entrainement"
inferences_actives: int = 0
fin_inferences: asyncio.Event = asyncio.Event()


def valider_image(chemin_image: str) -> Path:
    candidat = Path(chemin_image.strip())
    chemin = (candidat if candidat.is_absolute() else ALLOWED_DIR / candidat).resolve()
    if not chemin.is_relative_to(ALLOWED_DIR) or not chemin.is_file() or chemin.suffix.lower() not in EXTENSIONS:
        raise ValueError("Image invalide")
    return chemin


def _predire_sync(chemin: Path) -> tuple[int, float]:
    assert model is not None
    lot: NDArray[np.float32] = np.expand_dims(preprocess_image(chemin).astype(np.float32), axis=0)
    preds: NDArray[np.float32] = np.asarray(model.predict(lot, verbose=0), dtype=np.float32)
    idx = int(np.argmax(preds[0]))
    return idx, float(preds[0][idx])


def _entrainer_sync(chemin: Path, categorie: int, epochs: int) -> tuple[float, float]:
    assert model is not None
    x: NDArray[np.float32] = np.expand_dims(preprocess_image(chemin).astype(np.float32), axis=0)
    y: NDArray[np.float32] = np.asarray(tf.keras.utils.to_categorical([categorie], NUM_CATEGORIES), dtype=np.float32)
    hist = model.fit(x, y, epochs=epochs, verbose=0)
    model.save(MODEL_PATH)
    return float(hist.history["loss"][-1]), float(hist.history["accuracy"][-1])


@lifespan
async def cycle_de_vie(_serveur: FastMCP[Any]) -> AsyncIterator[None]:
    global model, etat, inferences_actives, fin_inferences
    inferences_actives, fin_inferences = 0, asyncio.Event()
    fin_inferences.set()
    if MODEL_PATH.is_file():
        model = await asyncio.to_thread(tf.keras.models.load_model, MODEL_PATH)
        etat = "pret"
    try:
        yield
    finally:
        await fin_inferences.wait()
        etat, model = "non_pret", None
        tf.keras.backend.clear_session()


mcp: FastMCP[Any] = FastMCP("samva", lifespan=cycle_de_vie)


@mcp.tool
async def analyser_panneau(chemin_image: str) -> str:
    """Identifie le panneau de signalisation sur une image."""
    global inferences_actives
    if etat != "pret" or model is None:
        return f"Modèle non prêt ({etat})."
    try:
        chemin = valider_image(chemin_image)
        inferences_actives += 1
        fin_inferences.clear()
        try:
            idx, conf = await asyncio.to_thread(_predire_sync, chemin)
        finally:
            inferences_actives -= 1
            if inferences_actives == 0:
                fin_inferences.set()
    except (ValueError, OSError):
        return "Image illisible ou invalide."
    alerte = " (confiance faible)" if conf < SEUIL_CONFIANCE else ""
    return f"{CATEGORIES[idx]} (catégorie {idx}) — Confiance : {conf:.2%}{alerte}"


@mcp.resource("samva://categories", name="categories")
def categories() -> str:
    """Retourne les 43 catégories de panneaux reconnues."""
    return "\n".join(f"{i}: {nom}" for i, nom in enumerate(CATEGORIES))


@mcp.tool
async def entrainer_panneau(chemin_image: str, categorie: int, epochs: int = 3) -> str:
    """Améliore le modèle sur une image étiquetée sans bloquer le serveur."""
    global etat
    if not (0 <= categorie < NUM_CATEGORIES) or not (1 <= epochs <= 20):
        return "Paramètres invalides."
    if etat != "pret" or model is None:
        return f"Modèle non prêt ({etat})."
    try:
        chemin = valider_image(chemin_image)
        etat = "entrainement"
        await fin_inferences.wait()
        perte, acc = await asyncio.to_thread(_entrainer_sync, chemin, categorie, epochs)
    except (ValueError, OSError):
        return "Image illisible ou invalide."
    finally:
        if etat == "entrainement":
            etat = "pret" if model is not None else "non_pret"
    return f"Entraîné sur {CATEGORIES[categorie]} ({categorie}) — perte={perte:.4f}, acc={acc:.2%}"


def main() -> None:
    mcp.run(show_banner=False)


if __name__ == "__main__":
    main()
