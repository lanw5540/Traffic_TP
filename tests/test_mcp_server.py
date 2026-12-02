"""Tests d'intégration du serveur MCP SAMVA."""

from __future__ import annotations

import asyncio
from pathlib import Path
import shutil
import time
from typing import Any

from fastmcp import Client
from mcp.types import TextContent, TextResourceContents
import pytest

import samva.McpServer as mcp_module
from samva.DataLoading import NUM_CATEGORIES
from samva.McpServer import BASE_DIR, CATEGORIES, MODEL_PATH, mcp


def _extraire_texte_outil(resultat: Any) -> str:
    premier = resultat.content[0]
    assert isinstance(premier, TextContent)
    return premier.text


def _extraire_texte_ressource(contenus: list[Any]) -> str:
    premier = contenus[0]
    assert isinstance(premier, TextResourceContents)
    return premier.text


def _trouver_image_stop() -> Path:
    images = sorted((BASE_DIR / "Data" / "gtsrb" / "14").glob("*.ppm"))
    if not images:
        pytest.skip("Dataset GTSRB absent dans Data/gtsrb/14.")
    return images[0]


def test_nombre_categories() -> None:
    assert len(CATEGORIES) == NUM_CATEGORIES == 43
    assert CATEGORIES[14] == "Stop"


def test_serveur_en_memoire_outils_ressource_et_securite() -> None:
    image_stop = _trouver_image_stop()
    chemin_relatif_stop = image_stop.relative_to(BASE_DIR).as_posix()

    dossier_temp = BASE_DIR / ".tmp_test_samva"
    dossier_temp.mkdir(exist_ok=True)
    image_corrompue = dossier_temp / "corrompue.png"
    image_corrompue.write_bytes(b"pas une image")

    async def scenario() -> None:
        async with Client(mcp) as client:
            outils = {o.name for o in await client.list_tools()}
            assert {"analyser_panneau", "entrainer_panneau"}.issubset(outils)

            ressources = {r.name for r in await client.list_resources()}
            assert "categories" in ressources

            contenu_cat = _extraire_texte_ressource(
                await client.read_resource("samva://categories")
            )
            lignes = contenu_cat.splitlines()
            assert len(lignes) == 43
            assert "14: Stop" in lignes

            res_stop = _extraire_texte_outil(
                await client.call_tool(
                    "analyser_panneau", {"chemin_image": chemin_relatif_stop}
                )
            )
            assert "Stop" in res_stop
            assert "catégorie 14" in res_stop

            for mauvais in (
                "Data/inexistant.png",
                "../../Windows/win.ini",
                "pyproject.toml",
                image_corrompue.relative_to(BASE_DIR).as_posix(),
            ):
                res = _extraire_texte_outil(
                    await client.call_tool("analyser_panneau", {"chemin_image": mauvais})
                )
                assert "invalide" in res.lower() or "illisible" in res.lower()

    try:
        asyncio.run(scenario())
    finally:
        shutil.rmtree(dossier_temp, ignore_errors=True)


def test_entrainement_non_bloquant_et_verrouillage_etat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_stop = _trouver_image_stop()
    copie_modele = tmp_path / "model_test.keras"
    shutil.copy2(MODEL_PATH, copie_modele)
    monkeypatch.setattr(mcp_module, "MODEL_PATH", copie_modele)

    original_sync = mcp_module._entrainer_sync

    def entrainer_avec_delai(chemin: Path, categorie: int, epochs: int) -> tuple[float, float]:
        time.sleep(0.4)
        return original_sync(chemin, categorie, epochs)

    monkeypatch.setattr(mcp_module, "_entrainer_sync", entrainer_avec_delai)
    chemin_relatif_stop = image_stop.relative_to(BASE_DIR).as_posix()

    async def scenario() -> None:
        async with Client(mcp) as client:
            assert mcp_module.etat == "pret"

            res_invalide = _extraire_texte_outil(
                await client.call_tool(
                    "entrainer_panneau",
                    {"chemin_image": chemin_relatif_stop, "categorie": 99},
                )
            )
            assert "invalides" in res_invalide.lower()

            tache = asyncio.create_task(
                client.call_tool(
                    "entrainer_panneau",
                    {"chemin_image": chemin_relatif_stop, "categorie": 14, "epochs": 1},
                )
            )
            await asyncio.sleep(0.1)

            # Le serveur continue de répondre pendant l'entraînement
            contenu_cat = _extraire_texte_ressource(
                await client.read_resource("samva://categories")
            )
            assert "14: Stop" in contenu_cat

            # L'inférence est bloquée tant que l'état interne n'est pas prêt
            res_pendant = _extraire_texte_outil(
                await client.call_tool(
                    "analyser_panneau", {"chemin_image": chemin_relatif_stop}
                )
            )
            assert "entrainement" in res_pendant

            res_train = _extraire_texte_outil(await tache)
            assert "Entraîné sur Stop" in res_train
            assert mcp_module.etat == "pret"

            res_apres = _extraire_texte_outil(
                await client.call_tool(
                    "analyser_panneau", {"chemin_image": chemin_relatif_stop}
                )
            )
            assert "Stop" in res_apres

    asyncio.run(scenario())


def test_transport_stdio_sous_processus() -> None:
    image_stop = _trouver_image_stop()
    chemin_relatif_stop = image_stop.relative_to(BASE_DIR).as_posix()
    script_serveur = BASE_DIR / "src" / "samva" / "McpServer.py"

    async def scenario() -> None:
        async with Client(script_serveur, init_timeout=60) as client:
            outils = {o.name for o in await client.list_tools()}
            assert outils == {"analyser_panneau", "entrainer_panneau"}
            contenu_cat = _extraire_texte_ressource(
                await client.read_resource("samva://categories")
            )
            assert len(contenu_cat.splitlines()) == 43
            res = _extraire_texte_outil(
                await client.call_tool(
                    "analyser_panneau", {"chemin_image": chemin_relatif_stop}
                )
            )
            assert "Stop" in res

    asyncio.run(scenario())
