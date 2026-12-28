"""Tests de l'API. Lancement, depuis la racine du projet :  pytest tests -v"""

import base64
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "backend"))
# Les tests utilisent leur propre base, pour ne pas toucher au vrai historique.
os.environ["HISTORIQUE_DB"] = str(Path(tempfile.mkdtemp()) / "test.db")

from fastapi.testclient import TestClient  # noqa: E402

import app as module_api  # noqa: E402
from preprocessing import charger_image, pretraiter  # noqa: E402

EXEMPLES = sorted((RACINE / "samples").glob("exemple_*.jpg"))


@pytest.fixture(scope="module")
def client():
    with TestClient(module_api.app) as c:
        yield c


def envoyer(client, contenu, nom="feuille.jpg", **parametres):
    return client.post("/predict", files={"file": (nom, contenu)}, params=parametres)


def image_en_octets(taille=(200, 200), mode="RGB", format_image="PNG"):
    tampon = io.BytesIO()
    Image.new(mode, taille, "green" if mode != "L" else 120).save(tampon, format=format_image)
    return tampon.getvalue()


# --- Fonctionnement normal ---------------------------------------------------
def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok" and reponse.json()["modele_charge"] is True


def test_model_info(client):
    infos = client.get("/model-info").json()
    assert len(infos["classes"]) == 10
    assert infos["taille_entree"] == [160, 160, 3]
    assert {"framework", "architecture", "normalisation", "metriques", "limites", "mention_ia"} <= infos.keys()


def test_documentation(client):
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("chemin", EXEMPLES, ids=lambda c: c.name)
def test_predict_exemples(client, chemin):
    reponse = envoyer(client, chemin.read_bytes(), chemin.name)
    assert reponse.status_code == 200
    r = reponse.json()
    assert r["classe"] == r["top_3"][0]["classe"] and r["confiance"] == r["top_3"][0]["probabilite"]
    assert len(r["top_3"]) == 3 and len(r["probabilites"]) == 10
    assert sum(p["probabilite"] for p in r["probabilites"]) == pytest.approx(1, abs=0.01)
    assert r["temps_ms"] > 0 and r["message"] and r["recommandations"]


@pytest.mark.parametrize("mode,format_image", [("RGBA", "PNG"), ("L", "JPEG"), ("RGB", "WEBP")])
def test_predict_autres_formats(client, mode, format_image):
    assert envoyer(client, image_en_octets(mode=mode, format_image=format_image)).status_code == 200


def test_gradcam(client):
    r = envoyer(client, EXEMPLES[0].read_bytes(), gradcam=True).json()
    carte = Image.open(io.BytesIO(base64.b64decode(r["gradcam_png"])))
    assert carte.format == "PNG"
    assert "gradcam_png" not in envoyer(client, EXEMPLES[0].read_bytes()).json()


def test_historique(client):
    client.delete("/history")
    r = envoyer(client, EXEMPLES[0].read_bytes(), "ma_feuille.jpg").json()
    historique = client.get("/history").json()
    assert len(historique) == 1
    assert historique[0]["fichier"] == "ma_feuille.jpg" and historique[0]["classe"] == r["classe"]
    assert client.delete("/history").json() == {"predictions_effacees": 1}
    assert client.get("/history").json() == []


def test_modele_charge_une_seule_fois(client):
    moteur = module_api.app.state.moteur
    envoyer(client, EXEMPLES[0].read_bytes())
    assert module_api.app.state.moteur is moteur


# --- Prétraitement -----------------------------------------------------------
def test_pretraitement():
    entree = pretraiter(charger_image(EXEMPLES[0].read_bytes()))
    assert entree.shape == (1, 160, 160, 3) and entree.dtype == np.float32
    assert entree.min() >= -1 and entree.max() <= 1


# --- Erreurs -----------------------------------------------------------------
@pytest.mark.parametrize(
    "contenu,extrait",
    [
        (b"", "vide"),
        (b"ceci n'est pas une image", "image lisible"),
        (EXEMPLES[0].read_bytes()[:2000] if EXEMPLES else b"x", "image lisible"),
        (image_en_octets(format_image="GIF"), "Format non accepté"),
        (image_en_octets(taille=(10, 10)), "trop petite"),
    ],
    ids=["vide", "texte", "tronquee", "gif", "trop_petite"],
)
def test_images_refusees(client, contenu, extrait):
    reponse = envoyer(client, contenu)
    assert reponse.status_code == 400
    assert extrait in reponse.json()["detail"]


def test_fichier_trop_lourd(client):
    assert envoyer(client, b"0" * (module_api.TAILLE_MAX_OCTETS + 1)).status_code == 413


def test_fichier_absent(client):
    assert client.post("/predict").status_code == 422


def test_modele_indisponible(client, monkeypatch):
    monkeypatch.setattr(module_api.app.state, "moteur", None)
    assert client.get("/health").json()["status"] == "erreur"
    assert envoyer(client, image_en_octets()).status_code == 503
