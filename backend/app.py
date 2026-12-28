"""API de reconnaissance des maladies de la tomate.

Chaîne suivie par une requête :
fichier reçu -> preprocessing.py -> modèle Keras -> classe et confiance en JSON.

Lancement, depuis le dossier backend :  uvicorn app:app --port 8000
Documentation automatique :             http://127.0.0.1:8000/docs
"""

import base64
import io
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image

from preprocessing import ImageInvalide, charger_image, pretraiter

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_MODELE = RACINE / "models" / "best_model.keras"
CHEMIN_INFOS = RACINE / "models" / "model_info.json"
CHEMIN_BASE = Path(os.environ.get("HISTORIQUE_DB", RACINE / "backend" / "historique.db"))
TAILLE_MAX_OCTETS = 10 * 1024 * 1024

# Recommandations générales, écrites à l'avance : le modèle ne les produit pas.
RECOMMANDATIONS = {
    "tache_bacterienne": [
        "Évitez de mouiller le feuillage et de manipuler les plants humides.",
        "Retirez les feuilles très atteintes et désinfectez les outils.",
        "Utilisez des semences saines et alternez les cultures.",
    ],
    "alternariose": [
        "Retirez les feuilles basses atteintes et sortez-les de la parcelle.",
        "Paillez le sol et arrosez au pied pour limiter les éclaboussures.",
        "Évitez de replanter des tomates ou des pommes de terre au même endroit l'année suivante.",
    ],
    "mildiou": [
        "Agissez vite : cette maladie se propage en quelques jours par temps frais et humide.",
        "Retirez et éliminez les plants très atteints, sans les laisser sur la parcelle.",
        "Aérez la culture et demandez un avis technique sur un traitement autorisé.",
    ],
    "cladosporiose": [
        "Aérez la serre et réduisez l'humidité de l'air.",
        "Espacez les plants et supprimez les feuilles basses atteintes.",
        "Choisissez des variétés résistantes pour la prochaine culture.",
    ],
    "septoriose": [
        "Retirez les feuilles tachées, en commençant par le bas du plant.",
        "Arrosez au pied et paillez le sol.",
        "Éliminez les débris de culture en fin de saison.",
    ],
    "acariens": [
        "Vérifiez le dessous des feuilles avec une loupe : cherchez de petits points mobiles et des toiles.",
        "Évitez le manque d'eau et la poussière, qui favorisent les acariens.",
        "Privilégiez la lutte biologique, par exemple avec des acariens prédateurs.",
    ],
    "corynesporiose": [
        "Améliorez la circulation de l'air entre les plants.",
        "Retirez les feuilles atteintes et les débris de culture.",
        "Évitez les arrosages qui mouillent longtemps le feuillage.",
    ],
    "virus_enroulement": [
        "Contrôlez l'aleurode (mouche blanche), qui transmet ce virus.",
        "Arrachez les plants atteints : une plante infectée ne guérit pas.",
        "Utilisez des filets anti-insectes et des variétés tolérantes.",
    ],
    "virus_mosaique": [
        "Arrachez les plants atteints : une plante infectée ne guérit pas.",
        "Lavez-vous les mains et désinfectez les outils, car ce virus se transmet par contact.",
        "Utilisez des semences certifiées.",
    ],
    "saine": [
        "Aucun signe de maladie reconnu : poursuivez l'entretien habituel.",
        "Observez régulièrement le dessous des feuilles et les feuilles basses.",
    ],
}

MENTION_IA = (
    "Cette prédiction est produite par une intelligence artificielle, dans un prototype pédagogique. "
    "Elle ne remplace pas l'avis d'un technicien agricole."
)

LIMITES = [
    "Le modèle est moins fiable sur une photo prise au champ que sur une feuille isolée devant un fond uni.",
    "Il reconnaît uniquement la tomate, et une seule réponse parmi dix. Une autre plante ou un autre objet "
    "recevra quand même l'une de ces dix classes.",
    "Les acariens n'ont que deux photos réelles dans les données et la corynesporiose n'en a aucune : "
    "ces deux classes n'ont pas été évaluées en conditions réelles.",
    "Le niveau de confiance est un score, pas une garantie. Sur les photos réelles de validation, le modèle avait "
    "raison environ 6 fois sur 10 quand sa confiance dépassait 80 %.",
]


# --------------------------------------------------------------------------
# Historique des prédictions (base de données SQLite)
# --------------------------------------------------------------------------
def connexion():
    base = sqlite3.connect(CHEMIN_BASE)
    base.row_factory = sqlite3.Row
    return base


def creer_table():
    with closing(connexion()) as base, base:
        base.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   date TEXT NOT NULL, fichier TEXT NOT NULL,
                   classe_id TEXT NOT NULL, classe TEXT NOT NULL,
                   confiance REAL NOT NULL, fiable INTEGER NOT NULL, temps_ms REAL NOT NULL)"""
        )


def enregistrer(resultat):
    with closing(connexion()) as base, base:
        ligne = base.execute(
            "INSERT INTO predictions (date, fichier, classe_id, classe, confiance, fiable, temps_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                resultat["date"], resultat["fichier"], resultat["classe_id"], resultat["classe"],
                resultat["confiance"], int(resultat["fiable"]), resultat["temps_ms"],
            ),
        )
        return ligne.lastrowid


# --------------------------------------------------------------------------
# Démarrage : le modèle est chargé une seule fois, puis gardé en mémoire
# --------------------------------------------------------------------------
class Moteur:
    """Modèle chargé en mémoire et informations associées."""

    def __init__(self):
        self.infos = json.loads(CHEMIN_INFOS.read_text(encoding="utf-8"))
        self.modele = keras.models.load_model(CHEMIN_MODELE)
        # Ce second modèle partage les mêmes poids et donne les cartes utiles à Grad-CAM.
        self.extracteur = keras.Model(
            self.modele.input, self.modele.get_layer(self.infos["couche_gradcam"]).output
        )
        # Première prédiction à vide, pour que celle de l'utilisateur ne soit pas ralentie.
        self.probabilites(np.zeros((1, *self.infos["taille_entree"]), dtype="float32"))

    def probabilites(self, entree):
        return np.asarray(self.modele(entree, training=False))[0]

    def gradcam(self, entree, classe):
        """Carte de chaleur (0 à 1) des zones qui ont le plus compté pour la classe."""
        # On dérive le score d'avant softmax : quand la confiance approche 100 %,
        # le softmax sature et son gradient ne donne plus d'information.
        noyau, biais = self.modele.layers[-1].weights
        cartes = self.extracteur(entree, training=False)
        with tf.GradientTape() as bande:
            bande.watch(cartes)
            scores = tf.reduce_mean(cartes, axis=(1, 2)) @ noyau.value + biais.value
            score = scores[:, classe]
        poids = tf.reduce_mean(bande.gradient(score, cartes), axis=(1, 2), keepdims=True)
        chaleur = tf.nn.relu(tf.reduce_sum(poids * cartes, axis=-1))[0].numpy()
        return chaleur / chaleur.max() if chaleur.max() > 0 else chaleur


@asynccontextmanager
async def demarrage(app: FastAPI):
    creer_table()
    app.state.moteur = None
    app.state.erreur_modele = None
    try:
        app.state.moteur = Moteur()
    except Exception as erreur:  # l'API reste joignable et /health signale le problème
        app.state.erreur_modele = str(erreur)
        print("ERREUR : le modèle n'a pas pu être chargé :", erreur)
    yield


app = FastAPI(
    title="API Maladies de la tomate",
    description="Reconnaît dix états d'une feuille de tomate à partir d'une photo. " + MENTION_IA,
    version="1.0.0",
    lifespan=demarrage,
)


@app.exception_handler(ImageInvalide)
async def image_invalide(_: Request, erreur: ImageInvalide):
    return JSONResponse(status_code=400, content={"detail": str(erreur)})


def moteur_pret() -> Moteur:
    if app.state.moteur is None:
        raise HTTPException(503, "Le modèle n'est pas chargé. Vérifiez le dossier models.")
    return app.state.moteur


# --------------------------------------------------------------------------
# Aides à la réponse
# --------------------------------------------------------------------------
def superposer(image: Image.Image, chaleur: np.ndarray) -> str:
    """Dessine la carte de chaleur sur la photo et renvoie un PNG en base64."""
    photo = image.copy()
    photo.thumbnail((480, 480))
    carte = Image.fromarray((chaleur * 255).astype("uint8")).resize(photo.size, Image.Resampling.BICUBIC)
    valeur = np.asarray(carte, dtype="float32") / 255
    # Du violet (faible) au jaune (fort), couleurs lisibles aussi par les daltoniens.
    reperes = [0, 0.25, 0.5, 0.75, 1]
    couleurs = np.array([[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]])
    colore = np.stack([np.interp(valeur, reperes, couleurs[:, c]) for c in range(3)], axis=-1)
    opacite = (0.15 + 0.5 * valeur)[..., np.newaxis]
    melange = np.asarray(photo, dtype="float32") * (1 - opacite) + colore * opacite
    tampon = io.BytesIO()
    Image.fromarray(melange.astype("uint8")).save(tampon, format="PNG")
    return base64.b64encode(tampon.getvalue()).decode("ascii")


def rediger_message(classe_id: str, nom: str, confiance: float, fiable: bool) -> str:
    # Un modèle n'est jamais certain : on n'affiche pas « 100 % ».
    pourcentage = "plus de 99 %" if confiance > 0.99 else f"{confiance * 100:.0f} %"
    if not fiable:
        return (
            f"Le modèle hésite. Sa réponse la plus probable est « {nom} », avec une confiance de {pourcentage} "
            "seulement. Reprenez une photo nette d'une seule feuille, bien éclairée, sur un fond simple."
        )
    if classe_id == "saine":
        debut = f"Le modèle ne reconnaît aucune maladie sur cette feuille, avec une confiance de {pourcentage}."
    else:
        debut = f"Le modèle classe cette image comme « {nom} », avec une confiance de {pourcentage}."
    return debut + " Ce résultat doit être interprété en tenant compte des limites du modèle."


# --------------------------------------------------------------------------
# Points d'accès
# --------------------------------------------------------------------------
@app.get("/health", summary="Vérifier le fonctionnement du serveur")
def health():
    pret = app.state.moteur is not None
    return {"status": "ok" if pret else "erreur", "modele_charge": pret, "erreur": app.state.erreur_modele}


@app.get("/model-info", summary="Informations sur le modèle")
def model_info():
    return {**moteur_pret().infos, "limites": LIMITES, "mention_ia": MENTION_IA}


@app.post("/predict", summary="Prédire l'état d'une feuille de tomate")
def predict(
    file: UploadFile = File(description="Photo JPEG, PNG ou WEBP, 10 Mo au maximum"),
    gradcam: bool = Query(False, description="Ajouter la carte Grad-CAM (PNG en base64)"),
):
    moteur = moteur_pret()
    contenu = file.file.read(TAILLE_MAX_OCTETS + 1)
    if len(contenu) > TAILLE_MAX_OCTETS:
        raise HTTPException(413, "Le fichier dépasse la taille maximale de 10 Mo.")

    debut = time.perf_counter()
    image = charger_image(contenu)
    entree = pretraiter(image)
    probabilites = moteur.probabilites(entree)
    temps_ms = (time.perf_counter() - debut) * 1000

    classes = moteur.infos["classes"]
    ordre = np.argsort(-probabilites)
    gagnante = classes[ordre[0]]
    confiance = float(probabilites[ordre[0]])
    fiable = confiance >= moteur.infos["seuil_confiance"]
    toutes = [
        {"id": classes[i]["id"], "classe": classes[i]["nom"], "probabilite": round(float(probabilites[i]), 4)}
        for i in ordre
    ]
    resultat = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "fichier": file.filename or "image",
        "classe_id": gagnante["id"],
        "classe": gagnante["nom"],
        "confiance": round(confiance, 4),
        "fiable": fiable,
        "message": rediger_message(gagnante["id"], gagnante["nom"], confiance, fiable),
        "top_3": toutes[:3],
        "probabilites": toutes,
        "recommandations": RECOMMANDATIONS[gagnante["id"]],
        "temps_ms": round(temps_ms, 1),
        "mention_ia": MENTION_IA,
    }
    if gradcam:
        resultat["gradcam_png"] = superposer(image, moteur.gradcam(entree, int(ordre[0])))
    resultat["id"] = enregistrer(resultat)
    return resultat


@app.get("/history", summary="Historique des prédictions")
def history(limite: int = Query(100, ge=1, le=1000)):
    with closing(connexion()) as base:
        lignes = base.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
    return [{**dict(ligne), "fiable": bool(ligne["fiable"])} for ligne in lignes]


@app.delete("/history", summary="Effacer l'historique")
def effacer_historique():
    with closing(connexion()) as base, base:
        nombre = base.execute("DELETE FROM predictions").rowcount
    return {"predictions_effacees": nombre}
