"""Prétraitement des images, partagé par l'entraînement et par l'API.

Le notebook d'entraînement et l'API importent tous les deux ce fichier : une
image reçue par l'API subit donc exactement les mêmes opérations que les images
vues pendant l'entraînement.
"""

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

TAILLE_IMAGE = (160, 160)  # (largeur, hauteur) attendues par le modèle
FORMATS_ACCEPTES = {"JPEG", "PNG", "WEBP"}
COTE_MINIMAL = 32  # en dessous, l'image contient trop peu d'information
PIXELS_MAXIMUM = 40_000_000  # protège le serveur contre les images géantes


class ImageInvalide(ValueError):
    """Le fichier reçu ne peut pas être traité comme une image de feuille."""


def charger_image(contenu: bytes) -> Image.Image:
    """Lit et valide le contenu d'un fichier, puis renvoie une image RVB."""
    if not contenu:
        raise ImageInvalide("Le fichier est vide.")
    try:
        image = Image.open(io.BytesIO(contenu))
        if image.format not in FORMATS_ACCEPTES:
            raise ImageInvalide("Format non accepté. Utilisez une image JPEG, PNG ou WEBP.")
        if image.width * image.height > PIXELS_MAXIMUM:
            raise ImageInvalide("L'image est trop grande (40 millions de pixels au maximum).")
        # Les téléphones enregistrent l'orientation à part : on l'applique ici.
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as erreur:
        raise ImageInvalide("Le fichier n'est pas une image lisible.") from erreur
    if min(image.size) < COTE_MINIMAL:
        raise ImageInvalide(f"L'image est trop petite ({COTE_MINIMAL} pixels de côté au minimum).")
    return image


def redimensionner(image: Image.Image) -> np.ndarray:
    """Ramène l'image à la taille du modèle (entiers de 0 à 255)."""
    reduite = image.convert("RGB").resize(TAILLE_IMAGE, Image.Resampling.BILINEAR)
    return np.asarray(reduite, dtype=np.uint8)


def normaliser(pixels):
    """Passe les pixels de [0, 255] à [-1, 1], l'échelle attendue par MobileNetV2."""
    return pixels / 127.5 - 1.0


def pretraiter(image: Image.Image) -> np.ndarray:
    """Chaîne complète : redimensionnement, normalisation, ajout de la dimension lot."""
    pixels = redimensionner(image).astype("float32")
    return normaliser(pixels)[np.newaxis, ...]
