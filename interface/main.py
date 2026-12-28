"""Interface Streamlit de l'application TomateScan.

L'interface ne charge jamais le modèle : elle envoie la photo à l'API par HTTP
et affiche la réponse JSON.

Lancement, depuis le dossier interface :  streamlit run main.py
"""

import base64
import io
import os
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
ASSETS = Path(__file__).resolve().parent / "assets"
NOM_APPLICATION = "TomateScan"
VERT, GRIS = "#2f6b3c", "#b9c7b6"


# --------------------------------------------------------------------------
# Dialogue avec l'API
# --------------------------------------------------------------------------
class ErreurAPI(Exception):
    """Message d'erreur prêt à être montré à l'utilisateur."""


def appeler_api(methode, chemin, **options):
    try:
        reponse = requests.request(methode, API_URL + chemin, timeout=60, **options)
    except requests.ConnectionError as erreur:
        raise ErreurAPI(
            f"L'API ne répond pas à l'adresse {API_URL}. Démarrez-la, puis réessayez (voir le fichier README.md)."
        ) from erreur
    except requests.Timeout as erreur:
        raise ErreurAPI("L'API met trop de temps à répondre. Réessayez.") from erreur
    try:
        contenu = reponse.json()
    except ValueError as erreur:
        raise ErreurAPI(f"Réponse inattendue de l'API (code {reponse.status_code}).") from erreur
    if not reponse.ok:
        detail = contenu.get("detail") if isinstance(contenu, dict) else None
        raise ErreurAPI(detail if isinstance(detail, str) else f"La requête a été refusée (code {reponse.status_code}).")
    return contenu


def pourcent(valeur, decimales=0):
    # Un modèle n'est jamais certain : on n'affiche pas « 100 % ».
    if valeur > 0.99 and decimales == 0:
        return "> 99 %"
    if valeur > 0.999:
        return "> 99,9 %"
    return f"{valeur * 100:.{decimales}f} %".replace(".", ",")


# --------------------------------------------------------------------------
# Export PDF
# --------------------------------------------------------------------------
def creer_pdf(resultat, photo):
    """Compte rendu d'une page : photo, carte Grad-CAM, résultat et recommandations."""
    from PIL import Image as ImagePIL, ImageOps
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    def image_pdf(octets):
        apercu = ImageOps.exif_transpose(ImagePIL.open(io.BytesIO(octets))).convert("RGB")
        apercu.thumbnail((700, 700))
        tampon = io.BytesIO()
        apercu.save(tampon, format="JPEG", quality=88)
        tampon.seek(0)
        echelle = min(7.5 * cm / apercu.width, 7.5 * cm / apercu.height)
        return Image(tampon, apercu.width * echelle, apercu.height * echelle)

    styles = getSampleStyleSheet()
    for nom in ("Title", "Heading2"):
        styles[nom].textColor = colors.HexColor(VERT)
    texte = styles["BodyText"]
    images, legendes = [image_pdf(photo)], ["Photo analysée"]
    if resultat.get("gradcam_png"):
        images.append(image_pdf(base64.b64decode(resultat["gradcam_png"])))
        legendes.append("Zones importantes (Grad-CAM)")

    lignes = [["Classe", "Probabilité"]] + [[p["classe"], pourcent(p["probabilite"], 1)] for p in resultat["top_3"]]
    tableau = Table(lignes, colWidths=[11 * cm, 4 * cm], style=TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(VERT)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor(GRIS)), ("ALIGN", (1, 0), (1, -1), "RIGHT"),
    ]))
    date = datetime.fromisoformat(resultat["date"]).strftime("%d/%m/%Y à %H:%M")
    contenu = [
        Paragraph(f"{NOM_APPLICATION} : compte rendu d'analyse", styles["Title"]),
        Paragraph(f"Analyse du {date}. Fichier : {escape(resultat['fichier'])}", texte), Spacer(1, 10),
        Table([images, legendes], style=TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")])),
        Paragraph("Résultat", styles["Heading2"]), Paragraph(escape(resultat["message"]), texte), Spacer(1, 8), tableau,
        Paragraph("Recommandations générales", styles["Heading2"]),
        *[Paragraph("- " + escape(r), texte) for r in resultat["recommandations"]],
        Spacer(1, 12), Paragraph(f"<i>{escape(resultat['mention_ia'])}</i>", texte),
    ]
    sortie = io.BytesIO()
    SimpleDocTemplate(sortie, pagesize=A4, title="Compte rendu d'analyse", topMargin=1.5 * cm, bottomMargin=1.5 * cm).build(contenu)
    return sortie.getvalue()


# --------------------------------------------------------------------------
# Écran 1 : accueil
# --------------------------------------------------------------------------
def ecran_accueil():
    gauche, droite = st.columns([1, 1], gap="large", vertical_alignment="center")
    with gauche:
        st.title(NOM_APPLICATION)
        st.subheader("Reconnaître une maladie de la tomate à partir d'une photo de feuille")
        st.write(
            "Plusieurs maladies de la tomate se ressemblent au début, alors qu'elles ne se traitent pas de la même "
            f"façon. {NOM_APPLICATION} analyse la photo d'une feuille et indique la maladie la plus probable, "
            "le niveau de confiance et des conseils généraux."
        )
        if st.button("Analyser une feuille", type="primary", icon=":material/photo_camera:"):
            st.switch_page(PAGE_PREDICTION)
    with droite:
        illustration = ASSETS / "illustration.jpg"
        if illustration.exists():
            st.image(str(illustration), caption="Une feuille malade et les zones que le modèle a regardées.")

    st.divider()
    for colonne, (icone, titre, texte) in zip(st.columns(3, gap="large"), [
        ("photo_camera", "1. Photographier", "Choisissez une photo nette d'une seule feuille, ou prenez-la avec la caméra."),
        ("eco", "2. Analyser", "L'application compare la feuille à dix états connus : neuf maladies ou ravageurs, et la feuille saine."),
        ("fact_check", "3. Comprendre", "Consultez la confiance, les zones importantes et les conseils, puis exportez le compte rendu."),
    ]):
        colonne.markdown(f"#### :material/{icone}: {titre}")
        colonne.write(texte)
    st.caption("Prototype pédagogique : les réponses viennent d'une intelligence artificielle et peuvent être fausses.")


# --------------------------------------------------------------------------
# Écran 2 : prédiction
# --------------------------------------------------------------------------
def ecran_prediction():
    st.title("Analyser une feuille")
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        source = st.radio("Origine de la photo", ["Fichier", "Caméra"], horizontal=True)
        if source == "Fichier":
            # Le contrôle réel du contenu est fait par l'API, qui renvoie une erreur claire.
            fichier = st.file_uploader("Déposez une photo JPEG, PNG ou WEBP (10 Mo au maximum)")
        else:
            fichier = st.camera_input("Placez une seule feuille devant la caméra")
        st.caption("Pour un meilleur résultat : une seule feuille, bien éclairée, sur un fond simple.")
    with droite:
        if fichier is None:
            st.info("La photo choisie s'affichera ici.", icon=":material/image:")
            return
        try:
            st.image(fichier.getvalue(), caption=fichier.name, width=380)
        except Exception:
            st.warning("Aperçu impossible : ce fichier ne semble pas être une image.")
        if st.button("Lancer la prédiction", type="primary", icon=":material/search:"):
            try:
                with st.spinner("Analyse en cours..."):
                    resultat = appeler_api(
                        "POST", "/predict", params={"gradcam": "true"},
                        files={"file": (fichier.name, fichier.getvalue(), fichier.type)},
                    )
            except ErreurAPI as erreur:
                st.error(str(erreur), icon=":material/error:")
                return
            st.session_state.resultat = resultat
            st.session_state.photo = fichier.getvalue()
            st.switch_page(PAGE_RESULTATS)


# --------------------------------------------------------------------------
# Écran 3 : résultats
# --------------------------------------------------------------------------
def graphique_probabilites(probabilites):
    donnees = pd.DataFrame(probabilites)
    donnees["texte"] = [pourcent(p, 1) for p in donnees.probabilite]
    donnees["premiere"] = donnees.index == 0
    base = alt.Chart(donnees).encode(
        y=alt.Y("classe:N", sort=None, title=None, axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
        x=alt.X("probabilite:Q", title=None, scale=alt.Scale(domain=[0, 1.12]), axis=None),
    )
    barres = base.mark_bar(cornerRadiusEnd=3, height=16).encode(
        color=alt.condition("datum.premiere", alt.value(VERT), alt.value(GRIS)),
        tooltip=[alt.Tooltip("classe:N", title="Classe"), alt.Tooltip("texte:N", title="Probabilité")],
    )
    return (barres + base.mark_text(align="left", dx=5, color="#1d2b20").encode(text="texte:N")).properties(height=290)


def ecran_resultats():
    st.title("Résultats")
    resultat = st.session_state.get("resultat")
    if not resultat:
        st.info("Aucune analyse pour le moment.")
        if st.button("Analyser une feuille", type="primary"):
            st.switch_page(PAGE_PREDICTION)
        return

    if not resultat["fiable"]:
        st.warning(resultat["message"], icon=":material/help:")
    elif resultat["classe_id"] == "saine":
        st.success(resultat["message"], icon=":material/check_circle:")
    else:
        st.info(resultat["message"], icon=":material/coronavirus:")

    a, b, c = st.columns([2, 1, 1])
    a.metric("Classe prédite", resultat["classe"].split(" (")[0])
    b.metric("Niveau de confiance", pourcent(resultat["confiance"]))
    c.metric("Temps de traitement", f"{resultat['temps_ms']:.0f} ms")

    gauche, droite = st.columns(2, gap="large")
    with gauche:
        st.subheader("Photo et zones importantes")
        x, y = st.columns(2)
        x.image(st.session_state.photo, caption="Photo analysée")
        y.image(base64.b64decode(resultat["gradcam_png"]), caption="Carte Grad-CAM")
        st.caption("En jaune, les zones qui ont le plus compté dans la réponse du modèle.")
    with droite:
        st.subheader("Trois classes les plus probables")
        for rang, p in enumerate(resultat["top_3"], start=1):
            st.markdown(f"{rang}. **{p['classe']}** : {pourcent(p['probabilite'], 1)}")

        st.subheader("Probabilité de chaque classe")
        st.altair_chart(graphique_probabilites(resultat["probabilites"]), width="stretch")

    st.subheader("Recommandations générales")
    if not resultat["fiable"]:
        st.caption("La confiance est faible : vérifiez d'abord la maladie avant d'appliquer ces conseils.")
    for conseil in resultat["recommandations"]:
        st.markdown(f"- {conseil}")

    d, e, _ = st.columns([1, 1, 2])
    d.download_button("Exporter en PDF", creer_pdf(resultat, st.session_state.photo), width="stretch",
                      file_name=f"analyse_{resultat['id']}.pdf", mime="application/pdf", icon=":material/picture_as_pdf:")
    if e.button("Nouvelle analyse", icon=":material/refresh:", width="stretch"):
        st.switch_page(PAGE_PREDICTION)
    st.caption(resultat["mention_ia"])


# --------------------------------------------------------------------------
# Écran 4 : informations sur le modèle
# --------------------------------------------------------------------------
def ecran_modele():
    st.title("Informations sur le modèle")
    try:
        infos = appeler_api("GET", "/model-info")
    except ErreurAPI as erreur:
        st.error(str(erreur), icon=":material/error:")
        return
    st.info(infos["mention_ia"], icon=":material/smart_toy:")

    labo, reel = infos["metriques"]["test_laboratoire"], infos["metriques"]["test_photos_reelles"]
    st.subheader("Principales métriques")
    st.dataframe(
        pd.DataFrame(
            [[nom, m["images"], pourcent(m["exactitude"], 1), pourcent(m["f1"], 1), pourcent(m["top3"], 1)]
             for nom, m in ((f"Feuilles sur fond uni ({labo['base']})", labo), (f"Photos réelles ({reel['base']})", reel))],
            columns=["Jeu de test", "Images", "Exactitude", "F1 moyen", "Bonne classe dans les 3 premières"],
        ), hide_index=True, width="stretch",
    )
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        st.subheader("Fiche technique")
        parametres = f"{infos['parametres']:,}".replace(",", " ")
        hauteur, largeur, _ = infos["taille_entree"]
        st.markdown(
            f"- **Framework** : {infos['framework']}\n- **Architecture** : {infos['architecture']}\n"
            f"- **Paramètres** : {parametres}\n"
            f"- **Entrée** : image couleur de {largeur} × {hauteur} pixels\n- **Normalisation** : {infos['normalisation']}\n"
            f"- **Seuil d'avertissement** : confiance inférieure à {pourcent(infos['seuil_confiance'])}"
        )
    with droite:
        st.subheader("Classes reconnues")
        st.markdown("\n".join(f"- {c['nom']}" for c in infos["classes"]))
    st.subheader("Limites")
    st.markdown("\n".join(f"- {limite}" for limite in infos["limites"]))


# --------------------------------------------------------------------------
# Fonction complémentaire : historique
# --------------------------------------------------------------------------
def ecran_historique():
    st.title("Historique des prédictions")
    try:
        historique = appeler_api("GET", "/history")
        if historique and st.button("Effacer l'historique", icon=":material/delete:"):
            appeler_api("DELETE", "/history")
            st.rerun()
    except ErreurAPI as erreur:
        st.error(str(erreur), icon=":material/error:")
        return
    if not historique:
        st.info("Aucune prédiction enregistrée.")
        return
    donnees = pd.DataFrame(historique)
    tableau = pd.DataFrame({
        "Date": pd.to_datetime(donnees.date).dt.strftime("%d/%m/%Y %H:%M"), "Fichier": donnees.fichier,
        "Classe prédite": donnees.classe, "Confiance": [pourcent(c) for c in donnees.confiance],
        "Avertissement": ["" if f else "Confiance faible" for f in donnees.fiable],
    })
    st.dataframe(tableau, hide_index=True, width="stretch")
    st.download_button("Exporter en CSV", tableau.to_csv(index=False, sep=";").encode("utf-8-sig"),
                       file_name="historique.csv", mime="text/csv", icon=":material/download:")


# --------------------------------------------------------------------------
# Navigation
# --------------------------------------------------------------------------
st.set_page_config(page_title=NOM_APPLICATION, page_icon=":material/eco:", layout="wide")
PAGE_ACCUEIL = st.Page(ecran_accueil, title="Accueil", icon=":material/home:", default=True)
PAGE_PREDICTION = st.Page(ecran_prediction, title="Prédiction", icon=":material/photo_camera:", url_path="prediction")
PAGE_RESULTATS = st.Page(ecran_resultats, title="Résultats", icon=":material/insights:", url_path="resultats")
PAGE_MODELE = st.Page(ecran_modele, title="Modèle", icon=":material/info:", url_path="modele")
PAGE_HISTORIQUE = st.Page(ecran_historique, title="Historique", icon=":material/history:", url_path="historique")
st.navigation([PAGE_ACCUEIL, PAGE_PREDICTION, PAGE_RESULTATS, PAGE_MODELE, PAGE_HISTORIQUE], position="top").run()
