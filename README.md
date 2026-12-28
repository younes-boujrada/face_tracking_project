# Reconnaissance faciale locale et suivi de visages

Application de bureau **Python + OpenCV + Tkinter**, 100 % locale : elle permet
d'enregistrer des personnes à partir de la webcam, de les reconnaître en temps
réel avec **validation manuelle**, de gérer leurs fiches et photos, et conserve
l'espace de **détection et suivi multi-visages** d'origine.

Aucune API payante, aucun service en ligne, aucune donnée envoyée sur Internet.
La base SQLite et les photos restent dans le dossier local `data/`. La base
démarre vide : aucune personne ni photo de démonstration n'est fournie.

## Les quatre espaces

| Espace | Rôle |
|---|---|
| **Enregistrement** | Caméra en direct, contrôle de qualité du visage, capture de la photo de référence, calcul du descripteur SFace et création de la fiche (nom, prénom, CIN, fonction, département, téléphone, e-mail, adresse, notes). |
| **Reconnaissance** | Identification en temps réel : seuil de confiance réglable, contrôle de vivacité, correspondance stable sur plusieurs images, boutons **Valider** / **Refuser**, effacement immédiat des informations personnelles en cas de doute. |
| **Gestion des personnes** | Liste avec vignettes, recherche insensible aux accents, modification de la fiche, remplacement de la photo par caméra, suppression définitive (fiche, descripteur facial, photo, validations). |
| **Suivi** | Détection et suivi multi-visages d'origine : YuNet ou Haar Cascade, identifiants temporaires, traînées, capture PNG, enregistrement vidéo. |

## Technologies

- **Détection** : YuNet (`cv2.FaceDetectorYN`) ou Haar Cascade ; YuNet fournit
  5 points de repère utilisés pour la qualité, l'alignement et la vivacité.
- **Reconnaissance** : SFace (`cv2.FaceRecognizerSF`, modèle ONNX OpenCV Zoo),
  descripteurs de 128 nombres comparés par similarité cosinus.
- **Vivacité** : heuristique anti-photo sans modèle supplémentaire (déplacement
  latéral du nez par rapport à l'axe yeux-bouche + netteté de l'image).
- **Stockage** : SQLite local (`data/visages.db`) + photos JPEG
  (`data/photos/person_<uuid>.jpg`).
- **Interface** : Tkinter/ttk, thème sombre, textes en français.

## Installation

Prérequis : **Python 3.10 ou plus récent** (Python 3.11 conseillé), une webcam
pour le direct. Aucune carte graphique n'est nécessaire.

```powershell
cd face_tracking_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt

# Télécharge et vérifie YuNet, SFace (≈ 39 Mo) et les cascades Haar
python tools/fetch_models.py
```

Sous macOS ou Linux :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/fetch_models.py
```

Si PowerShell refuse l'activation du venv, lancez
`Set-ExecutionPolicy -Scope Process Bypass` ou appelez directement
`.\.venv\Scripts\python.exe`.

### Pourquoi OpenCV 4.x ?

`requirements.txt` impose `opencv-python>=4.8,<5` : OpenCV 5 a supprimé
`cv2.CascadeClassifier` et `cv2.FaceRecognizerSF`, tous deux utilisés ici.

## Démarrage rapide

```powershell
# Interface graphique complète (s'ouvre sur l'espace Enregistrement)
python main.py

# Interface graphique avec démarrage direct du suivi sur une source
python main.py --gui --source 0

# Mode suivi en ligne de commande (webcam, fichier vidéo ou image)
python main.py --source 0
python main.py --source ma_video.mp4 --output output/resultat.mp4 --csv output/pistes.csv
python main.py --list-detectors
```

Sans argument, `python main.py` ouvre l'interface. Les options de suivi
s'appliquent au mode ligne de commande (ou avec `--gui --source ...`).

## Parcours d'utilisation

### 1. Enregistrer une personne

1. Ouvrir l'espace **Enregistrement** et cliquer sur **Démarrer la caméra**.
2. Placer **un seul visage**, de face, assez grand et net : le voyant passe à
   « Visage détecté — prêt pour la capture ».
3. Cliquer sur **Capturer le visage** : la photo carrée de référence et le
   descripteur SFace sont calculés.
4. Remplir la fiche (**Nom**, **Prénom** et **CIN** obligatoires) puis cliquer
   sur **Enregistrer la personne**.
5. Un CIN déjà utilisé ou un visage déjà enregistré (similarité ≥ 0,55) est
   refusé avec un message explicite.

### 2. Reconnaître en temps réel

1. Ouvrir l'espace **Reconnaissance**, choisir la source, régler si besoin le
   **seuil** et la case **Vivacité obligatoire**, puis cliquer sur
   **Démarrer la caméra**.
2. La caméra analyse l'image. Une identité n'est proposée qu'après **3 images
   consécutives** stables **et** si le meilleur score dépasse le seuil **et**
   dépasse le deuxième meilleur profil d'une marge suffisante. Sinon l'écran
   affiche « Personne inconnue », sans aucune information personnelle.
3. Si la vivacité est activée, suivre l'invite (« Tournez légèrement la tête à
   gauche ou à droite »). En cas d'échec (photo plane, image trop floue, délai
   dépassé), la validation est bloquée ; **Relancer la vivacité** ou **Refuser**
   restent possibles.
4. Quand la fiche s'affiche, vérifier les informations puis :
   - **Valider** : enregistre la validation dans SQLite et affiche la
     confirmation (nom, heure, confiance) ;
   - **Refuser** : enregistre le refus ; la personne n'est plus proposée tant
     qu'elle n'a pas quitté le cadre assez longtemps.
5. **Réinitialiser** efface la correspondance, la validation ou le refus en
   cours. **Arrêter** coupe la caméra et efface la fiche affichée.

Aucune identité n'est jamais validée automatiquement.

### 3. Gérer les personnes

L'espace **Gestion des personnes** liste les fiches avec leur photo :

- **Rechercher** filtre sur nom, prénom, CIN, fonction, département, téléphone,
  e-mail et notes (accents et majuscules ignorés) ;
- **Modifier** change la fiche d'état civil sans toucher au visage ;
- **Photo** ouvre la caméra pour remplacer la photo et le descripteur (un
  doublon de visage est refusé) ;
- **Supprimer** efface la fiche, le descripteur, la photo locale et les
  validations associées, après confirmation.

### 4. Suivi multi-visages

L'espace **Suivi** conserve les fonctions d'origine : source webcam ou fichier,
détecteur YuNet/Haar, échelle, confiance, mémoire des pistes, traînées, points
du visage, miroir, capture PNG et enregistrement vidéo dans `output/`.

## Réglages de la reconnaissance

Valeurs par défaut (`RecognitionConfig` dans `face_tracking/config.py`) :

| Paramètre | Défaut | Rôle |
|---|---|---|
| `threshold` | 0,40 | Similarité cosinus minimale pour accepter une identité (réglable de 30 % à 90 % dans l'interface). |
| `margin` | 0,08 | Écart minimal avec le deuxième meilleur profil (anti-confusion). |
| `duplicate_threshold` | 0,55 | Similarité à partir de laquelle un visage est déjà enregistré. |
| `min_face_size` | 80 px | Taille minimale du visage pour reconnaître. |
| `enrollment_min_face_size` | 110 px | Taille minimale pour capturer une photo de référence. |
| `min_detection_score` | 0,70 | Score YuNet minimal à la capture. |
| `min_sharpness` | 15,0 | Netteté minimale (variance du Laplacien). |
| `max_yaw_ratio` | 0,35 | Pose maximale acceptée pour une photo de référence. |
| `min_confirmations` | 3 | Images consécutives avant de proposer une identité. |
| `absent_reset_frames` | 12 | Images sans visage avant de réinitialiser un refus. |
| `liveness_enabled` | `True` | Exige le défi de vivacité avant validation. |
| `liveness_timeout` | 10 s | Durée maximale du défi. |
| `liveness_yaw_delta` | 0,07 | Variation minimale du proxy de lacet. |
| `liveness_baseline_frames` / `liveness_motion_frames` | 3 / 2 | Images de pose de référence / de mouvement confirmé. |

Les réglages de seuil et de vivacité sont appliqués au démarrage de la caméra
(les contrôles sont verrouillés pendant la session).

## Données locales et confidentialité

- `data/visages.db` : fiches (état civil, descripteur facial) et historique des
  validations/refus.
- `data/photos/` : photos de référence (`person_<uuid>.jpg`, qualité 95).
- Le dossier `data/` est ignoré par git (seul `.gitkeep` est suivi) ; ne
  distribuez jamais une base contenant de vraies personnes.
- Pour utiliser un autre dossier de données :
  `$env:FACE_TRACKING_DATA_DIR = "D:\donnees_locales"`.
- Tout le traitement est local ; seuls `tools/fetch_models.py` (au moment de
  l'installation) et le téléchargement des dépendances nécessitent Internet.
- Aucun modèle n'est entraîné ; aucune image n'est envoyée à un tiers.
- Limites à connaître : la vivacité est une **heuristique** (une vidéo d'un vrai
  visage rejouée sur un écran peut la tromper) ; la reconnaissance dépend de
  l'éclairage, de la pose et de la qualité de la photo de référence. Pour un
  usage à forte sécurité, ajoutez un modèle anti-usurpation dédié et une
  validation par un opérateur formé.
- N'utilisez ce système qu'avec des personnes informées et consentantes, dans
  le respect de la réglementation applicable sur les données personnelles.

## Ligne de commande (suivi)

```powershell
python main.py [-h] [--source SOURCE] [--output OUTPUT] [--detector {yunet,haar}]
               [--scale SCALE] [--max-side MAX_SIDE] [--score SCORE] [--nms NMS]
               [--min-neighbors MIN_NEIGHBORS] [--max-missed MAX_MISSED]
               [--min-hits MIN_HITS] [--no-display] [--no-trails] [--mirror]
               [--landmarks] [--max-frames MAX_FRAMES] [--csv CSV] [--json JSON]
               [--snapshot-dir SNAPSHOT_DIR] [--gui] [--list-detectors] [--version]
```

```powershell
# Voir les détecteurs disponibles
python main.py --list-detectors

# Traitement plus rapide sur un ordinateur lent
python main.py --source ma_video.mp4 --scale 0.6

# Sans fenêtre, avec exports
python main.py --source ma_video.mp4 --no-display `
               --output output/resultat.mp4 --csv output/pistes.csv --json output/synthese.json
```

Les vidéos et captures du suivi restent dans `output/` (ignoré par git) ; les
résultats de `tools/evaluate.py` sont écrits dans `output/evaluation/`.

## Tests et développement

```powershell
# Suite de tests automatisés (unittest, 112 tests)
python -m unittest discover -s tests -v

# Vérifier les modèles sans télécharger
python tools/fetch_models.py --check

# Outils de développement (evaluate.py, présentation, PyInstaller)
python -m pip install -r requirements-dev.txt

# Mesure des détecteurs sur VOS données (vidéo + vérité terrain requises)
python tools/evaluate.py --video ma_video.mp4 --gt verite_terrain.json

# Génère livrables/presentation_reconnaissance_faciale.pptx
python tools/generate_ppt.py

# Exécutable autonome (Windows / macOS / Linux)
powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1
bash tools/build_exe.sh
```

Les livrables académiques (rapport LaTeX et présentation PowerPoint) se trouvent
dans `livrables/`. Le rapport et la diapositive de démonstration insèrent
automatiquement les captures placées dans `livrables/captures/`
(`enregistrement.png`, `reconnaissance.png`, `gestion.png`) ; sinon des
emplacements réservés sont affichés.

Les nouveaux tests couvrent la base locale (`test_database.py`), la
reconnaissance, la qualité, la vivacité et la machine à états
(`test_recognition.py`), l'enregistrement (`test_enrollment.py`) et le fil
caméra (`test_camera.py`), en plus des 55 tests existants de suivi.

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| « Modèle(s) manquant(s) » ou SFace indisponible | modèle absent ou corrompu | `python tools/fetch_models.py` puis relancer |
| `FaceRecognizerSF` absent | OpenCV 5 installé | `python -m pip install "opencv-python>=4.8,<5"` |
| « Impossible d'ouvrir la source 0 » | webcam absente ou occupée | fermez l'autre application, essayez la source `1` |
| « Visage trop petit » | visage trop loin de la caméra | rapprochez-vous (minimum 110 px pour capturer) |
| Image floue | mauvaise lumière ou mouvement | éclairez le visage, stabilisez la caméra |
| « Tournez-vous face à la caméra » | visage de profil | regardez l'objectif pour la photo de référence |
| Vivacité non confirmée | photo plane, flou ou délai dépassé | relancez la vivacité et tournez légèrement la tête |
| CIN déjà enregistré | doublon de fiche | modifiez la fiche existante |
| Visage déjà enregistré | doublon biométrique | remplacez la photo de la personne existante |
| « Aucune personne enregistrée » | base vide | créez d'abord une personne dans **Enregistrement** |
| Accents mal affichés dans la console | page de code Windows | le programme force UTF-8 ; sinon `chcp 65001` |
| `python3-tk` manquant (Linux) | Tkinter absent | `sudo apt install python3-tk` |
| macOS : caméra refusée | autorisation système | Réglages → Confidentialité → Caméra |

Pour réinitialiser complètement l'application, fermez-la puis supprimez
`data/visages.db` et `data/photos/` (action irréversible).

## Structure du dépôt

```
├── main.py                  point d'entrée (interface complète ou suivi CLI)
├── face_tracking/           le programme, découpé en modules
│   ├── config.py            réglages (dont RecognitionConfig), chemins locaux
│   ├── detectors.py         YuNet et Haar derrière une interface unique
│   ├── tracker.py           association, identifiants, lissage
│   ├── annotate.py          rectangles, traînées, points, bandeau
│   ├── pipeline.py          image → détection → suivi → dessin (Suivi)
│   ├── video.py             webcam, fichier vidéo, image fixe
│   ├── fileio.py            images/vidéos robustes aux chemins accentués
│   ├── metrics.py           mesures, CSV, synthèse JSON / Markdown
│   ├── database.py          SQLite : personnes, photos, validations
│   ├── recognition.py       SFace, correspondance, vivacité, session
│   ├── enrollment.py        qualité et capture du visage de référence
│   ├── camera.py            fil de capture caméra (files vers Tkinter)
│   ├── theme.py             palette, polices et styles ttk communs
│   ├── widgets.py           composants Tkinter réutilisables
│   ├── enrollment_page.py   espace « Enregistrement »
│   ├── recognition_page.py  espace « Reconnaissance »
│   ├── people_page.py       espace « Gestion des personnes »
│   ├── capture_dialog.py    dialogue de remplacement de photo
│   ├── gui.py               espace « Suivi » (ex-interface d'origine)
│   ├── app.py               fenêtre principale et navigation
│   └── cli.py               ligne de commande du suivi
├── tools/                   préparation, mesure, livrables et build
│   ├── fetch_models.py      télécharge et vérifie YuNet, SFace, Haar
│   ├── evaluate.py          mesure les détecteurs (--video et --gt requis)
│   ├── generate_ppt.py      génère la présentation PowerPoint des livrables
│   ├── build_exe.ps1/.sh    fabrique l'exécutable autonome
│   └── version_info.txt     métadonnées de l'exécutable
├── livrables/               rapport LaTeX, présentation PowerPoint, captures
├── tests/                   tests automatisés (`unittest`)
├── models/                  YuNet, SFace (ONNX) + cascades Haar
├── face_tracking.spec       recette PyInstaller
├── DEPLOIEMENT.md           installation, portabilité, exécutable
├── README.md                cette page
├── output/                  résultats du suivi (ignoré par git)
└── data/                    base SQLite et photos locales (ignoré par git)
```

Voir [`DEPLOIEMENT.md`](DEPLOIEMENT.md) pour l'installation sur un autre poste,
le dossier portable et la fabrication de l'exécutable autonome.
