# Déploiement et compatibilité

Ce document répond à deux questions : **sur quels ordinateurs le projet
fonctionne-t-il ?** et **comment l'installer ou le distribuer ?**

## 1. Réponse courte

Le projet fonctionne sur les PC récents, sans carte graphique et sans connexion
Internet une fois installé :

| Système | Version minimale | État |
|---|---|---|
| Windows | 10 ou 11, 64 bits | testé (Windows 11, Python 3.11, OpenCV 4.14, SFace) |
| macOS | 11 Big Sur ou plus récent, Intel ou Apple Silicon | compatible (roue `opencv-python` universelle) |
| Linux | Ubuntu 20.04 / Debian 11 ou équivalent, 64 bits | compatible (paquet `python3-tk` requis pour l'interface) |

Ce qui est **nécessaire** :

- un processeur 64 bits (x86-64 ou ARM64) ;
- Python 3.10 ou plus récent — **ou** l'exécutable autonome, qui n'a pas besoin
  de Python ;
- environ 300 Mo d'espace disque pour l'environnement Python (OpenCV, NumPy) ;
  le modèle SFace ajoute environ 39 Mo dans `models/` ;
- une webcam pour l'enregistrement et la reconnaissance en direct ; le suivi
  peut aussi traiter des fichiers vidéo ou des images.

Ce qui n'est **pas** nécessaire : carte graphique, CUDA, accès administrateur,
Internet au fonctionnement (les modèles sont téléchargés une fois avec
`tools/fetch_models.py` puis restent locaux).

Ce qui ne fonctionne **pas** : Windows 7/8, Python 32 bits, Android, iOS,
ChromeOS, et les serveurs sans affichage graphique pour l'interface Tkinter
(le mode suivi en ligne de commande reste utilisable avec `--no-display`).

La reconnaissance s'appuie sur `cv2.FaceRecognizerSF` et `cv2.CascadeClassifier` :
**OpenCV 4.x est obligatoire** (`requirements.txt` impose `<5`). OpenCV 5 a
supprimé ces deux API.

## 2. Trois façons de déployer

### A. Installation classique avec Python (recommandée pour travailler)

```powershell
cd face_tracking_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/fetch_models.py       # YuNet, SFace, cascades Haar (absents ou invalides seulement)
python main.py                     # interface graphique complète
```

Sous Linux ou macOS, remplacez l'activation par `source .venv/bin/activate`.
`tools/fetch_models.py` vérifie la taille et l'empreinte SHA-256 de chaque
fichier : une installation peut donc être préparée hors ligne en copiant
`models/` à la main depuis une autre machine.

Pour les outils de mesure et l'exécutable :

```powershell
python -m pip install -r requirements-dev.txt
python tools/evaluate.py --video ma_video.mp4 --gt verite_terrain.json
```

`tools/evaluate.py` exige désormais une vidéo et sa vérité terrain fournies par
l'utilisateur ; aucune séquence de démonstration n'est livrée.

### B. Dossier portable, sans installation

Un dossier contenant `main.py`, `face_tracking/`, `models/` et `requirements.txt`
suffit pour recréer un environnement sur la machine cible :

```powershell
# Sur une machine de même architecture, après l'installation A :
Compress-Archive -Path main.py, face_tracking, models, requirements.txt, README.md, DEPLOIEMENT.md `
                 -DestinationPath reconnaissance_faciale.zip
```

Sur la machine cible, décompressez puis créez un nouvel environnement (un
`.venv` n'est **pas** portable d'un PC à l'autre) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

> Ne recopiez **jamais** le dossier `data/` d'une machine contenant de vraies
> personnes : la base serait distribuée avec leurs photos et descripteurs
> faciaux. Sur la machine cible, l'application crée elle-même un `data/` vide.

### C. Exécutable autonome

L'exécutable embarque Python, OpenCV, Tkinter, les modèles (YuNet, SFace, Haar)
et le code des quatre espaces. **Aucune installation n'est nécessaire sur le PC
cible.**

```powershell
# Une seule fois, sur la machine de construction :
python -m pip install -r requirements-dev.txt
python tools/fetch_models.py
powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1
```

Résultat : `dist\SuiviVisages\SuiviVisages.exe` et son dossier de dépendances.
Lancez l'exécutable sans argument pour ouvrir l'interface complète, ou avec les
mêmes options que `main.py` :

```powershell
.\dist\SuiviVisages\SuiviVisages.exe
.\dist\SuiviVisages\SuiviVisages.exe --list-detectors
.\dist\SuiviVisages\SuiviVisages.exe --source "C:\videos\essai.mp4" --no-display --output sortie.mp4
```

Pour distribuer, compressez le **dossier entier** `dist\SuiviVisages` (pas
seulement le `.exe`) :

```powershell
Compress-Archive -Path dist\SuiviVisages -DestinationPath SuiviVisages_windows.zip
```

Au fonctionnement, les fichiers créés sont écrits à côté de l'exécutable :

- `data/visages.db` et `data/photos/` : personnes enregistrées localement ;
- `output/` : vidéos annotées et captures du suivi.

Déposez donc le dossier dans un emplacement où l'utilisateur a le droit
d'écrire (Bureau, Documents, clé USB). Un dossier système en lecture seule
empêcherait l'enregistrement des personnes et des vidéos.

Sous macOS ou Linux, la même recette s'applique :

```bash
python3 -m pip install -r requirements-dev.txt
python3 tools/fetch_models.py
bash tools/build_exe.sh
./dist/SuiviVisages/SuiviVisages
```

Les binaires PyInstaller ne sont **pas** multiplateformes : construisez
l'exécutable sur le système où il doit tourner. Un binaire macOS non signé est
bloqué au premier lancement : clic droit → **Ouvrir**, ou
`xattr -dr com.apple.quarantine dist/SuiviVisages`.

## 3. Préparer un poste pour une démonstration

1. Copier le dossier de l'application (ou l'exécutable) sur le PC de
   présentation, sans dossier `data/` provenant d'une autre machine.
2. Vérifier le démarrage hors ligne : l'interface s'ouvre sur **Enregistrement**
   et la barre latérale indique « Modèles prêts (YuNet + SFace) ».
3. Vérifier la webcam (autorisation caméra, index `0`, puis `1` dans la liste
   **Source** si plusieurs caméras).
4. Créer une personne de test consentante avec l'espace **Enregistrement**, la
   retrouver dans **Reconnaissance** (valider/refuser) et dans **Gestion des
   personnes** (modifier, remplacer la photo, supprimer).
5. Tester l'espace **Suivi** avec la webcam ou une courte vidéo personnelle.
6. Vérifier que le dossier de l'application est accessible en écriture
   (`data/` et `output/` sont créés automatiquement).
7. Sur Windows, un exécutable non signé peut déclencher SmartScreen :
   « Informations complémentaires » → « Exécuter quand même ».

## 4. Formats et codecs (espace Suivi)

- **Entrées** : MP4 (H.264/H.265), AVI (MJPEG, Xvid), MOV, MKV, WebM, ainsi que
  PNG, JPEG, BMP, WebP, TIFF. Un fichier exotique (HEVC 10 bits, ProRes) peut
  échouer : convertissez-le en H.264 avec HandBrake ou
  `ffmpeg -i entree.mov -c:v libx264 sortie.mp4`.
- **Sorties vidéo** : MP4 (codec `mp4v`) par défaut, AVI (Xvid) ou MKV.
  L'écriture passe par un fichier temporaire puis un renommage : un arrêt
  brutal ne laisse pas de fichier tronqué, et les noms accentués
  (`vidéo_élève.mp4`) sont acceptés.
- **Images** : lecture et écriture via `imdecode`/`imencode`, donc les chemins
  avec accents, espaces ou caractères chinois fonctionnent — un défaut connu de
  `cv2.imread`/`cv2.imwrite` sous Windows, corrigé ici.
- **Photos de référence** : JPEG qualité 95 dans `data/photos/`.
- **CSV** : encodage UTF-8 avec BOM, pour qu'Excel affiche correctement les
  accents.

## 5. Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| « OpenCV n'est pas installé » | mauvais interpréteur Python | utilisez `.\.venv\Scripts\python.exe` ou activez le venv |
| « Modèle(s) manquant(s) » / SFace indisponible | modèle absent ou corrompu | `python tools/fetch_models.py` |
| `FaceRecognizerSF` absent | OpenCV 5 installé | `python -m pip install "opencv-python>=4.8,<5"` |
| « Impossible d'ouvrir la source 0 » | webcam absente ou déjà utilisée | fermez l'application qui utilise la caméra, essayez la source `1` |
| « Visage trop petit » | visage trop éloigné | rapprochez-vous (110 px minimum pour capturer) |
| Image floue | faible luminosité ou mouvement | éclairez le visage, stabilisez la caméra |
| Vivacité non confirmée | photo plane, flou ou délai dépassé | relancez le défi et tournez légèrement la tête |
| CIN ou visage déjà enregistré | doublon | modifiez la fiche existante ou remplacez sa photo |
| Base vide au premier lancement | comportement normal | enregistrez une personne ; aucune donnée fictive n'est fournie |
| Impossible d'enregistrer une personne | dossier en lecture seule | déplacez l'application dans un dossier inscriptible |
| Fenêtre impossible / pas d'affichage | session sans écran (SSH, serveur) | utilisez le suivi avec `--no-display` |
| Accents mal affichés dans la console | page de code Windows | le programme force l'UTF-8 ; sinon `chcp 65001` |
| `python3-tk` manquant (Linux) | paquet Tkinter absent | `sudo apt install python3-tk` |
| macOS : caméra refusée | autorisation système | Réglages → Confidentialité → Caméra → autoriser le Terminal |

## 6. Vie privée et sécurité

- **Aucune image n'est envoyée sur le réseau** : détection, descripteurs,
  reconnaissance, vivacité et stockage sont entièrement locaux.
- Les personnes, photos et validations restent dans `data/` ; les vidéos et
  captures du suivi dans `output/`. Supprimez ces dossiers après usage ou avant
  de céder le matériel.
- La suppression d'une personne dans **Gestion des personnes** efface sa fiche,
  son descripteur facial, sa photo locale et ses validations (cascade SQLite).
- Aucune identité n'est validée automatiquement : l'administrateur clique sur
  **Valider** ou **Refuser**. En cas de correspondance incertaine ou inconnue,
  aucune information personnelle n'est affichée.
- La vivacité est une **heuristique anti-photo** (mouvement de tête et netteté),
  pas une preuve biométrique : une vidéo d'un vrai visage rejouée sur un écran
  peut la tromper. Pour un usage à forte sécurité, ajoutez un modèle
  anti-usurpation dédié.
- Les modèles se téléchargent depuis OpenCV Zoo / OpenCV (YuNet, SFace, Haar) ;
  une fois dans `models/`, l'application n'a plus besoin d'Internet.
- N'enregistrez que des personnes informées et consentantes, dans le respect de
  la réglementation applicable sur les données personnelles. Ne livrez jamais
  une base `data/` contenant de vraies personnes dans un dépôt ou une archive.

## 7. Vérifications avant de livrer

```powershell
# 1. Tests automatisés (112 tests, bibliothèque standard uniquement)
python -m unittest discover -s tests -q

# 2. Modèles présents et valides (YuNet, SFace, Haar)
python tools/fetch_models.py --check

# 3. Interface : lancement manuel
python main.py

# 4. Suivi en ligne de commande sur une vidéo personnelle
python main.py --source ma_video.mp4 --no-display `
               --output output/verification.mp4 --json output/verification.json

# 5. Nettoyage avant diffusion
#    supprimer data/visages.db, data/photos/*, output/* et build/ éventuel
```

Si ces vérifications passent et qu'aucune donnée personnelle ne reste dans le
dossier à distribuer, le projet est prêt à être installé sur un autre PC ou
présenté.
