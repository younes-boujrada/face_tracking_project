# -*- mode: python ; coding: utf-8 -*-
"""Recette PyInstaller : fabrique un dossier autonome `dist/SuiviVisages/`.

Utilisation (depuis la racine du projet) :

    python -m PyInstaller --noconfirm --clean face_tracking.spec

ou, plus simplement :

    powershell -ExecutionPolicy Bypass -File tools/build_exe.ps1   # Windows
    bash tools/build_exe.sh                                        # macOS / Linux

Le dossier produit contient l'interpréteur Python, OpenCV, Tkinter et les
modèles (YuNet, SFace, Haar). Il ne demande ni Python ni Internet sur la
machine cible. Les fichiers écrits par le programme vont dans des sous-dossiers
`output/` (vidéos, captures) et `data/` (base SQLite, photos des personnes)
créés à côté de l'exécutable : aucune donnée personnelle n'est embarquée.
"""
from pathlib import Path

ROOT = Path(SPECPATH)  # fourni par PyInstaller : dossier du fichier .spec

MODELS = [
    ROOT / "models" / "face_detection_yunet_2023mar.onnx",
    ROOT / "models" / "face_recognition_sface_2021dec.onnx",
    ROOT / "models" / "haarcascade_frontalface_default.xml",
    ROOT / "models" / "haarcascade_profileface.xml",
]

datas = [(str(path), path.parent.name) for path in MODELS if path.exists()]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # Ces bibliothèques ne servent qu'aux outils de développement : les exclure
    # allège nettement le dossier final.
    excludes=["matplotlib", "pandas", "scipy", "PIL", "IPython", "pytest", "setuptools"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SuiviVisages",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,  # garde la ligne de commande fonctionnelle
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    version=str(ROOT / "tools" / "version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SuiviVisages",
)
