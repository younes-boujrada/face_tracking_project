"""Base de données locale des personnes enregistrées (SQLite) et photos.

Une seule base par installation, dans `data/visages.db`, et un dossier de
photos `data/photos/`. Chaque personne possède :

* sa fiche d'état civil (nom, prénom, CIN, fonction, département, téléphone,
  e-mail, adresse, notes) ;
* une photo de référence stockée localement ;
* son descripteur facial SFace (vecteur de 128 nombres flottants), stocké dans
  la même ligne que la fiche pour rester lié à la bonne personne.

La suppression d'une personne supprime sa ligne, son descripteur et son fichier
photo (et, par cascade, ses validations). Aucune donnée de démonstration n'est
créée : la base démarre vide.
"""
from __future__ import annotations

import sqlite3
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .config import RecognitionConfig, data_dir
from .fileio import read_image, write_image

EMBEDDING_DTYPE = np.float32


class DatabaseError(Exception):
    """Erreur générale de la base locale."""


class PersonNotFoundError(DatabaseError):
    """Personne absente de la base."""


class DuplicateCinError(DatabaseError):
    """Un CIN identique est déjà enregistré."""

    def __init__(self, message: str, existing: "Person | None" = None) -> None:
        super().__init__(message)
        self.existing = existing


class DuplicateFaceError(DatabaseError):
    """Ce visage correspond déjà à une personne enregistrée."""

    def __init__(self, person: "Person", similarity: float) -> None:
        self.person = person
        self.similarity = float(similarity)
        super().__init__(
            f"Ce visage correspond déjà à {person.nom_complet} "
            f"(CIN {person.cin}, similarité {similarity * 100:.0f} %). "
            "Modifiez sa fiche ou remplacez sa photo au lieu de créer un doublon."
        )


@dataclass(frozen=True)
class Person:
    """Fiche complète d'une personne enregistrée."""

    id: int | None
    nom: str
    prenom: str
    cin: str
    fonction: str = ""
    departement: str = ""
    telephone: str = ""
    email: str = ""
    adresse: str = ""
    notes: str = ""
    photo_fichier: str = ""
    embedding: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=EMBEDDING_DTYPE))
    date_creation: str = ""
    date_modification: str = ""

    @property
    def nom_complet(self) -> str:
        return f"{self.prenom} {self.nom}".strip()


@dataclass(frozen=True)
class ValidationRecord:
    """Trace d'une validation ou d'un refus manuel par l'administrateur."""

    personne_id: int
    resultat: str  # "valide" ou "refuse"
    confiance: float
    date_heure: str
    nom_complet: str = ""
    id: int | None = None


def normalize_cin(cin: str) -> str:
    """Forme canonique du CIN : sans espaces, en majuscules."""
    return "".join(str(cin).split()).upper()


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_embedding(embedding: object) -> np.ndarray:
    """Vecteur float32 unitaire ; lève ValueError si le descripteur est invalide."""
    vector = np.asarray(embedding, dtype=EMBEDDING_DTYPE).reshape(-1)
    if vector.size < 16:
        raise ValueError("Descripteur facial invalide (vecteur vide ou trop court).")
    if not np.all(np.isfinite(vector)):
        raise ValueError("Descripteur facial invalide (valeurs non finies).")
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        raise ValueError("Descripteur facial invalide (norme nulle).")
    return (vector / norm).astype(EMBEDDING_DTYPE)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return -1.0
    return float(np.dot(a, b))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS personnes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nom TEXT NOT NULL,
    prenom TEXT NOT NULL,
    cin TEXT NOT NULL,
    cin_normalise TEXT NOT NULL UNIQUE,
    fonction TEXT NOT NULL DEFAULT '',
    departement TEXT NOT NULL DEFAULT '',
    telephone TEXT NOT NULL DEFAULT '',
    email TEXT NOT NULL DEFAULT '',
    adresse TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    photo_fichier TEXT NOT NULL,
    visage_embedding BLOB NOT NULL,
    modele_embedding TEXT NOT NULL DEFAULT 'sface',
    date_creation TEXT NOT NULL,
    date_modification TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS validations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    personne_id INTEGER NOT NULL,
    resultat TEXT NOT NULL CHECK (resultat IN ('valide', 'refuse')),
    confiance REAL NOT NULL,
    date_heure TEXT NOT NULL,
    FOREIGN KEY (personne_id) REFERENCES personnes(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_validations_personne ON validations(personne_id);
"""


class PersonDatabase:
    """Accès à la base SQLite et aux photos locales.

    Chaque opération ouvre sa propre connexion : l'objet peut donc être utilisé
    depuis le fil d'interface comme depuis le fil de la caméra sans partage de
    connexion.
    """

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
        photos_dir: str | Path | None = None,
    ) -> None:
        base = Path(base_dir) if base_dir is not None else data_dir()
        self.data_dir = base
        self.db_path = Path(db_path) if db_path is not None else base / "visages.db"
        self.photos_dir = Path(photos_dir) if photos_dir is not None else base / "photos"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.photos_dir.mkdir(parents=True, exist_ok=True)
        self._initialize()

    # -- infrastructure -------------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.db_path), timeout=10.0)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(_SCHEMA)

    @staticmethod
    def _row_to_person(row: sqlite3.Row) -> Person:
        embedding = np.frombuffer(row["visage_embedding"], dtype=EMBEDDING_DTYPE).copy()
        return Person(
            id=int(row["id"]),
            nom=row["nom"],
            prenom=row["prenom"],
            cin=row["cin"],
            fonction=row["fonction"],
            departement=row["departement"],
            telephone=row["telephone"],
            email=row["email"],
            adresse=row["adresse"],
            notes=row["notes"],
            photo_fichier=row["photo_fichier"],
            embedding=embedding,
            date_creation=row["date_creation"],
            date_modification=row["date_modification"],
        )

    @staticmethod
    def _row_to_validation(row: sqlite3.Row) -> ValidationRecord:
        return ValidationRecord(
            id=int(row["id"]),
            personne_id=int(row["personne_id"]),
            resultat=row["resultat"],
            confiance=float(row["confiance"]),
            date_heure=row["date_heure"],
            nom_complet=row["nom_complet"] if "nom_complet" in row.keys() else "",
        )

    # -- validation des entrées ----------------------------------------------
    @staticmethod
    def _clean_fields(
        *,
        nom: str,
        prenom: str,
        cin: str,
        fonction: str = "",
        departement: str = "",
        telephone: str = "",
        email: str = "",
        adresse: str = "",
        notes: str = "",
    ) -> dict[str, str]:
        cleaned = {
            "nom": str(nom or "").strip(),
            "prenom": str(prenom or "").strip(),
            "cin": str(cin or "").strip(),
            "fonction": str(fonction or "").strip(),
            "departement": str(departement or "").strip(),
            "telephone": str(telephone or "").strip(),
            "email": str(email or "").strip(),
            "adresse": str(adresse or "").strip(),
            "notes": str(notes or "").strip(),
        }
        if not cleaned["nom"] or not cleaned["prenom"] or not cleaned["cin"]:
            raise ValueError("Le nom, le prénom et le CIN sont obligatoires.")
        cleaned["cin_normalise"] = normalize_cin(cleaned["cin"])
        return cleaned

    @staticmethod
    def _clean_photo(photo: object) -> np.ndarray:
        image = np.asarray(photo)
        if image.size == 0 or image.ndim not in (2, 3):
            raise ValueError("Photo de référence invalide.")
        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError("La photo doit être une image couleur (BGR).")
        if image.dtype != np.uint8:
            raise ValueError("La photo doit être une image 8 bits.")
        return image

    # -- chemins et photos ----------------------------------------------------
    def photo_path(self, person_or_filename: Person | str) -> Path:
        """Chemin local de la photo (seul le nom de fichier est accepté)."""
        filename = person_or_filename.photo_fichier if isinstance(person_or_filename, Person) else str(person_or_filename)
        return self.photos_dir / Path(filename).name

    def load_photo(self, person_or_filename: Person | str) -> np.ndarray | None:
        """Relit la photo de référence depuis le disque (None si absente)."""
        return read_image(self.photo_path(person_or_filename))

    def _write_photo(self, photo: np.ndarray) -> str:
        filename = f"person_{uuid.uuid4().hex}.jpg"
        path = self.photos_dir / filename
        if not write_image(path, photo, quality=95):
            raise DatabaseError("Impossible d'enregistrer la photo de référence dans le dossier local.")
        return filename

    def _remove_photo(self, filename: str) -> None:
        if not filename:
            return
        try:
            self.photo_path(filename).unlink(missing_ok=True)
        except OSError:
            pass

    # -- doublons -------------------------------------------------------------
    @staticmethod
    def _find_duplicate(
        people: Sequence[Person],
        embedding: np.ndarray,
        threshold: float,
        exclude_id: int | None = None,
    ) -> tuple[Person, float] | None:
        best: tuple[Person, float] | None = None
        for person in people:
            if exclude_id is not None and person.id == exclude_id:
                continue
            candidate = normalize_embedding(person.embedding) if person.embedding.size else None
            if candidate is None:
                continue
            score = _cosine(embedding, candidate)
            if best is None or score > best[1]:
                best = (person, score)
        if best is not None and best[1] >= threshold:
            return best
        return None

    def find_duplicate_face(
        self,
        embedding: object,
        *,
        exclude_id: int | None = None,
        threshold: float | None = None,
    ) -> tuple[Person, float] | None:
        """Renvoie (personne, similarité) si le visage est déjà enregistré."""
        limit = RecognitionConfig().duplicate_threshold if threshold is None else float(threshold)
        vector = normalize_embedding(embedding)
        return self._find_duplicate(self.list_people(), vector, limit, exclude_id)

    # -- lecture --------------------------------------------------------------
    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM personnes").fetchone()
            return int(row["total"]) if row else 0

    def list_people(self) -> list[Person]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM personnes ORDER BY nom COLLATE NOCASE, prenom COLLATE NOCASE, id"
            ).fetchall()
            return [self._row_to_person(row) for row in rows]

    def search_people(self, query: str) -> list[Person]:
        """Filtre sur nom, prénom, CIN, fonction, département, téléphone, e-mail."""
        people = self.list_people()
        needle = _strip_accents(str(query or "")).casefold().strip()
        if not needle:
            return people

        def haystack(person: Person) -> str:
            return _strip_accents(" ".join((
                person.nom, person.prenom, person.cin, person.fonction,
                person.departement, person.telephone, person.email, person.notes,
            ))).casefold()

        return [person for person in people if needle in haystack(person)]

    def get_person(self, person_id: int) -> Person:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM personnes WHERE id = ?", (int(person_id),)).fetchone()
            if row is None:
                raise PersonNotFoundError(f"Personne introuvable (identifiant {person_id}).")
            return self._row_to_person(row)

    # -- écriture -------------------------------------------------------------
    def enroll(
        self,
        *,
        nom: str,
        prenom: str,
        cin: str,
        photo: np.ndarray,
        embedding: object,
        fonction: str = "",
        departement: str = "",
        telephone: str = "",
        email: str = "",
        adresse: str = "",
        notes: str = "",
        duplicate_threshold: float | None = None,
    ) -> Person:
        """Enregistre une nouvelle personne : fiche + photo locale + descripteur."""
        fields = self._clean_fields(
            nom=nom, prenom=prenom, cin=cin, fonction=fonction, departement=departement,
            telephone=telephone, email=email, adresse=adresse, notes=notes,
        )
        image = self._clean_photo(photo)
        vector = normalize_embedding(embedding)
        limit = RecognitionConfig().duplicate_threshold if duplicate_threshold is None else float(duplicate_threshold)

        people = self.list_people()
        for existing in people:
            if normalize_cin(existing.cin) == fields["cin_normalise"]:
                raise DuplicateCinError(
                    f"Une personne avec ce CIN est déjà enregistrée : {existing.nom_complet}.", existing
                )
        duplicate = self._find_duplicate(people, vector, limit)
        if duplicate is not None:
            raise DuplicateFaceError(*duplicate)

        filename = self._write_photo(image)
        now = _now()
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    INSERT INTO personnes (
                        nom, prenom, cin, cin_normalise, fonction, departement, telephone,
                        email, adresse, notes, photo_fichier, visage_embedding,
                        modele_embedding, date_creation, date_modification
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'sface', ?, ?)
                    """,
                    (
                        fields["nom"], fields["prenom"], fields["cin"], fields["cin_normalise"],
                        fields["fonction"], fields["departement"], fields["telephone"],
                        fields["email"], fields["adresse"], fields["notes"], filename,
                        vector.tobytes(), now, now,
                    ),
                )
                person_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as error:
            self._remove_photo(filename)
            raise DuplicateCinError("Une personne avec ce CIN est déjà enregistrée.") from error
        except Exception:
            self._remove_photo(filename)
            raise
        return self.get_person(person_id)

    def update_person_info(
        self,
        person_id: int,
        *,
        nom: str,
        prenom: str,
        cin: str,
        fonction: str = "",
        departement: str = "",
        telephone: str = "",
        email: str = "",
        adresse: str = "",
        notes: str = "",
    ) -> Person:
        """Modifie la fiche d'état civil sans toucher à la photo ni au visage."""
        fields = self._clean_fields(
            nom=nom, prenom=prenom, cin=cin, fonction=fonction, departement=departement,
            telephone=telephone, email=email, adresse=adresse, notes=notes,
        )
        self.get_person(person_id)  # vérifie l'existence
        with self._connect() as connection:
            conflict = connection.execute(
                "SELECT id FROM personnes WHERE cin_normalise = ? AND id <> ?",
                (fields["cin_normalise"], int(person_id)),
            ).fetchone()
            if conflict is not None:
                raise DuplicateCinError("Une autre personne possède déjà ce CIN.")
            try:
                connection.execute(
                    """
                    UPDATE personnes SET
                        nom = ?, prenom = ?, cin = ?, cin_normalise = ?, fonction = ?,
                        departement = ?, telephone = ?, email = ?, adresse = ?, notes = ?,
                        date_modification = ?
                    WHERE id = ?
                    """,
                    (
                        fields["nom"], fields["prenom"], fields["cin"], fields["cin_normalise"],
                        fields["fonction"], fields["departement"], fields["telephone"],
                        fields["email"], fields["adresse"], fields["notes"], _now(), int(person_id),
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise DuplicateCinError("Une autre personne possède déjà ce CIN.") from error
        return self.get_person(person_id)

    def replace_photo(
        self,
        person_id: int,
        photo: np.ndarray,
        embedding: object,
        *,
        duplicate_threshold: float | None = None,
    ) -> Person:
        """Remplace la photo et le descripteur facial d'une personne existante."""
        previous = self.get_person(person_id)
        image = self._clean_photo(photo)
        vector = normalize_embedding(embedding)
        limit = RecognitionConfig().duplicate_threshold if duplicate_threshold is None else float(duplicate_threshold)
        duplicate = self.find_duplicate_face(vector, exclude_id=int(person_id), threshold=limit)
        if duplicate is not None:
            raise DuplicateFaceError(*duplicate)

        filename = self._write_photo(image)
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE personnes
                    SET photo_fichier = ?, visage_embedding = ?, modele_embedding = 'sface',
                        date_modification = ?
                    WHERE id = ?
                    """,
                    (filename, vector.tobytes(), _now(), int(person_id)),
                )
        except Exception:
            self._remove_photo(filename)
            raise
        if previous.photo_fichier and previous.photo_fichier != filename:
            self._remove_photo(previous.photo_fichier)
        return self.get_person(person_id)

    def delete_person(self, person_id: int) -> None:
        """Supprime la fiche, le descripteur facial, la photo et les validations."""
        person = self.get_person(person_id)
        with self._connect() as connection:
            connection.execute("DELETE FROM personnes WHERE id = ?", (int(person_id),))
        self._remove_photo(person.photo_fichier)

    # -- validations manuelles ------------------------------------------------
    def record_validation(
        self,
        personne_id: int,
        resultat: str,
        confiance: float,
        *,
        date_heure: str | None = None,
        nom_complet: str = "",
    ) -> ValidationRecord:
        """Enregistre une validation ou un refus décidé par l'administrateur."""
        if resultat not in ("valide", "refuse"):
            raise ValueError("resultat doit valoir 'valide' ou 'refuse'.")
        person = self.get_person(personne_id)
        when = date_heure or _now()
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO validations (personne_id, resultat, confiance, date_heure) VALUES (?, ?, ?, ?)",
                (int(personne_id), resultat, float(confiance), when),
            )
            record_id = int(cursor.lastrowid)
        return ValidationRecord(
            id=record_id,
            personne_id=int(personne_id),
            resultat=resultat,
            confiance=float(confiance),
            date_heure=when,
            nom_complet=nom_complet or person.nom_complet,
        )

    def list_validations(self, limit: int = 50) -> list[ValidationRecord]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT v.id, v.personne_id, v.resultat, v.confiance, v.date_heure,
                       p.prenom || ' ' || p.nom AS nom_complet
                FROM validations v
                JOIN personnes p ON p.id = v.personne_id
                ORDER BY v.date_heure DESC, v.id DESC
                LIMIT ?
                """,
                (max(int(limit), 1),),
            ).fetchall()
            return [self._row_to_validation(row) for row in rows]
