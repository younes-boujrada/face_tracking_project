"""Tests de la base locale : personnes, photos, doublons, validations."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from face_tracking.database import (
    DatabaseError,
    DuplicateCinError,
    DuplicateFaceError,
    PersonDatabase,
    PersonNotFoundError,
    normalize_cin,
    normalize_embedding,
)


def basis(index: int = 0, size: int = 128) -> np.ndarray:
    vector = np.zeros(size, dtype=np.float32)
    vector[index] = 1.0
    return vector


def near_basis(index: int = 0, leak: float = 0.1, size: int = 128) -> np.ndarray:
    vector = basis(index, size)
    other = 1 - index
    vector[other] = leak
    return vector / np.linalg.norm(vector)


def make_photo(color: int = 120) -> np.ndarray:
    photo = np.full((360, 360, 3), color, dtype=np.uint8)
    photo[60:300, 60:300] = (color // 2, 200, 90)
    return photo


class DatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.db = PersonDatabase(self.base)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def enroll(self, *, nom: str = "Martin", prenom: str = "Alice", cin: str = "A1",
               embedding: np.ndarray | None = None, **extra: str):
        return self.db.enroll(
            nom=nom, prenom=prenom, cin=cin,
            photo=make_photo(), embedding=basis(0) if embedding is None else embedding,
            **extra,
        )

    def test_starts_empty_and_persists_person_and_photo(self) -> None:
        self.assertEqual(self.db.count(), 0)
        self.assertEqual(self.db.list_people(), [])
        self.assertTrue(self.db.db_path.exists())

        alice = self.enroll(fonction="Ingénieure", departement="Études", telephone="0611223344",
                            email="alice@example.test", adresse="1 rue de Paris", notes="Badge A")
        self.assertEqual(alice.id, 1)
        self.assertEqual(alice.nom_complet, "Alice Martin")
        self.assertEqual(alice.fonction, "Ingénieure")
        self.assertEqual(alice.embedding.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(alice.embedding)), 1.0, places=5)
        self.assertTrue(alice.photo_fichier.startswith("person_"))
        self.assertTrue(alice.photo_fichier.endswith(".jpg"))
        photo_path = self.db.photo_path(alice)
        self.assertTrue(photo_path.exists())
        self.assertEqual(photo_path.parent, self.db.photos_dir)

        loaded = self.db.load_photo(alice)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.shape[1:], (360, 3))

        reopened = PersonDatabase(self.base)
        self.assertEqual(reopened.count(), 1)
        self.assertEqual(reopened.get_person(alice.id).cin, "A1")

    def test_duplicate_cin_is_rejected_case_and_spaces_insensitive(self) -> None:
        alice = self.enroll(cin="ab 123")
        with self.assertRaises(DuplicateCinError) as caught:
            self.enroll(nom="Autre", prenom="Bob", cin="AB123", embedding=basis(1))
        self.assertIsNotNone(caught.exception.existing)
        self.assertEqual(caught.exception.existing.id, alice.id)
        self.assertEqual(normalize_cin(" ab 123 "), "AB123")

        bob = self.enroll(nom="Autre", prenom="Bob", cin="XY-9", embedding=basis(1))
        with self.assertRaises(DuplicateCinError):
            self.db.update_person_info(bob.id, nom="Autre", prenom="Bob", cin="ab123")

    def test_update_person_info_keeps_face_and_photo(self) -> None:
        alice = self.enroll()
        updated = self.db.update_person_info(
            alice.id, nom="Durand", prenom="Alice", cin="A1", fonction="Cheffe",
            departement="RH", telephone="0102030405", email="a@d.test",
            adresse="2 avenue", notes="nouvelle note",
        )
        self.assertEqual(updated.nom_complet, "Alice Durand")
        self.assertEqual(updated.fonction, "Cheffe")
        self.assertEqual(updated.photo_fichier, alice.photo_fichier)
        np.testing.assert_allclose(updated.embedding, alice.embedding)
        self.assertEqual(updated.date_creation, alice.date_creation)

    def test_face_duplicate_is_rejected_and_photo_replacement_cleans_old_file(self) -> None:
        alice = self.enroll()
        with self.assertRaises(DuplicateFaceError) as caught:
            self.enroll(nom="Clone", prenom="Alice", cin="A2", embedding=near_basis(0, 0.2))
        self.assertEqual(caught.exception.person.id, alice.id)
        self.assertGreater(caught.exception.similarity, 0.55)
        self.assertEqual(self.db.count(), 1)

        bob = self.enroll(nom="Bernard", prenom="Bob", cin="B2", embedding=basis(1))
        old_photo = self.db.photo_path(bob)
        with self.assertRaises(DuplicateFaceError):
            self.db.replace_photo(bob.id, make_photo(30), near_basis(0, 0.15))
        self.assertEqual(self.db.photo_path(bob), old_photo)
        self.assertTrue(old_photo.exists())

        replaced = self.db.replace_photo(bob.id, make_photo(30), basis(2))
        self.assertNotEqual(replaced.photo_fichier, bob.photo_fichier)
        self.assertFalse(old_photo.exists())
        self.assertTrue(self.db.photo_path(replaced).exists())
        np.testing.assert_allclose(replaced.embedding, basis(2))

    def test_delete_person_cascades_photo_embedding_and_validations(self) -> None:
        alice = self.enroll(nom="Martin", prenom="Alice", cin="A1", embedding=basis(0))
        bob = self.enroll(nom="Bernard", prenom="Bob", cin="B2", embedding=basis(1))
        alice_photo = self.db.photo_path(alice)
        bob_photo = self.db.photo_path(bob)
        self.db.record_validation(alice.id, "valide", 0.82)
        self.db.record_validation(bob.id, "refuse", 0.75)

        self.db.delete_person(alice.id)
        self.assertEqual(self.db.count(), 1)
        self.assertFalse(alice_photo.exists())
        self.assertTrue(bob_photo.exists())
        with self.assertRaises(PersonNotFoundError):
            self.db.get_person(alice.id)
        validations = self.db.list_validations()
        self.assertEqual([v.personne_id for v in validations], [bob.id])
        with self.assertRaises(PersonNotFoundError):
            self.db.record_validation(alice.id, "valide", 0.9)
        with self.assertRaises(DatabaseError):
            self.db.delete_person(999)

    def test_search_is_accent_and_case_insensitive(self) -> None:
        self.enroll(nom="Bénard", prenom="Aïcha", cin="CIN-77", fonction="Directrice",
                    departement="Éducation", telephone="0699887766", email="aicha@exemple.test",
                    embedding=basis(0))
        self.enroll(nom="Dupont", prenom="Jean", cin="CIN-88", fonction="Agent",
                    departement="Logistique", embedding=basis(1))

        for query, expected in (
            ("aicha", 1), ("AÏCHA", 1), ("benard", 1), ("BÉNARD", 1),
            ("directrice", 1), ("education", 1), ("cin-77", 1), ("aicha@exemple", 1),
            ("dupont", 1), ("agent", 1), ("", 2), ("   ", 2), ("inconnu", 0),
        ):
            with self.subTest(query=query):
                names = [person.nom for person in self.db.search_people(query)]
                self.assertEqual(len(names), expected)

    def test_field_and_data_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.db.enroll(nom="", prenom="Alice", cin="A1", photo=make_photo(), embedding=basis(0))
        with self.assertRaises(ValueError):
            self.db.enroll(nom="Martin", prenom="", cin="A1", photo=make_photo(), embedding=basis(0))
        with self.assertRaises(ValueError):
            self.db.enroll(nom="Martin", prenom="Alice", cin=" ", photo=make_photo(), embedding=basis(0))
        for bad_embedding in (np.zeros(128, dtype=np.float32), basis(0, size=8),
                              np.full(128, np.nan, dtype=np.float32)):
            with self.subTest(bad_embedding=bad_embedding):
                with self.assertRaises(ValueError):
                    normalize_embedding(bad_embedding)
                with self.assertRaises(ValueError):
                    self.db.enroll(nom="Martin", prenom="Alice", cin="A1",
                                   photo=make_photo(), embedding=bad_embedding)
        for bad_photo in (np.zeros((0, 0, 3), dtype=np.uint8),
                          np.zeros((10, 10, 4), dtype=np.uint8),
                          np.zeros((10, 10, 3), dtype=np.float32)):
            with self.subTest(shape=bad_photo.shape, dtype=bad_photo.dtype):
                with self.assertRaises(ValueError):
                    self.db.enroll(nom="Martin", prenom="Alice", cin="A1",
                                   photo=bad_photo, embedding=basis(0))
        self.assertEqual(self.db.count(), 0)

    def test_validation_records_roundtrip(self) -> None:
        alice = self.enroll()
        record = self.db.record_validation(
            alice.id, "valide", 0.9123, date_heure="2026-01-02T10:11:12", nom_complet="Alice Martin"
        )
        self.assertIsNotNone(record.id)
        self.assertEqual(record.resultat, "valide")
        self.assertAlmostEqual(record.confiance, 0.9123)
        refused = self.db.record_validation(alice.id, "refuse", 0.45)
        self.assertEqual(refused.nom_complet, "Alice Martin")

        records = self.db.list_validations()
        self.assertEqual(len(records), 2)
        self.assertEqual({r.resultat for r in records}, {"valide", "refuse"})
        with self.assertRaises(ValueError):
            self.db.record_validation(alice.id, "peut-etre", 0.5)


if __name__ == "__main__":
    unittest.main()
