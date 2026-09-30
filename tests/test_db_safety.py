"""A fixture `test_db_url` (tests/conftest.py) apaga o schema inteiro do banco que recebe.
Estes testes garantem que ela nunca aponta sem querer para o banco de desenvolvimento."""

import pytest

from app.db import assert_is_test_database

DEV = "postgresql://rag:rag@localhost:5433/rag"
TEST = "postgresql://rag:rag@localhost:5433/rag_test"


def test_accepts_a_url_ending_in_test_and_different_from_dev() -> None:
    assert_is_test_database(TEST, DEV)  # não levanta


def test_rejects_a_database_name_not_ending_in_test() -> None:
    with pytest.raises(RuntimeError, match="_test"):
        assert_is_test_database(DEV, DEV)


def test_rejects_when_equal_to_the_dev_database_even_if_named_test() -> None:
    with pytest.raises(RuntimeError, match="igual"):
        assert_is_test_database(TEST, TEST)
