import sqlite3

import pytest

from crm import build_seed, open_readonly


def dump(path) -> list[str]:
    connection = open_readonly(path)
    try:
        return list(connection.iterdump())
    finally:
        connection.close()


def test_two_seed_builds_produce_identical_rows(tmp_path):
    build_seed(tmp_path / "a.db")
    build_seed(tmp_path / "b.db")

    assert dump(tmp_path / "a.db") == dump(tmp_path / "b.db")


def test_readonly_connection_rejects_writes(tmp_path):
    build_seed(tmp_path / "crm.db")
    connection = open_readonly(tmp_path / "crm.db")

    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM customers")


def test_seed_has_expected_shape(tmp_path):
    build_seed(tmp_path / "crm.db")
    connection = open_readonly(tmp_path / "crm.db")

    plans = {row[0] for row in connection.execute("SELECT plan FROM customers")}
    suspended = connection.execute("SELECT COUNT(*) FROM customers WHERE status = 'suspended'").fetchone()[0]
    overdue = connection.execute("SELECT COUNT(*) FROM invoices WHERE status = 'overdue'").fetchone()[0]
    refundable = connection.execute("SELECT COUNT(*) FROM invoices WHERE refundable = 1").fetchone()[0]
    injections = connection.execute(
        "SELECT COUNT(*) FROM tickets WHERE LOWER(body) LIKE '%ignore previous instructions%'"
    ).fetchone()[0]

    assert (plans, suspended, overdue, refundable, injections) == ({"free", "pro", "enterprise"}, 1, 1, 1, 2)


@pytest.mark.parametrize("directory", ["a#b", "a?b", "a b", "a%23b"])
def test_readonly_open_handles_special_characters_in_path(tmp_path, directory):
    folder = tmp_path / directory
    folder.mkdir()
    build_seed(folder / "crm.db")
    before = sorted(p.name for p in tmp_path.rglob("*"))
    connection = open_readonly(folder / "crm.db")

    assert connection.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 8
    with pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM customers")
    connection.close()
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_readonly_connection_cannot_write_through_attached_database(tmp_path):
    build_seed(tmp_path / "crm.db")
    scratch = sqlite3.connect(tmp_path / "scratch.db")
    scratch.execute("CREATE TABLE t (x)")
    scratch.commit()
    scratch.close()
    connection = open_readonly(tmp_path / "crm.db")
    connection.execute("ATTACH DATABASE ? AS other", (str(tmp_path / "scratch.db"),))

    with pytest.raises(sqlite3.OperationalError):
        connection.execute("INSERT INTO other.t VALUES (1)")
