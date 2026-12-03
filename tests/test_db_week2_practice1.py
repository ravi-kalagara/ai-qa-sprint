import sqlite3

import pytest


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(
        """
        CREATE TABLE members (
            member_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE member_profile (
            member_id INTEGER PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            FOREIGN KEY (member_id) REFERENCES members(member_id)
        );
        CREATE TABLE providers (
            provider_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );
        CREATE TABLE claims (
            claim_id TEXT PRIMARY KEY,
            member_id INTEGER NOT NULL,
            provider_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (member_id) REFERENCES members(member_id),
            FOREIGN KEY (provider_id) REFERENCES providers(provider_id)
        );
        CREATE INDEX idx_claims_member ON claims(member_id);
        CREATE INDEX idx_claims_member_status ON claims(member_id, status);
        INSERT INTO members VALUES (1, 'Asha'), (2, 'Ben');
        INSERT INTO member_profile VALUES (1, 'asha@example.com');
        INSERT INTO providers VALUES (10, 'City Clinic'), (20, 'North Lab');
        INSERT INTO claims VALUES
            ('C123', 1, 10, 'approved'),
            ('C124', 1, 20, 'pending'),
            ('C125', 2, 10, 'denied');
        """
    )
    yield conn
    conn.close()


def test_one_member_has_many_claims(db):
    rows = db.execute(
        "SELECT claim_id FROM claims WHERE member_id = 1 ORDER BY claim_id"
    ).fetchall()
    assert [r[0] for r in rows] == ["C123", "C124"]


def test_one_to_one_profile_is_unique_per_member(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO member_profile VALUES (1, 'other@example.com')"
        )


def test_foreign_key_rejects_claim_for_unknown_member(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO claims VALUES ('C999', 99, 10, 'pending')"
        )


def test_composite_index_covers_member_plus_status_lookup(db):
    plan = db.execute(
        "EXPLAIN QUERY PLAN SELECT claim_id FROM claims "
        "WHERE member_id = 1 AND status = 'pending'"
    ).fetchall()
    assert any("idx_claims_member_status" in str(row) for row in plan)
    rows = db.execute(
        "SELECT claim_id FROM claims WHERE member_id = 1 AND status = 'pending'"
    ).fetchall()
    assert rows == [("C124",)]


def test_failed_transaction_rolls_back_atomically(db):
    before = db.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    try:
        with db:
            db.execute(
                "INSERT INTO claims VALUES ('C200', 1, 10, 'pending')"
            )
            db.execute(
                "INSERT INTO claims VALUES ('C201', 99, 10, 'pending')"
            )
    except sqlite3.IntegrityError:
        pass
    after = db.execute("SELECT COUNT(*) FROM claims").fetchone()[0]
    assert after == before == 3
    assert db.execute(
        "SELECT COUNT(*) FROM claims WHERE claim_id = 'C200'"
    ).fetchone()[0] == 0
