"""Local metadata only. No dependency on Qt, torch or model files."""
from contextlib import closing, contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import uuid


def project_key(root):
    return os.path.normcase(os.path.abspath(root))


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class ProjectStore:
    """A short transaction per user action or job transition. Never hold locks during training."""

    def __init__(self, path):
        self.path = Path(path)
        self.session = uuid.uuid4().hex

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=0.15)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE IF NOT EXISTS projects(
                        id TEXT PRIMARY KEY, path TEXT NOT NULL, last_used TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS runs(
                        id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id),
                        batch TEXT NOT NULL, session TEXT NOT NULL, stage TEXT NOT NULL,
                        model TEXT NOT NULL, task TEXT NOT NULL, dataset TEXT NOT NULL,
                        parameters TEXT NOT NULL, queued TEXT NOT NULL, started TEXT, ended TEXT,
                        status TEXT NOT NULL, elapsed REAL, save_dir TEXT, exit_code INTEGER,
                        map50 REAL, map95 REAL, error TEXT);
                    CREATE INDEX IF NOT EXISTS runs_by_project ON runs(project_id, queued);
                    PRAGMA user_version = 1;
                    COMMIT;
                """)
            elif version != 1:
                raise sqlite3.DatabaseError(f"项目库版本 {version} 与当前程序不兼容")
            with db:
                yield db

    @staticmethod
    def _touch(db, root):
        db.execute("""INSERT INTO projects VALUES(?, ?, ?)
                      ON CONFLICT(id) DO UPDATE SET last_used=excluded.last_used, path=excluded.path""",
                   (project_key(root), os.path.abspath(root), timestamp()))

    def remember(self, root):
        with self._connection() as db:
            self._touch(db, root)

    def projects(self):
        with self._connection() as db:
            return [r[0] for r in db.execute(
                "SELECT path FROM projects ORDER BY last_used DESC, rowid DESC")]

    def enqueue(self, root, stage, runs):
        batch = uuid.uuid4().hex
        with self._connection() as db:
            self._touch(db, root)
            for run in runs:
                params = run["parameters"]
                db.execute("""INSERT INTO runs(id,project_id,batch,session,stage,model,task,dataset,
                              parameters,queued,status) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                           (run["id"], project_key(root), batch, self.session, stage, run["model"],
                            run["task"], params["dataset_root"], json.dumps(params, ensure_ascii=False),
                            timestamp(), "queued"))

    def started(self, run_id):
        with self._connection() as db:
            db.execute("UPDATE runs SET status='running', started=? WHERE id=? AND status='queued'",
                       (timestamp(), run_id))

    def finish(self, changes):
        """Commit the active result and any queue cancellations together."""
        ended = timestamp()
        with self._connection() as db:
            db.executemany("""UPDATE runs SET status=?, ended=?, elapsed=?, save_dir=?, exit_code=?,
                              map50=?, map95=?, error=? WHERE id=? AND status IN ('running','queued')""",
                           [(status, ended, run["elapsed"], run["save_dir"], code, run.get("map50"),
                             run.get("map95"), run.get("error", ""), run["id"])
                            for run, status, code in changes])

    def history(self, root, limit=200):
        with self._connection() as db:
            rows = db.execute("""SELECT * FROM runs WHERE project_id=?
                                 ORDER BY queued DESC, rowid DESC LIMIT ?""",
                              (project_key(root), limit))
            records = [dict(row) for row in rows]
        for record in records:
            if record["session"] != self.session and record["status"] in ("running", "queued"):
                # A second window may still be training. Never overwrite its status.
                record["status"] = "unconfirmed"
        return records
