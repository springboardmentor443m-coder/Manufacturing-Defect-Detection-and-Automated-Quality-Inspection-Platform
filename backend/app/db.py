import os, sqlite3, secrets, hashlib, hmac, json
from pathlib import Path
from contextlib import contextmanager
BASE=Path(os.getenv('VISION_DATA','data')).resolve()
BASE.mkdir(parents=True,exist_ok=True)
URL=os.getenv('DATABASE_URL','')
POSTGRES=URL.startswith(('postgresql://','postgres://')) or bool(os.getenv('PGHOST'))

@contextmanager
def db():
    if POSTGRES:
        import psycopg
        from psycopg.rows import dict_row
        conn=psycopg.connect(URL if URL else '',row_factory=dict_row)
    else:
        conn=sqlite3.connect(BASE/'visioninspect.sqlite3',timeout=20)
        conn.row_factory=sqlite3.Row
        conn.execute('PRAGMA foreign_keys=ON')
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
def run(conn, sql, args=()):
    return conn.execute(sql.replace('?', '%s') if POSTGRES else sql,args)

def hash_password(password):
    salt=secrets.token_hex(16)
    digest=hashlib.pbkdf2_hmac('sha256',password.encode(),bytes.fromhex(salt),310000).hex()
    return salt+':'+digest
def verify_password(password, stored):
    salt, expected=stored.split(':')
    actual=hashlib.pbkdf2_hmac('sha256',password.encode(),bytes.fromhex(salt),310000).hex()
    return hmac.compare_digest(actual,expected)
def init():
    with db() as conn:
        run(conn,"CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password TEXT NOT NULL, role TEXT NOT NULL)")
        run(conn,"CREATE TABLE IF NOT EXISTS inspections (id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id), filename TEXT NOT NULL, category TEXT NOT NULL, created_at TEXT NOT NULL, source TEXT NOT NULL, result TEXT NOT NULL, final_decision TEXT, review_note TEXT, reviewed_by TEXT REFERENCES users(id), reviewed_at TEXT)")
        image_type='BYTEA' if POSTGRES else 'BLOB'
        run(conn,f"CREATE TABLE IF NOT EXISTS inspection_images (inspection_id TEXT NOT NULL REFERENCES inspections(id) ON DELETE CASCADE, variant TEXT NOT NULL, data {image_type} NOT NULL, PRIMARY KEY (inspection_id,variant))")
        run(conn,"CREATE TABLE IF NOT EXISTS audit_events (id TEXT PRIMARY KEY, created_at TEXT NOT NULL, actor_id TEXT NOT NULL REFERENCES users(id), action TEXT NOT NULL, target_id TEXT NOT NULL, detail TEXT NOT NULL)")
        run(conn,"CREATE TABLE IF NOT EXISTS model_registry (category TEXT PRIMARY KEY, metadata TEXT NOT NULL, updated_at TEXT NOT NULL)")
        run(conn,"CREATE INDEX IF NOT EXISTS idx_inspections_user ON inspections(user_id,created_at)")
        run(conn,"CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_events(created_at)")
        email=os.getenv('SUPERVISOR_EMAIL','').strip().lower()
        pw=os.getenv('SUPERVISOR_PASSWORD','')
        if email and pw:
            if len(pw)<10: raise RuntimeError('SUPERVISOR_PASSWORD must contain at least 10 characters.')
            if not run(conn,'SELECT id FROM users WHERE email=?',(email,)).fetchone():
                run(conn,'INSERT INTO users (id,name,email,password,role) VALUES (?,?,?,?,?)',
                    (secrets.token_hex(16),'Factory Supervisor',email,hash_password(pw),'supervisor'))
        # Sync existing model sidecars, including models trained before the registry existed.
        for path in (BASE/'models').glob('*.json'):
            if not path.with_suffix('.joblib').exists(): continue
            try:
                metadata=json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(metadata,dict) or metadata.get('category')!=path.stem: continue
                run(conn,'INSERT INTO model_registry (category,metadata,updated_at) VALUES (?,?,?) ON CONFLICT(category) DO UPDATE SET metadata=excluded.metadata, updated_at=excluded.updated_at',
                    (path.stem,json.dumps(metadata),metadata.get('evaluated_at') or ''))
            except (OSError,ValueError,TypeError):
                continue
    if not POSTGRES:
        with db() as conn: conn.execute('PRAGMA journal_mode=WAL')
