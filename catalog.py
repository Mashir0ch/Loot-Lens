import os
from functools import lru_cache
import sqlite3
import io
from pathlib import Path
from PIL import Image
import numpy as np
from recognition import signature

DIRECTORY = Path(os.environ.get('LOCALAPPDATA', Path(__file__).parent)) / 'LootLens'
DIRECTORY.mkdir(parents=True, exist_ok=True)
db = sqlite3.connect(DIRECTORY / 'items.sqlite')
db.execute('PRAGMA foreign_keys=ON')
db.executescript("""
CREATE TABLE IF NOT EXISTS items(name TEXT PRIMARY KEY, cents INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS unpriced(name TEXT PRIMARY KEY REFERENCES items(name)
    ON DELETE CASCADE ON UPDATE CASCADE);
CREATE TABLE IF NOT EXISTS samples(image BLOB PRIMARY KEY, name TEXT REFERENCES items(name)
    ON DELETE CASCADE ON UPDATE CASCADE);
""")


def prices():
    return dict(db.execute('SELECT name,cents FROM items WHERE name NOT IN (SELECT name FROM unpriced) ORDER BY name'))


def samples():
    # Account for edits by this connection and other portable installations.
    revision = db.execute('PRAGMA data_version').fetchone()[0]
    return _samples(db.total_changes, revision)


@lru_cache(maxsize=1)
def _samples(changes, revision):
    result = []
    for blob, name in db.execute('SELECT image,name FROM samples'):
        try:
            with Image.open(io.BytesIO(blob)) as image:
                pixels = np.asarray(image.convert('RGB'))
                result.append((name, image.width/image.height, signature(pixels), pixels))
        except (OSError, ValueError, Image.DecompressionBombError):
            # Leave a damaged sample untouched. Other items can still be priced.
            continue
    return tuple(result)


def save(name, cents, image=None, previous=None):
    with db:
        if previous and name != previous:
            db.execute('UPDATE items SET name=? WHERE name=?', (name, previous))
        db.execute('INSERT INTO items VALUES (?,?) ON CONFLICT(name) DO UPDATE SET cents=excluded.cents',
                   (name, cents or 0))
        if cents is None:
            db.execute('INSERT OR IGNORE INTO unpriced VALUES (?)', (name,))
        else:
            db.execute('DELETE FROM unpriced WHERE name=?', (name,))
        images = image if isinstance(image,list) else [image] if image is not None else []
        for image in images:
            buffer = io.BytesIO()
            image = image.copy()
            image.thumbnail((220,220))
            image.save(buffer, 'PNG')
            db.execute('INSERT OR REPLACE INTO samples VALUES (?,?)', (buffer.getvalue(), name))


def remove(name, only_samples=False):
    with db:
        if only_samples:
            db.execute('DELETE FROM samples WHERE name=?', (name,))
        else:
            db.execute('DELETE FROM items WHERE name=?', (name,))


def saved_names():
    return [name for name, in db.execute('SELECT name FROM items ORDER BY name')]
