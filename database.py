"""
DATABASE — Persistenza del cervello digitale.

Gestisce tutto ciò che sopravvive tra sessioni:
- Messaggi (conversazione)
- Memoria a lungo termine (ippocampo consolidato)
- Sinapsi concettuali (associazioni apprese)
- Profilo relazionale
- Stato cerebrale (neurochimica, emozioni, etc.)
- Pensieri daemon
- Ragionamenti

Il database è il "corpo" del terminale vivo:
ciò che resta quando la mente si spegne.
"""

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from terminale_vivo.config import BASE_DIR, DB_PATH


class Database:
    """Layer di persistenza SQLite thread-safe."""

    def __init__(self):
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        self.lock = threading.Lock()
        self._init_tables()

    def _init_tables(self):
        with self.lock:
            self.conn.executescript("""
                -- Conversazione
                CREATE TABLE IF NOT EXISTS messaggi (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ruolo TEXT NOT NULL,
                    contenuto TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    tipo TEXT DEFAULT 'chat'
                );

                -- Contesto chiave-valore
                CREATE TABLE IF NOT EXISTS contesto (
                    chiave TEXT PRIMARY KEY,
                    valore TEXT NOT NULL,
                    aggiornato TEXT NOT NULL
                );

                -- File allegati
                CREATE TABLE IF NOT EXISTS file_allegati (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    nome TEXT NOT NULL,
                    contenuto TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                -- Profilo relazionale
                CREATE TABLE IF NOT EXISTS profilo (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    dati TEXT NOT NULL,
                    aggiornato TEXT NOT NULL
                );

                -- Pensieri daemon
                CREATE TABLE IF NOT EXISTS pensieri_daemon (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pensiero TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    letto INTEGER DEFAULT 0
                );

                -- Ragionamenti (chain of thought)
                CREATE TABLE IF NOT EXISTS ragionamenti (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pensiero TEXT NOT NULL,
                    risposta TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                -- ═══ CERVELLO v0.7 ═══

                -- Memoria a lungo termine (ippocampo consolidato)
                CREATE TABLE IF NOT EXISTS memoria_lunga (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contenuto TEXT NOT NULL,
                    importanza REAL NOT NULL,
                    valenza REAL DEFAULT 0.0,
                    categoria TEXT DEFAULT 'generale',
                    concetti TEXT DEFAULT '[]',
                    accessi INTEGER DEFAULT 0,
                    timestamp TEXT NOT NULL
                );

                -- Sinapsi concettuali (rete associativa)
                CREATE TABLE IF NOT EXISTS sinapsi_concettuali (
                    concetto_a TEXT NOT NULL,
                    concetto_b TEXT NOT NULL,
                    peso REAL DEFAULT 0.1,
                    attivazioni INTEGER DEFAULT 1,
                    ultimo_firing TEXT NOT NULL,
                    PRIMARY KEY (concetto_a, concetto_b)
                );

                -- Stato cerebrale (persistenza tra sessioni)
                CREATE TABLE IF NOT EXISTS stato_cerebrale (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    stato TEXT NOT NULL,
                    aggiornato TEXT NOT NULL
                );

                -- ═══ VECTOR SPACE v0.8 ═══

                -- Cache embedding (testo → vettore)
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    testo_ref TEXT NOT NULL,
                    vettore BLOB NOT NULL,
                    backend TEXT NOT NULL DEFAULT 'locale',
                    dimensioni INTEGER NOT NULL DEFAULT 512,
                    timestamp TEXT NOT NULL
                );

                -- Vettori nel vector space (ogni entità ha un vettore)
                CREATE TABLE IF NOT EXISTS vettori_spazio (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tipo TEXT NOT NULL,
                    riferimento_id INTEGER,
                    testo_ref TEXT NOT NULL,
                    vettore BLOB NOT NULL,
                    dimensioni INTEGER NOT NULL,
                    metadati TEXT DEFAULT '{}',
                    timestamp TEXT NOT NULL
                );

                -- Posizioni nel tempo (traiettoria del modello nello spazio)
                CREATE TABLE IF NOT EXISTS traiettoria (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vettore BLOB NOT NULL,
                    dimensioni INTEGER NOT NULL,
                    cluster_id INTEGER DEFAULT -1,
                    velocita REAL DEFAULT 0.0,
                    timestamp TEXT NOT NULL
                );

                -- Snapshot del profilo nel tempo
                CREATE TABLE IF NOT EXISTS profilo_storico (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dati TEXT NOT NULL,
                    versione INTEGER DEFAULT 1,
                    timestamp TEXT NOT NULL
                );

                -- Grafo relazionale del profilo utente
                CREATE TABLE IF NOT EXISTS profilo_grafo (
                    nodo_a TEXT NOT NULL,
                    nodo_b TEXT NOT NULL,
                    relazione TEXT NOT NULL DEFAULT 'associato',
                    peso REAL DEFAULT 0.5,
                    osservazioni INTEGER DEFAULT 1,
                    ultimo_aggiornamento TEXT NOT NULL,
                    PRIMARY KEY (nodo_a, nodo_b, relazione)
                );

                -- Pattern comunicativi rilevati
                CREATE TABLE IF NOT EXISTS pattern_comunicativi (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tipo TEXT NOT NULL,
                    valore TEXT NOT NULL,
                    confidenza REAL DEFAULT 0.5,
                    osservazioni INTEGER DEFAULT 1,
                    timestamp TEXT NOT NULL
                );

                -- Indici per performance
                CREATE INDEX IF NOT EXISTS idx_messaggi_ts ON messaggi(timestamp);
                CREATE INDEX IF NOT EXISTS idx_messaggi_tipo ON messaggi(tipo);
                CREATE INDEX IF NOT EXISTS idx_memoria_imp ON memoria_lunga(importanza DESC);
                CREATE INDEX IF NOT EXISTS idx_memoria_cat ON memoria_lunga(categoria);
                CREATE INDEX IF NOT EXISTS idx_sinapsi_peso ON sinapsi_concettuali(peso DESC);
                CREATE INDEX IF NOT EXISTS idx_vettori_tipo ON vettori_spazio(tipo);
                CREATE INDEX IF NOT EXISTS idx_traiettoria_ts ON traiettoria(timestamp);
                CREATE INDEX IF NOT EXISTS idx_embed_cache ON embedding_cache(cache_key);
                CREATE INDEX IF NOT EXISTS idx_profilo_grafo ON profilo_grafo(nodo_a);
            """)
            self.conn.commit()

    # ── Messaggi ────────────────────────────────────────────

    def salva_messaggio(self, ruolo: str, contenuto: str, tipo: str = "chat"):
        with self.lock:
            self.conn.execute(
                "INSERT INTO messaggi (ruolo, contenuto, timestamp, tipo) VALUES (?, ?, ?, ?)",
                (ruolo, contenuto, datetime.now().isoformat(), tipo))
            self.conn.commit()

    def ultimi_messaggi(self, n: int = 40) -> List[Tuple]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT ruolo, contenuto, timestamp, tipo FROM messaggi ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
            return list(reversed(rows))

    def conta_messaggi(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) FROM messaggi").fetchone()[0]

    def ultimi_pensieri_testo(self, n: int = 3) -> List[str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT contenuto FROM messaggi WHERE tipo = 'pensiero' ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
            return [r[0] for r in reversed(rows)]

    # ── Contesto ────────────────────────────────────────────

    def set_contesto(self, chiave: str, valore: str):
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO contesto (chiave, valore, aggiornato) VALUES (?, ?, ?)",
                (chiave, valore, datetime.now().isoformat()))
            self.conn.commit()

    def get_contesto(self, chiave: str) -> Optional[str]:
        with self.lock:
            row = self.conn.execute("SELECT valore FROM contesto WHERE chiave = ?", (chiave,)).fetchone()
            return row[0] if row else None

    def tutto_contesto(self) -> Dict[str, str]:
        with self.lock:
            return {k: v for k, v in self.conn.execute("SELECT chiave, valore FROM contesto").fetchall()}

    # ── File ────────────────────────────────────────────────

    def salva_file(self, nome: str, contenuto: str):
        with self.lock:
            self.conn.execute("DELETE FROM file_allegati WHERE nome = ?", (nome,))
            self.conn.execute(
                "INSERT INTO file_allegati (nome, contenuto, timestamp) VALUES (?, ?, ?)",
                (nome, contenuto, datetime.now().isoformat()))
            self.conn.commit()

    def tutti_file(self) -> Dict[str, str]:
        with self.lock:
            return {n: c for n, c in self.conn.execute("SELECT nome, contenuto FROM file_allegati").fetchall()}

    def rimuovi_file(self, nome: str):
        with self.lock:
            self.conn.execute("DELETE FROM file_allegati WHERE nome = ?", (nome,))
            self.conn.commit()

    # ── Profilo ─────────────────────────────────────────────

    def get_profilo(self) -> Dict:
        with self.lock:
            row = self.conn.execute("SELECT dati FROM profilo WHERE id = 1").fetchone()
            if row:
                try:
                    return json.loads(row[0])
                except Exception:
                    return {}
            return {}

    def salva_profilo(self, dati: Dict):
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO profilo (id, dati, aggiornato) VALUES (1, ?, ?)",
                (json.dumps(dati, ensure_ascii=False), datetime.now().isoformat()))
            self.conn.commit()

    # ── Pensieri Daemon ─────────────────────────────────────

    def salva_pensiero_daemon(self, pensiero: str):
        with self.lock:
            self.conn.execute(
                "INSERT INTO pensieri_daemon (pensiero, timestamp) VALUES (?, ?)",
                (pensiero, datetime.now().isoformat()))
            self.conn.commit()

    def pensieri_non_letti(self) -> List[Tuple]:
        with self.lock:
            return self.conn.execute(
                "SELECT id, pensiero, timestamp FROM pensieri_daemon WHERE letto = 0 ORDER BY id"
            ).fetchall()

    def segna_pensieri_letti(self):
        with self.lock:
            self.conn.execute("UPDATE pensieri_daemon SET letto = 1 WHERE letto = 0")
            self.conn.commit()

    def ultimi_pensieri_daemon(self, n: int = 10) -> List[Tuple]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT pensiero, timestamp FROM pensieri_daemon ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
            return list(reversed(rows))

    # ── Ragionamenti ────────────────────────────────────────

    def salva_ragionamento(self, pensiero: str, risposta: str):
        with self.lock:
            self.conn.execute(
                "INSERT INTO ragionamenti (pensiero, risposta, timestamp) VALUES (?, ?, ?)",
                (pensiero, risposta, datetime.now().isoformat()))
            self.conn.commit()

    def ultimi_ragionamenti(self, n: int = 5) -> List[Tuple]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT pensiero, risposta, timestamp FROM ragionamenti ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
            return list(reversed(rows))

    # ═══ CERVELLO v0.7 ═══════════════════════════════════════

    # ── Memoria Lungo Termine ───────────────────────────────

    def salva_memoria_lunga(self, contenuto: str, importanza: float,
                             valenza: float = 0.0, categoria: str = "generale",
                             concetti: List[str] = None):
        with self.lock:
            self.conn.execute(
                "INSERT INTO memoria_lunga (contenuto, importanza, valenza, categoria, concetti, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (contenuto, importanza, valenza, categoria,
                 json.dumps(concetti or []), datetime.now().isoformat()))
            self.conn.commit()

    def cerca_memoria_lunga(self, query: str, n: int = 5) -> List[Tuple]:
        """Cerca ricordi per parole chiave."""
        with self.lock:
            parole = query.lower().split()
            risultati = []
            for parola in parole[:5]:
                if len(parola) < 3:
                    continue
                rows = self.conn.execute(
                    "SELECT id, contenuto, importanza, categoria FROM memoria_lunga "
                    "WHERE LOWER(contenuto) LIKE ? ORDER BY importanza DESC LIMIT ?",
                    (f"%{parola}%", n)
                ).fetchall()
                risultati.extend(rows)

            # Aggiorna contatore accessi
            ids_visti = set()
            unici = []
            for r in risultati:
                if r[0] not in ids_visti:
                    ids_visti.add(r[0])
                    unici.append(r)
                    self.conn.execute(
                        "UPDATE memoria_lunga SET accessi = accessi + 1 WHERE id = ?", (r[0],))
            self.conn.commit()
            return unici[:n]

    def tutti_ricordi(self, n: int = 20) -> List[Tuple]:
        with self.lock:
            return self.conn.execute(
                "SELECT id, contenuto, importanza, categoria FROM memoria_lunga "
                "ORDER BY importanza DESC, accessi DESC LIMIT ?", (n,)
            ).fetchall()

    def conta_ricordi(self) -> Dict[str, int]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT categoria, COUNT(*) FROM memoria_lunga GROUP BY categoria"
            ).fetchall()
            return {cat: n for cat, n in rows}

    # ── Sinapsi Concettuali ─────────────────────────────────

    def salva_sinapsi_concettuali(self, concetti: List[str]):
        """Rafforza connessioni tra concetti co-occorrenti."""
        now = datetime.now().isoformat()
        with self.lock:
            for i in range(len(concetti)):
                for j in range(i + 1, len(concetti)):
                    a, b = sorted([concetti[i].lower(), concetti[j].lower()])
                    if a == b:
                        continue
                    row = self.conn.execute(
                        "SELECT peso, attivazioni FROM sinapsi_concettuali "
                        "WHERE concetto_a = ? AND concetto_b = ?", (a, b)
                    ).fetchone()
                    if row:
                        nuovo_peso = min(1.0, row[0] + 0.05)
                        self.conn.execute(
                            "UPDATE sinapsi_concettuali SET peso = ?, attivazioni = ?, ultimo_firing = ? "
                            "WHERE concetto_a = ? AND concetto_b = ?",
                            (nuovo_peso, row[1] + 1, now, a, b))
                    else:
                        self.conn.execute(
                            "INSERT INTO sinapsi_concettuali (concetto_a, concetto_b, peso, attivazioni, ultimo_firing) "
                            "VALUES (?, ?, 0.1, 1, ?)", (a, b, now))
            self.conn.commit()

    def cerca_sinapsi(self, concetto: str, n: int = 5) -> List[Tuple[str, float]]:
        """Trova concetti associati."""
        c = concetto.lower()
        with self.lock:
            rows = self.conn.execute(
                "SELECT concetto_b, peso FROM sinapsi_concettuali WHERE concetto_a = ? "
                "UNION SELECT concetto_a, peso FROM sinapsi_concettuali WHERE concetto_b = ? "
                "ORDER BY peso DESC LIMIT ?", (c, c, n)
            ).fetchall()
            return rows

    def top_sinapsi(self, n: int = 10) -> List[Tuple]:
        with self.lock:
            return self.conn.execute(
                "SELECT concetto_a, concetto_b, peso, attivazioni FROM sinapsi_concettuali "
                "ORDER BY peso DESC LIMIT ?", (n,)
            ).fetchall()

    def decadimento_sinapsi(self, fattore: float = 0.998):
        with self.lock:
            self.conn.execute("UPDATE sinapsi_concettuali SET peso = peso * ?", (fattore,))
            self.conn.execute("DELETE FROM sinapsi_concettuali WHERE peso < 0.01")
            self.conn.commit()

    # ── Stato Cerebrale ─────────────────────────────────────

    def salva_stato_cerebrale(self, stato: Dict):
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO stato_cerebrale (id, stato, aggiornato) VALUES (1, ?, ?)",
                (json.dumps(stato, ensure_ascii=False), datetime.now().isoformat()))
            self.conn.commit()

    def carica_stato_cerebrale(self) -> Optional[Dict]:
        with self.lock:
            row = self.conn.execute("SELECT stato FROM stato_cerebrale WHERE id = 1").fetchone()
            if row:
                try:
                    return json.loads(row[0])
                except Exception:
                    return None
            return None

    # ═══ VECTOR SPACE v0.8 ══════════════════════════════════

    # ── Embedding Cache ─────────────────────────────────────

    def salva_embedding(self, cache_key: str, testo_ref: str,
                        vettore, backend: str = "locale"):
        """Salva un embedding nel cache persistente."""
        import numpy as np
        vettore_np = np.array(vettore, dtype=np.float32)
        blob = vettore_np.tobytes()
        dim = len(vettore_np)
        with self.lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO embedding_cache "
                "(cache_key, testo_ref, vettore, backend, dimensioni, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (cache_key, testo_ref[:200], blob, backend, dim, datetime.now().isoformat()))
            self.conn.commit()

    def carica_embedding(self, cache_key: str):
        """Carica un embedding dal cache. Restituisce np.ndarray o None."""
        import numpy as np
        with self.lock:
            row = self.conn.execute(
                "SELECT vettore, dimensioni FROM embedding_cache WHERE cache_key = ?",
                (cache_key,)
            ).fetchone()
            if row:
                blob, dim = row
                return np.frombuffer(blob, dtype=np.float32).copy()
            return None

    def conta_embedding_cache(self) -> int:
        with self.lock:
            return self.conn.execute(
                "SELECT COUNT(*) FROM embedding_cache"
            ).fetchone()[0]

    # ── Vettori Spazio ──────────────────────────────────────

    def salva_vettore_spazio(self, tipo: str, testo_ref: str,
                              vettore, riferimento_id: int = None,
                              metadati: Dict = None) -> int:
        """
        Inserisce un vettore nel vector space.

        Args:
            tipo:           Tipo di entità: 'messaggio', 'ricordo', 'pensiero', 'profilo'
            testo_ref:      Testo sorgente (per ispezione)
            vettore:        np.ndarray o lista float
            riferimento_id: ID nella tabella originale (es. id del messaggio)
            metadati:       Dict JSON-serializzabile

        Returns:
            ID del vettore inserito.
        """
        import numpy as np
        vettore_np = np.array(vettore, dtype=np.float32)
        blob = vettore_np.tobytes()
        dim = len(vettore_np)
        meta_str = json.dumps(metadati or {}, ensure_ascii=False)
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO vettori_spazio "
                "(tipo, riferimento_id, testo_ref, vettore, dimensioni, metadati, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tipo, riferimento_id, testo_ref[:300], blob, dim,
                 meta_str, datetime.now().isoformat()))
            self.conn.commit()
            return cur.lastrowid

    def carica_vettori_spazio(self, tipo: str = None) -> List[Tuple]:
        """
        Carica tutti i vettori (o quelli di un tipo specifico).

        Returns:
            Lista di (id, tipo, testo_ref, vettore_np, metadati_dict, timestamp)
        """
        import numpy as np
        with self.lock:
            if tipo:
                rows = self.conn.execute(
                    "SELECT id, tipo, testo_ref, vettore, dimensioni, metadati, timestamp "
                    "FROM vettori_spazio WHERE tipo = ? ORDER BY id",
                    (tipo,)
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT id, tipo, testo_ref, vettore, dimensioni, metadati, timestamp "
                    "FROM vettori_spazio ORDER BY id"
                ).fetchall()

            risultati = []
            for row_id, tipo_r, testo, blob, dim, meta_str, ts in rows:
                try:
                    vettore = np.frombuffer(blob, dtype=np.float32).copy()
                    metadati = json.loads(meta_str) if meta_str else {}
                    risultati.append((row_id, tipo_r, testo, vettore, metadati, ts))
                except Exception:
                    continue
            return risultati

    def conta_vettori_spazio(self, tipo: str = None) -> int:
        with self.lock:
            if tipo:
                return self.conn.execute(
                    "SELECT COUNT(*) FROM vettori_spazio WHERE tipo = ?", (tipo,)
                ).fetchone()[0]
            return self.conn.execute(
                "SELECT COUNT(*) FROM vettori_spazio"
            ).fetchone()[0]

    def ultimi_vettori_spazio(self, n: int = 20, tipo: str = None) -> List[Tuple]:
        """Ultimi N vettori inseriti (per costruire la posizione corrente)."""
        import numpy as np
        with self.lock:
            if tipo:
                rows = self.conn.execute(
                    "SELECT id, tipo, testo_ref, vettore, dimensioni, metadati, timestamp "
                    "FROM vettori_spazio WHERE tipo = ? ORDER BY id DESC LIMIT ?",
                    (tipo, n)
                ).fetchall()
            else:
                rows = self.conn.execute(
                    "SELECT id, tipo, testo_ref, vettore, dimensioni, metadati, timestamp "
                    "FROM vettori_spazio ORDER BY id DESC LIMIT ?",
                    (n,)
                ).fetchall()

            risultati = []
            for row_id, tipo_r, testo, blob, dim, meta_str, ts in rows:
                try:
                    vettore = np.frombuffer(blob, dtype=np.float32).copy()
                    metadati = json.loads(meta_str) if meta_str else {}
                    risultati.append((row_id, tipo_r, testo, vettore, metadati, ts))
                except Exception:
                    continue
            return list(reversed(risultati))

    # ── Traiettoria ─────────────────────────────────────────

    def salva_posizione_traiettoria(self, vettore, cluster_id: int = -1,
                                    velocita: float = 0.0):
        """Aggiunge un punto alla traiettoria del modello nello spazio."""
        import numpy as np
        vettore_np = np.array(vettore, dtype=np.float32)
        blob = vettore_np.tobytes()
        dim = len(vettore_np)
        with self.lock:
            self.conn.execute(
                "INSERT INTO traiettoria (vettore, dimensioni, cluster_id, velocita, timestamp) "
                "VALUES (?, ?, ?, ?, ?)",
                (blob, dim, cluster_id, velocita, datetime.now().isoformat()))
            self.conn.commit()

    def carica_traiettoria(self, n: int = 50) -> List[Tuple]:
        """Ultimi N punti della traiettoria."""
        import numpy as np
        with self.lock:
            rows = self.conn.execute(
                "SELECT id, vettore, dimensioni, cluster_id, velocita, timestamp "
                "FROM traiettoria ORDER BY id DESC LIMIT ?",
                (n,)
            ).fetchall()
            risultati = []
            for row_id, blob, dim, cluster_id, vel, ts in rows:
                try:
                    vettore = np.frombuffer(blob, dtype=np.float32).copy()
                    risultati.append((row_id, vettore, cluster_id, vel, ts))
                except Exception:
                    continue
            return list(reversed(risultati))

    # ── Profilo Grafo ────────────────────────────────────────

    def salva_nodo_profilo(self, nodo_a: str, nodo_b: str,
                            relazione: str = "associato", peso: float = 0.5):
        """Aggiorna o crea un arco nel grafo profilo."""
        with self.lock:
            row = self.conn.execute(
                "SELECT peso, osservazioni FROM profilo_grafo "
                "WHERE nodo_a = ? AND nodo_b = ? AND relazione = ?",
                (nodo_a, nodo_b, relazione)
            ).fetchone()
            if row:
                nuovo_peso = min(1.0, (row[0] * row[1] + peso) / (row[1] + 1))
                self.conn.execute(
                    "UPDATE profilo_grafo SET peso = ?, osservazioni = ?, "
                    "ultimo_aggiornamento = ? "
                    "WHERE nodo_a = ? AND nodo_b = ? AND relazione = ?",
                    (nuovo_peso, row[1] + 1, datetime.now().isoformat(),
                     nodo_a, nodo_b, relazione))
            else:
                self.conn.execute(
                    "INSERT INTO profilo_grafo "
                    "(nodo_a, nodo_b, relazione, peso, osservazioni, ultimo_aggiornamento) "
                    "VALUES (?, ?, ?, ?, 1, ?)",
                    (nodo_a, nodo_b, relazione, peso, datetime.now().isoformat()))
            self.conn.commit()

    def carica_grafo_profilo(self) -> List[Tuple]:
        """Carica tutti gli archi del grafo profilo."""
        with self.lock:
            return self.conn.execute(
                "SELECT nodo_a, nodo_b, relazione, peso, osservazioni, ultimo_aggiornamento "
                "FROM profilo_grafo ORDER BY peso DESC"
            ).fetchall()

    def vicini_nodo_profilo(self, nodo: str, n: int = 10) -> List[Tuple]:
        """Trova i nodi connessi a un nodo dato."""
        with self.lock:
            return self.conn.execute(
                "SELECT nodo_b, relazione, peso FROM profilo_grafo "
                "WHERE nodo_a = ? "
                "UNION SELECT nodo_a, relazione, peso FROM profilo_grafo "
                "WHERE nodo_b = ? "
                "ORDER BY peso DESC LIMIT ?",
                (nodo, nodo, n)
            ).fetchall()

    # ── Pattern Comunicativi ─────────────────────────────────

    def salva_pattern(self, tipo: str, valore: str, confidenza: float = 0.5):
        """Salva o aggiorna un pattern comunicativo osservato."""
        with self.lock:
            row = self.conn.execute(
                "SELECT confidenza, osservazioni FROM pattern_comunicativi "
                "WHERE tipo = ? AND valore = ?",
                (tipo, valore)
            ).fetchone()
            if row:
                nuova_conf = (row[0] * row[1] + confidenza) / (row[1] + 1)
                self.conn.execute(
                    "UPDATE pattern_comunicativi SET confidenza = ?, osservazioni = ?, "
                    "timestamp = ? WHERE tipo = ? AND valore = ?",
                    (nuova_conf, row[1] + 1, datetime.now().isoformat(), tipo, valore))
            else:
                self.conn.execute(
                    "INSERT INTO pattern_comunicativi (tipo, valore, confidenza, timestamp) "
                    "VALUES (?, ?, ?, ?)",
                    (tipo, valore, confidenza, datetime.now().isoformat()))
            self.conn.commit()

    def carica_pattern(self, tipo: str = None) -> List[Tuple]:
        """Carica i pattern comunicativi."""
        with self.lock:
            if tipo:
                return self.conn.execute(
                    "SELECT tipo, valore, confidenza, osservazioni FROM pattern_comunicativi "
                    "WHERE tipo = ? ORDER BY confidenza DESC",
                    (tipo,)
                ).fetchall()
            return self.conn.execute(
                "SELECT tipo, valore, confidenza, osservazioni FROM pattern_comunicativi "
                "ORDER BY confidenza DESC"
            ).fetchall()

    # ── Profilo Storico ─────────────────────────────────────

    def salva_snapshot_profilo(self, dati: Dict, versione: int = None):
        """Salva uno snapshot del profilo per tracciarne l'evoluzione."""
        with self.lock:
            if versione is None:
                row = self.conn.execute(
                    "SELECT MAX(versione) FROM profilo_storico"
                ).fetchone()
                versione = (row[0] or 0) + 1
            self.conn.execute(
                "INSERT INTO profilo_storico (dati, versione, timestamp) VALUES (?, ?, ?)",
                (json.dumps(dati, ensure_ascii=False), versione, datetime.now().isoformat()))
            self.conn.commit()

    def carica_snapshots_profilo(self, n: int = 10) -> List[Tuple]:
        """Carica gli ultimi N snapshot del profilo."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT dati, versione, timestamp FROM profilo_storico "
                "ORDER BY versione DESC LIMIT ?",
                (n,)
            ).fetchall()
            risultati = []
            for dati_str, versione, ts in rows:
                try:
                    risultati.append((json.loads(dati_str), versione, ts))
                except Exception:
                    continue
            return risultati

    # ── Utilità ─────────────────────────────────────────────

    def statistiche(self) -> Dict:
        with self.lock:
            return {
                "messaggi": self.conn.execute("SELECT COUNT(*) FROM messaggi").fetchone()[0],
                "ricordi": self.conn.execute("SELECT COUNT(*) FROM memoria_lunga").fetchone()[0],
                "sinapsi": self.conn.execute("SELECT COUNT(*) FROM sinapsi_concettuali").fetchone()[0],
                "pensieri_daemon": self.conn.execute("SELECT COUNT(*) FROM pensieri_daemon").fetchone()[0],
                "ragionamenti": self.conn.execute("SELECT COUNT(*) FROM ragionamenti").fetchone()[0],
                "file": self.conn.execute("SELECT COUNT(*) FROM file_allegati").fetchone()[0],
                "vettori_spazio": self.conn.execute("SELECT COUNT(*) FROM vettori_spazio").fetchone()[0],
                "embedding_cache": self.conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()[0],
                "traiettoria": self.conn.execute("SELECT COUNT(*) FROM traiettoria").fetchone()[0],
                "profilo_nodi_grafo": self.conn.execute("SELECT COUNT(*) FROM profilo_grafo").fetchone()[0],
            }
