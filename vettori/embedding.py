"""
VETTORI/EMBEDDING — Motore di conversione testo → vettore.

Il fondamento del vector space: ogni testo deve diventare un punto
nello spazio. La qualità degli embedding determina la qualità di tutto
il sistema di memoria e recupero semantico.

Due backend intercambiabili:
═══════════════════════════

1. BACKEND API (Mistral 'mistral-embed')
   - 1024 dimensioni, alta qualità semantica
   - Richiede MISTRAL_API_KEY
   - Latenza ~100-300ms per batch
   - Costo: ~€0.10 per milione di token

2. BACKEND LOCALE (n-grammi di caratteri + proiezione casuale)
   - 512 dimensioni, qualità media ma funzionale
   - Zero dipendenze oltre numpy
   - Latenza <1ms (pura CPU)
   - Funziona offline e senza API key
   - Cattura somiglianza a livello carattere/subword

Il sistema sceglie automaticamente:
- Se provider supporta embedding → usa API
- Altrimenti → usa backend locale

Entrambi i backend producono vettori normalizzati L2 (norma = 1.0).
Questo garantisce che la cosine similarity sia equivalente al prodotto scalare,
semplificando e velocizzando tutte le operazioni sull'indice.

Caching:
Il motore memorizza gli embedding nel DB SQLite per evitare di
ricalcolarli ogni volta. Il cache key è sha256(testo + backend_name).
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

DIM_API = 1024           # Dimensioni embedding Mistral
DIM_LOCALE = 512         # Dimensioni embedding locale
NGRAM_SIZE = 3           # Dimensione n-grammi di caratteri
CACHE_MAX_SIZE = 10000   # Max entry nel cache in memoria

# Stopword italiane e inglesi da ignorare negli n-grammi
# (migliorano la qualità del segnale semantico)
STOPWORDS_IT = frozenset({
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una",
    "di", "a", "da", "in", "con", "su", "per", "tra", "fra",
    "e", "o", "ma", "se", "che", "non", "ho", "hai", "ha",
    "mi", "ti", "si", "ci", "vi", "li", "ne", "è", "ai",
    "del", "dello", "della", "dei", "degli", "delle",
    "al", "allo", "alla", "ai", "agli", "alle",
    "dal", "dallo", "dalla", "dai", "dagli", "dalle",
    "nel", "nello", "nella", "nei", "negli", "nelle",
    "sul", "sullo", "sulla", "sui", "sugli", "sulle",
    "col", "coi", "più", "mio", "tuo", "suo", "poi", "già",
})

STOPWORDS_EN = frozenset({
    "the", "a", "an", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "is", "are", "was", "were", "be",
    "it", "its", "this", "that", "with", "from", "by", "as",
    "i", "you", "he", "she", "we", "they", "my", "your",
    "do", "did", "have", "has", "had", "not", "so", "if",
})

STOPWORDS = STOPWORDS_IT | STOPWORDS_EN


# ══════════════════════════════════════════════════════════════════
# BACKEND LOCALE — n-grammi + proiezione casuale
# ══════════════════════════════════════════════════════════════════

class _BackendLocale:
    """
    Embedding via proiezione casuale di n-grammi di caratteri.

    Algoritmo:
    1. Tokenizza il testo in parole, rimuovi stopword
    2. Genera tutti i carattere-trigrammi da ogni parola
    3. Per ogni n-gramma: hash MD5 → indice + segno nella proiezione
    4. Accumula i contributi: vettore[indice] += segno * peso_parola
    5. Normalizza L2

    Vantaggi:
    - Funziona per qualsiasi lingua (lavora sui caratteri)
    - Robusto a variazioni morfologiche (parl-are, parl-ando, parl-ato
      condividono i trigrammi 'par', 'arl', 'rla', 'lan', 'and', 'ndo')
    - Deterministico: stesso testo → stesso vettore sempre
    - Veloce: <1ms per testo su CPU normale

    Limiti:
    - Non cattura semantica profonda (sinonimo ≠ parola simile)
    - Sensibile a errori ortografici
    - Dimensionalità più bassa (512 vs 1024)

    Questo è sufficiente per il vector space locale mentre si
    aspetta la API key.
    """

    def __init__(self, dim: int = DIM_LOCALE):
        self.dim = dim
        # Cache in memoria per questo processo
        self._cache: Dict[str, np.ndarray] = {}

    def embed(self, testo: str) -> np.ndarray:
        """
        Genera un vettore per il testo dato.

        Returns:
            np.ndarray di shape (dim,), normalizzato L2.
            Se il testo è vuoto, restituisce vettore zero.
        """
        if not testo or not testo.strip():
            return np.zeros(self.dim, dtype=np.float32)

        # Cache hit
        cache_key = hashlib.md5(testo.encode("utf-8", errors="replace")).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        vettore = self._calcola(testo)

        # Aggiorna cache (con limite dimensione)
        if len(self._cache) >= CACHE_MAX_SIZE:
            # Rimuovi una entry casuale (semplice eviction)
            chiave_da_rimuovere = next(iter(self._cache))
            del self._cache[chiave_da_rimuovere]
        self._cache[cache_key] = vettore

        return vettore

    def embed_batch(self, testi: List[str]) -> List[np.ndarray]:
        """Embedding di una lista di testi."""
        return [self.embed(t) for t in testi]

    def _calcola(self, testo: str) -> np.ndarray:
        """Calcola il vettore senza cache."""
        vettore = np.zeros(self.dim, dtype=np.float32)

        # Preprocessing: lowercase, rimuovi punteggiatura
        testo_pulito = self._pulisci(testo)
        parole = testo_pulito.split()

        if not parole:
            return vettore

        # Peso IDF approssimato: parole rare pesano di più
        # Usiamo la lunghezza come proxy: parole più lunghe tendono ad essere più specifiche
        pesi_parole = {}
        for parola in parole:
            if parola in STOPWORDS:
                pesi_parole[parola] = 0.1  # stopword pesano poco
            else:
                # Parole più lunghe = più specifiche = peso maggiore
                lunghezza = len(parola)
                pesi_parole[parola] = math.log(1 + lunghezza) / math.log(20)

        # Genera n-grammi e proietta
        for parola in parole:
            peso = pesi_parole.get(parola, 0.5)
            if peso < 0.05:
                continue

            # N-grammi di caratteri
            ngrams = self._ngrams_parola(parola)

            # Aggiungi anche la parola intera come feature
            ngrams.append(f"__word__{parola}")

            for ngram in ngrams:
                # Hash deterministico
                h = int(hashlib.sha256(ngram.encode("utf-8")).hexdigest(), 16)

                # Indice nella proiezione
                idx = h % self.dim

                # Segno (+ o -) basato su hash diverso
                segno = 1.0 if (h >> 128) % 2 == 0 else -1.0

                # Peso ridotto per n-grammi singoli
                peso_ng = peso * (1.0 if ngram.startswith("__word__") else 0.3)

                vettore[idx] += segno * peso_ng

        # Normalizza L2
        norma = np.linalg.norm(vettore)
        if norma > 1e-8:
            vettore = vettore / norma

        return vettore.astype(np.float32)

    def _pulisci(self, testo: str) -> str:
        """Pulisce il testo per l'embedding."""
        import re
        testo = testo.lower()
        # Rimuovi URL
        testo = re.sub(r'https?://\S+', ' url ', testo)
        # Rimuovi punteggiatura (ma mantieni trattini intraword)
        testo = re.sub(r'[^\w\s\-àèéìòùáéíóú]', ' ', testo)
        # Normalizza spazi
        testo = re.sub(r'\s+', ' ', testo).strip()
        return testo

    def _ngrams_parola(self, parola: str) -> List[str]:
        """Genera n-grammi di caratteri da una parola."""
        if len(parola) < NGRAM_SIZE:
            return [parola] if parola else []

        ngrams = []
        # Aggiungi marker di inizio e fine parola
        testo_marcato = f"<{parola}>"

        for i in range(len(testo_marcato) - NGRAM_SIZE + 1):
            ngrams.append(testo_marcato[i:i + NGRAM_SIZE])

        return ngrams

    def similarita(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Cosine similarity tra due vettori normalizzati."""
        return float(np.dot(v1, v2))


# ══════════════════════════════════════════════════════════════════
# MOTORE DI EMBEDDING — orchestratore
# ══════════════════════════════════════════════════════════════════

class EmbeddingEngine:
    """
    Motore centrale di embedding per il vector space.

    Gestisce la scelta del backend, il caching persistente su DB,
    e l'interfaccia uniforme verso il resto del sistema.

    Il motore NON sa niente di memoria, profilo, o cognizione.
    Sa solo: testo → vettore.

    Uso:
        engine = EmbeddingEngine(db=db, provider=mistral_provider)
        vettore = engine.embed("ciao mondo")          # np.ndarray
        vettori = engine.embed_batch(["a", "b", "c"]) # List[np.ndarray]
        sim = engine.similarita("gatto", "felino")    # float
    """

    def __init__(self, db=None, provider=None):
        """
        Args:
            db:       Istanza Database per il caching persistente.
                      Se None, cache solo in memoria.
            provider: Provider LLM. Se supporta embedding, lo usa.
                      Se None o non supporta embedding, usa backend locale.
        """
        self._db = db
        self._provider = provider
        self._backend_locale = _BackendLocale()
        self._usa_api = self._controlla_api()
        self._dim = DIM_API if self._usa_api else DIM_LOCALE
        self._cache_db: Dict[str, np.ndarray] = {}  # cache in memoria dal DB

    def _controlla_api(self) -> bool:
        """Determina se il provider supporta embedding API."""
        if self._provider is None:
            return False
        try:
            cap = self._provider.capacita
            return cap.embedding
        except Exception:
            return False

    @property
    def dimensioni(self) -> int:
        """Numero di dimensioni dei vettori prodotti."""
        return self._dim

    @property
    def backend(self) -> str:
        """Nome del backend attivo: 'api' o 'locale'."""
        return "api" if self._usa_api else "locale"

    # ── Embedding singolo ────────────────────────────────────

    def embed(self, testo: str) -> np.ndarray:
        """
        Genera l'embedding per un singolo testo.

        Prima controlla il cache (memoria → DB → calcola).

        Args:
            testo: Stringa di qualsiasi lunghezza e lingua.

        Returns:
            np.ndarray di shape (dimensioni,), normalizzato L2.
        """
        if not testo or not testo.strip():
            return np.zeros(self._dim, dtype=np.float32)

        cache_key = self._cache_key(testo)

        # 1. Cache in memoria
        if cache_key in self._cache_db:
            return self._cache_db[cache_key]

        # 2. Cache nel DB
        if self._db is not None:
            vettore_db = self._db.carica_embedding(cache_key)
            if vettore_db is not None:
                self._cache_db[cache_key] = vettore_db
                return vettore_db

        # 3. Calcola
        vettore = self._calcola_singolo(testo)

        # Salva in cache
        self._cache_db[cache_key] = vettore
        if self._db is not None:
            self._db.salva_embedding(cache_key, testo[:200], vettore, self.backend)

        return vettore

    # ── Embedding batch ──────────────────────────────────────

    def embed_batch(self, testi: List[str]) -> List[np.ndarray]:
        """
        Embedding di una lista di testi.

        Ottimizza le chiamate API raggruppando i testi non in cache.
        I testi già in cache non generano chiamate API.

        Args:
            testi: Lista di stringhe.

        Returns:
            Lista di np.ndarray nello stesso ordine dell'input.
        """
        if not testi:
            return []

        risultati: List[Optional[np.ndarray]] = [None] * len(testi)
        da_calcolare: List[Tuple[int, str]] = []  # (indice_originale, testo)

        # Controlla cache per ogni testo
        for i, testo in enumerate(testi):
            if not testo or not testo.strip():
                risultati[i] = np.zeros(self._dim, dtype=np.float32)
                continue

            cache_key = self._cache_key(testo)

            if cache_key in self._cache_db:
                risultati[i] = self._cache_db[cache_key]
            elif self._db is not None:
                v = self._db.carica_embedding(cache_key)
                if v is not None:
                    risultati[i] = v
                    self._cache_db[cache_key] = v
                else:
                    da_calcolare.append((i, testo))
            else:
                da_calcolare.append((i, testo))

        if not da_calcolare:
            return risultati

        # Calcola quelli mancanti
        if self._usa_api:
            nuovi_vettori = self._calcola_batch_api([t for _, t in da_calcolare])
        else:
            nuovi_vettori = [self._backend_locale.embed(t) for _, t in da_calcolare]

        for (idx_orig, testo), vettore in zip(da_calcolare, nuovi_vettori):
            risultati[idx_orig] = vettore
            cache_key = self._cache_key(testo)
            self._cache_db[cache_key] = vettore
            if self._db is not None:
                self._db.salva_embedding(cache_key, testo[:200], vettore, self.backend)

        return risultati

    # ── Calcolo interno ──────────────────────────────────────

    def _calcola_singolo(self, testo: str) -> np.ndarray:
        """Calcola embedding senza cache."""
        if self._usa_api:
            try:
                vettori = self._provider.embed([testo])
                if vettori and vettori[0]:
                    v = np.array(vettori[0], dtype=np.float32)
                    return self._normalizza(v)
            except Exception:
                # Fallback locale se l'API fallisce
                pass
        return self._backend_locale.embed(testo)

    def _calcola_batch_api(self, testi: List[str]) -> List[np.ndarray]:
        """Calcola embedding via API in batch."""
        try:
            vettori_raw = self._provider.embed(testi)
            return [self._normalizza(np.array(v, dtype=np.float32)) for v in vettori_raw]
        except Exception:
            # Fallback locale per tutto il batch
            return [self._backend_locale.embed(t) for t in testi]

    def _normalizza(self, vettore: np.ndarray) -> np.ndarray:
        """Normalizzazione L2. Se norma zero, restituisce vettore zero."""
        norma = np.linalg.norm(vettore)
        if norma < 1e-8:
            return np.zeros_like(vettore)
        return (vettore / norma).astype(np.float32)

    # ── Similarità ───────────────────────────────────────────

    def similarita(self, testo1: str, testo2: str) -> float:
        """
        Similarità coseno tra due testi (0.0 = opposti, 1.0 = identici).

        Nota: con vettori normalizzati L2, cosine similarity = dot product.
        """
        v1 = self.embed(testo1)
        v2 = self.embed(testo2)
        return float(np.dot(v1, v2))

    def similarita_vettori(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Similarità coseno tra due vettori già calcolati."""
        return float(np.dot(v1, v2))

    def piu_simili(
        self,
        query: str,
        candidati: List[str],
        top_k: int = 5,
    ) -> List[Tuple[int, float]]:
        """
        Trova i candidati più simili alla query.

        Args:
            query:      Testo di ricerca.
            candidati:  Lista di testi tra cui cercare.
            top_k:      Numero di risultati da restituire.

        Returns:
            Lista di (indice_candidato, score) ordinata per score decrescente.
        """
        if not candidati:
            return []

        v_query = self.embed(query)
        v_candidati = np.array(self.embed_batch(candidati))  # shape: (N, dim)

        # Prodotto scalare batch (equivale a cosine sim con vettori normalizzati)
        scores = v_candidati @ v_query  # shape: (N,)

        # Top-k
        top_k = min(top_k, len(candidati))
        indici_top = np.argpartition(scores, -top_k)[-top_k:]
        indici_top = indici_top[np.argsort(scores[indici_top])[::-1]]

        return [(int(i), float(scores[i])) for i in indici_top]

    # ── Cache key ────────────────────────────────────────────

    def _cache_key(self, testo: str) -> str:
        """Chiave cache: sha256(testo + backend)."""
        payload = f"{self.backend}::{testo}"
        return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:32]

    # ── Informazioni ─────────────────────────────────────────

    def info(self) -> Dict:
        """Stato e statistiche del motore."""
        return {
            "backend": self.backend,
            "dimensioni": self.dimensioni,
            "cache_in_memoria": len(self._cache_db),
            "provider": self._provider.nome if self._provider else "nessuno",
        }

    def __repr__(self) -> str:
        return (f"EmbeddingEngine(backend={self.backend!r}, "
                f"dim={self.dimensioni}, "
                f"cache={len(self._cache_db)})")
