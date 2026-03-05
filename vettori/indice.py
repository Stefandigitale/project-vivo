"""
VETTORI/INDICE — Indice vettoriale per ricerca per prossimità.

Un indice vettoriale permette di rispondere alla domanda:
"Dato questo vettore query, quali vettori nell'indice sono più vicini?"

Questa è l'operazione fondamentale del vector space:
- Trovare ricordi semanticamente vicini a un input
- Trovare memorie vicine alla posizione corrente del modello
- Navigare il grafo delle associazioni

Implementazione:
  Usiamo numpy puro — niente FAISS, niente sklearn.
  Per un sistema con ~10.000-50.000 vettori (volume realistico
  per anni di conversazioni), la cosine similarity numpy è
  più che sufficiente: <10ms su CPU anche per 50k vettori.

  Se il progetto cresce oltre 100k vettori, si può integrare
  FAISS in un secondo momento senza cambiare l'interfaccia.

  Struttura interna:
    - _ids:      List[int] — ID di ogni vettore
    - _vettori:  np.ndarray shape (N, dim) — matrice dei vettori
    - _metadati: Dict[int, Dict] — metadati per ogni ID
    - _tipi:     Dict[int, str] — tipo di ogni vettore

  La matrice viene ricostruita quando si aggiungono elementi.
  Per evitare di ricostruirla ogni volta, si usa un buffer:
  gli elementi nuovi vanno nel buffer e vengono integrati
  nella matrice principale ogni REBUILD_INTERVAL inserimenti.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

REBUILD_INTERVAL = 50    # Ricostruisci matrice ogni N inserimenti
SCORE_MINIMO = 0.05      # Score minimo per considerare un risultato rilevante


# ══════════════════════════════════════════════════════════════════
# STRUTTURA RISULTATO
# ══════════════════════════════════════════════════════════════════

@dataclass
class RisultatoRicerca:
    """Un singolo risultato di ricerca nell'indice."""
    id: int
    score: float           # Cosine similarity (0.0 → 1.0)
    tipo: str              # Tipo di entità ('messaggio', 'ricordo', etc.)
    testo_ref: str         # Testo originale (per debug/display)
    metadati: Dict = field(default_factory=dict)
    timestamp: str = ""

    def __repr__(self) -> str:
        preview = self.testo_ref[:60].replace("\n", " ")
        return f"Risultato(id={self.id}, score={self.score:.3f}, tipo={self.tipo!r}, testo={preview!r})"

    @property
    def rilevante(self) -> bool:
        """True se il risultato supera la soglia minima di rilevanza."""
        return self.score >= SCORE_MINIMO


# ══════════════════════════════════════════════════════════════════
# INDICE VETTORIALE
# ══════════════════════════════════════════════════════════════════

class IndiceVettoriale:
    """
    Indice vettoriale in memoria per ricerca per prossimità.

    Mantiene tutti i vettori in una matrice numpy e risponde
    a query di nearest neighbor con cosine similarity.

    Thread-safety: non garantita internamente. Il chiamante
    (VectorSpace) si occupa della sincronizzazione se necessario.

    Esempio:
        indice = IndiceVettoriale()
        indice.aggiungi(id=1, vettore=np.array([...]), tipo="messaggio",
                        testo_ref="ciao mondo")
        indice.aggiungi(id=2, vettore=np.array([...]), tipo="ricordo",
                        testo_ref="ieri sera")
        risultati = indice.cerca(query=np.array([...]), k=5)
        for r in risultati:
            print(r.score, r.testo_ref)
    """

    def __init__(self, dimensioni: int = 512):
        """
        Args:
            dimensioni: Numero di dimensioni dei vettori. Deve essere
                        consistente con il backend dell'EmbeddingEngine.
        """
        self.dimensioni = dimensioni

        # Struttura dati principale
        self._ids: List[int] = []
        self._tipi: List[str] = []
        self._testi: List[str] = []
        self._metadati: List[Dict] = []
        self._timestamps: List[str] = []

        # Matrice numpy: shape (N, dimensioni)
        # Costruita lazily e ricostruita quando necessario
        self._matrice: Optional[np.ndarray] = None
        self._matrice_valida: bool = False

        # Buffer per nuovi inserimenti (evita di ricostruire la matrice ogni volta)
        self._buffer_vettori: List[np.ndarray] = []
        self._inserimenti_da_rebuild: int = 0

        # Set di ID rimossi (per gestire le eliminazioni senza ricostruire)
        self._eliminati: Set[int] = set()

        # Statistiche
        self._n_ricerche: int = 0
        self._tempo_totale_ricerche: float = 0.0

    # ── Inserimento ──────────────────────────────────────────

    def aggiungi(
        self,
        id: int,
        vettore: np.ndarray,
        tipo: str = "generico",
        testo_ref: str = "",
        metadati: Dict = None,
        timestamp: str = "",
    ) -> None:
        """
        Aggiunge un vettore all'indice.

        Se l'ID esiste già, il vettore viene aggiornato.

        Args:
            id:        Identificatore univoco del vettore.
            vettore:   np.ndarray normalizzato L2.
            tipo:      Categoria ('messaggio', 'ricordo', 'pensiero', 'profilo').
            testo_ref: Testo originale per ispezione.
            metadati:  Dict con informazioni aggiuntive.
            timestamp: ISO timestamp dell'inserimento.
        """
        # Rimuovi se esiste già (update)
        if id in self._ids_set:
            self._rimuovi_da_lista(id)

        vettore_norm = self._assicura_normalizzato(vettore)

        self._ids.append(id)
        self._tipi.append(tipo)
        self._testi.append(testo_ref)
        self._metadati.append(metadati or {})
        self._timestamps.append(timestamp)
        self._buffer_vettori.append(vettore_norm)
        self._matrice_valida = False
        self._inserimenti_da_rebuild += 1

        # Ricostruisci la matrice ogni REBUILD_INTERVAL inserimenti
        if self._inserimenti_da_rebuild >= REBUILD_INTERVAL:
            self._ricostruisci_matrice()

    def aggiungi_batch(
        self,
        items: List[Tuple[int, np.ndarray, str, str, Dict, str]],
    ) -> None:
        """
        Inserimento di più vettori in un'unica operazione.

        Args:
            items: Lista di tuple (id, vettore, tipo, testo_ref, metadati, timestamp).
        """
        for id, vettore, tipo, testo_ref, metadati, timestamp in items:
            self.aggiungi(id, vettore, tipo, testo_ref, metadati, timestamp)

        self._ricostruisci_matrice()

    # ── Ricerca ──────────────────────────────────────────────

    def cerca(
        self,
        query: np.ndarray,
        k: int = 10,
        tipo: str = None,
        escludi_ids: Set[int] = None,
        score_minimo: float = SCORE_MINIMO,
    ) -> List[RisultatoRicerca]:
        """
        Trova i k vettori più simili alla query.

        Usa cosine similarity (equivale a dot product con vettori normalizzati L2).

        Args:
            query:       Vettore query normalizzato L2.
            k:           Numero massimo di risultati.
            tipo:        Filtra per tipo di entità (None = tutti).
            escludi_ids: Set di ID da escludere dalla ricerca.
            score_minimo: Score minimo per includere un risultato.

        Returns:
            Lista di RisultatoRicerca ordinata per score decrescente.
        """
        if not self._ids:
            return []

        t0 = time.monotonic()
        self._n_ricerche += 1

        self._assicura_matrice_valida()

        query_norm = self._assicura_normalizzato(query)

        # Calcola similarità con tutti i vettori
        # matrice @ query = dot product di ogni riga con query
        scores = self._matrice @ query_norm  # shape: (N,)

        # Applica filtri
        maschera = np.ones(len(self._ids), dtype=bool)

        if tipo is not None:
            maschera &= np.array([t == tipo for t in self._tipi])

        if escludi_ids:
            maschera &= np.array([id not in escludi_ids for id in self._ids])

        # Filtra eliminati
        if self._eliminati:
            maschera &= np.array([id not in self._eliminati for id in self._ids])

        # Applica maschera agli score
        scores_filtrati = np.where(maschera, scores, -np.inf)

        # Top-k
        n_validi = int(maschera.sum())
        if n_validi == 0:
            return []

        k_effettivo = min(k, n_validi)
        indici_top = np.argpartition(scores_filtrati, -k_effettivo)[-k_effettivo:]
        indici_ordinati = indici_top[np.argsort(scores_filtrati[indici_top])[::-1]]

        risultati = []
        for idx in indici_ordinati:
            score = float(scores_filtrati[idx])
            if score < score_minimo:
                break  # Già ordinati per score, possiamo fermarci
            if score == -np.inf:
                continue

            risultati.append(RisultatoRicerca(
                id=self._ids[idx],
                score=score,
                tipo=self._tipi[idx],
                testo_ref=self._testi[idx],
                metadati=self._metadati[idx],
                timestamp=self._timestamps[idx],
            ))

        self._tempo_totale_ricerche += time.monotonic() - t0
        return risultati

    def cerca_per_id(self, id: int, k: int = 5) -> List[RisultatoRicerca]:
        """
        Trova i k vettori più simili a un vettore identificato per ID.

        Utile per "trova qualcosa di simile a questo ricordo".
        """
        idx = self._indice_per_id(id)
        if idx is None:
            return []

        # Ottieni il vettore dalla matrice
        self._assicura_matrice_valida()
        vettore = self._matrice[idx]

        return self.cerca(vettore, k=k + 1, escludi_ids={id})[:k]

    # ── Rimozione ────────────────────────────────────────────

    def rimuovi(self, id: int) -> bool:
        """
        Rimuove un vettore dall'indice.

        L'eliminazione è lazy: il vettore viene marcato come eliminato
        ma non rimosso dalla matrice fino alla prossima ricostruzione.

        Returns:
            True se l'ID esisteva, False altrimenti.
        """
        if id not in self._ids_set:
            return False
        self._eliminati.add(id)
        return True

    def aggiorna(self, id: int, nuovo_vettore: np.ndarray) -> bool:
        """Aggiorna il vettore di un ID esistente."""
        if id not in self._ids_set:
            return False
        idx = self._indice_per_id(id)
        if idx is None:
            return False

        vettore_norm = self._assicura_normalizzato(nuovo_vettore)
        # Aggiorna nella struttura
        self._buffer_vettori.append(vettore_norm)
        self._eliminati.add(id)  # "elimina" il vecchio
        # Reinserisci con i metadati esistenti
        self.aggiungi(
            id, vettore_norm,
            self._tipi[idx], self._testi[idx],
            self._metadati[idx], self._timestamps[idx]
        )
        return True

    # ── Statistiche e ispezione ──────────────────────────────

    def dimensione(self, tipo: str = None) -> int:
        """Numero di vettori nell'indice (esclusi eliminati)."""
        attivi = [id for id in self._ids if id not in self._eliminati]
        if tipo:
            attivi = [id for id, t in zip(self._ids, self._tipi)
                     if id not in self._eliminati and t == tipo]
        return len(attivi)

    def contiene(self, id: int) -> bool:
        """True se l'ID è nell'indice e non è stato eliminato."""
        return id in self._ids_set and id not in self._eliminati

    def tipi_presenti(self) -> Dict[str, int]:
        """Conta i vettori per tipo."""
        conteggi: Dict[str, int] = {}
        for id, tipo in zip(self._ids, self._tipi):
            if id not in self._eliminati:
                conteggi[tipo] = conteggi.get(tipo, 0) + 1
        return conteggi

    def statistiche(self) -> Dict:
        """Statistiche sull'indice e sulle ricerche."""
        n_ricerche = self._n_ricerche
        return {
            "dimensione_totale": len(self._ids),
            "eliminati": len(self._eliminati),
            "attivi": self.dimensione(),
            "tipi": self.tipi_presenti(),
            "dimensioni_vettori": self.dimensioni,
            "matrice_valida": self._matrice_valida,
            "n_ricerche": n_ricerche,
            "latenza_media_ms": (
                (self._tempo_totale_ricerche / n_ricerche * 1000)
                if n_ricerche > 0 else 0.0
            ),
        }

    def ids_per_tipo(self, tipo: str) -> List[int]:
        """Lista di tutti gli ID di un certo tipo."""
        return [id for id, t in zip(self._ids, self._tipi)
                if t == tipo and id not in self._eliminati]

    # ── Caricamento da DB ────────────────────────────────────

    def carica_da_db(self, db) -> int:
        """
        Popola l'indice dai vettori nel DB.

        Args:
            db: Istanza Database.

        Returns:
            Numero di vettori caricati.
        """
        rows = db.carica_vettori_spazio()
        items = []
        for row_id, tipo, testo, vettore, metadati, ts in rows:
            if len(vettore) == self.dimensioni:
                items.append((row_id, vettore, tipo, testo, metadati, ts))

        if items:
            self.aggiungi_batch(items)

        return len(items)

    # ── Internals ────────────────────────────────────────────

    @property
    def _ids_set(self) -> Set[int]:
        """Set degli ID correnti per lookup O(1)."""
        return set(self._ids)

    def _assicura_matrice_valida(self) -> None:
        """Ricostruisce la matrice se necessario."""
        if not self._matrice_valida:
            self._ricostruisci_matrice()

    def _ricostruisci_matrice(self) -> None:
        """
        Ricostruisce la matrice numpy da zero.

        Questo consolida il buffer e rimuove gli eliminati.
        Operazione O(N * dim), chiamata raramente.
        """
        # Filtra eliminati
        attivi_idx = [i for i, id in enumerate(self._ids)
                      if id not in self._eliminati]

        if not attivi_idx:
            self._matrice = np.zeros((0, self.dimensioni), dtype=np.float32)
            self._matrice_valida = True
            self._inserimenti_da_rebuild = 0
            return

        # Costruisci lista di vettori
        # I vettori sono nell'ordine: prima quelli già in matrice, poi buffer
        n_in_matrice = max(0, len(self._ids) - len(self._buffer_vettori))

        vettori_completi = []
        buffer_idx = 0
        for i, (id, _) in enumerate(zip(self._ids, self._tipi)):
            if id in self._eliminati:
                if i >= n_in_matrice:
                    buffer_idx += 1
                continue

            if i < n_in_matrice and self._matrice is not None and i < len(self._matrice):
                vettori_completi.append(self._matrice[i])
            elif buffer_idx < len(self._buffer_vettori):
                vettori_completi.append(self._buffer_vettori[buffer_idx])
                buffer_idx += 1

        if not vettori_completi:
            self._matrice = np.zeros((0, self.dimensioni), dtype=np.float32)
        else:
            # Assicura dimensioni corrette
            vettori_ok = [v for v in vettori_completi if len(v) == self.dimensioni]
            if not vettori_ok:
                self._matrice = np.zeros((0, self.dimensioni), dtype=np.float32)
            else:
                self._matrice = np.stack(vettori_ok, axis=0).astype(np.float32)

        # Aggiorna strutture
        nuovi_ids, nuovi_tipi, nuovi_testi, nuovi_meta, nuovi_ts = [], [], [], [], []
        for id, tipo, testo, meta, ts in zip(
            self._ids, self._tipi, self._testi, self._metadati, self._timestamps
        ):
            if id not in self._eliminati:
                nuovi_ids.append(id)
                nuovi_tipi.append(tipo)
                nuovi_testi.append(testo)
                nuovi_meta.append(meta)
                nuovi_ts.append(ts)

        self._ids = nuovi_ids
        self._tipi = nuovi_tipi
        self._testi = nuovi_testi
        self._metadati = nuovi_meta
        self._timestamps = nuovi_ts
        self._eliminati.clear()
        self._buffer_vettori.clear()
        self._matrice_valida = True
        self._inserimenti_da_rebuild = 0

    def _assicura_normalizzato(self, vettore: np.ndarray) -> np.ndarray:
        """Normalizza L2 se necessario."""
        v = np.array(vettore, dtype=np.float32)
        norma = np.linalg.norm(v)
        if norma > 1e-8:
            return v / norma
        return v

    def _indice_per_id(self, id: int) -> Optional[int]:
        """Trova l'indice nella lista per un ID dato."""
        for i, _id in enumerate(self._ids):
            if _id == id:
                return i
        return None

    def _rimuovi_da_lista(self, id: int) -> None:
        """Rimuove un ID dalle strutture interne (senza toccare la matrice)."""
        self._eliminati.add(id)

    def __len__(self) -> int:
        return self.dimensione()

    def __repr__(self) -> str:
        return (f"IndiceVettoriale(dim={self.dimensioni}, "
                f"attivi={self.dimensione()}, "
                f"ricerche={self._n_ricerche})")
