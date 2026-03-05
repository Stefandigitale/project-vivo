"""
VETTORI/SPAZIO — VectorSpace: la stanza dove tutto esiste.

Questo è il modulo più importante dell'intera infrastruttura.

Il VectorSpace è l'ambiente dove il modello vive.
Non è un log di messaggi. Non è un database piatto.
È uno spazio geometrico dove ogni pensiero, ogni ricordo,
ogni messaggio occupa una posizione, e la posizione determina
chi sei in quel momento.

Concetti fondamentali:
═══════════════════════

POSIZIONE CORRENTE:
  La media mobile pesata degli ultimi N vettori inseriti.
  Rappresenta "dove si trova" il modello concettualmente adesso.
  Si sposta a ogni nuovo input/output — il modello si muove nello spazio.

CONTESTO CONTESTUALE:
  I vettori vicini alla posizione corrente.
  Questi sono i ricordi e concetti più "presenti" adesso.
  Non i più recenti — i più vicini semanticamente a ciò che si sta discutendo.

DISTANZA e MOVIMENTO:
  La velocità di spostamento indica quanto sta cambiando il contesto.
  Alta velocità = cambio di argomento rapido.
  Bassa velocità = conversazione coerente e profonda sullo stesso tema.

CLUSTER:
  I vettori si raggruppano naturalmente per area tematica.
  Il cluster dominante dice di cosa si parla principalmente.
  Il modello può "sentire" di trovarsi in un'area familiare o inesplorata.

Come il modello cambia:
  Ogni input sposta la posizione. La posizione cambia il contesto recuperato.
  Il contesto cambia il system prompt. Il system prompt cambia le risposte.
  Il ciclo completo: input → posizione → contesto → risposta → posizione.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from terminale_vivo.vettori.embedding import EmbeddingEngine
from terminale_vivo.vettori.indice import IndiceVettoriale, RisultatoRicerca


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

# Numero di vettori recenti per calcolare la posizione corrente
FINESTRA_POSIZIONE = 20

# Peso decrescente per i vettori nella finestra (più recenti pesano di più)
# vettore_i ha peso: DECAY_POSIZIONE^(finestra - i - 1)
DECAY_POSIZIONE = 0.85

# Numero di vicini da recuperare per il contesto
DEFAULT_K_VICINI = 10

# Soglia per considerare uno spostamento "significativo"
SOGLIA_SPOSTAMENTO = 0.05


# ══════════════════════════════════════════════════════════════════
# ENTITÀ NEL VECTOR SPACE
# ══════════════════════════════════════════════════════════════════

@dataclass
class EntitaSpazio:
    """
    Un'entità nel vector space.

    Ogni messaggio, ricordo, pensiero o fatto è un'EntitaSpazio.
    L'entità ha una posizione (vettore) e dei metadati che
    descrivono cosa è e perché è importante.
    """
    id: int
    tipo: str                          # 'messaggio', 'ricordo', 'pensiero', 'fatto'
    testo: str                         # contenuto originale
    vettore: np.ndarray                # posizione nello spazio
    timestamp: str = ""
    importanza: float = 0.5            # 0.0 → 1.0 (influenza la memoria)
    valenza: float = 0.0               # -1.0 → +1.0 (valenza emotiva)
    metadati: Dict = field(default_factory=dict)

    def distanza_da(self, altro: "EntitaSpazio") -> float:
        """Distanza coseno da un'altra entità (0 = identici, 1 = opposti)."""
        sim = float(np.dot(self.vettore, altro.vettore))
        return 1.0 - max(-1.0, min(1.0, sim))

    def similarita_con(self, altro: "EntitaSpazio") -> float:
        """Similarità coseno con un'altra entità."""
        return float(np.dot(self.vettore, altro.vettore))


# ══════════════════════════════════════════════════════════════════
# STATO POSIZIONALE
# ══════════════════════════════════════════════════════════════════

@dataclass
class StatoPosizionale:
    """
    Lo stato attuale del modello nel vector space.

    Risponde alla domanda: "Dove sei adesso?"
    Non in senso fisico — in senso concettuale e semantico.
    """
    posizione: np.ndarray              # vettore posizione corrente
    velocita: float                    # quanto velocemente si sta muovendo
    direzione: np.ndarray              # vettore direzione del movimento
    cluster_id: int = -1               # cluster semantico dominante
    cluster_nome: str = ""             # descrizione testuale del cluster
    vicini: List[RisultatoRicerca] = field(default_factory=list)  # entità vicine
    valenza_media: float = 0.0         # tono emotivo della zona corrente
    timestamp: str = ""

    @property
    def in_territorio_familiare(self) -> bool:
        """True se siamo in un'area con molti vicini (zona esplorata)."""
        return len(self.vicini) >= 3

    @property
    def sta_accelerando(self) -> bool:
        """True se il movimento è sopra la soglia significativa."""
        return self.velocita > SOGLIA_SPOSTAMENTO

    def per_prompt(self) -> str:
        """
        Descrizione della posizione in linguaggio naturale per il system prompt.

        Questo è il ponte tra la geometria dello spazio e il comportamento
        del modello: la posizione diventa istruzioni.
        """
        parti = []

        if self.vicini:
            testi_vicini = [r.testo_ref[:50] for r in self.vicini[:3]]
            parti.append(f"Zona semantica attuale: {', '.join(testi_vicini)}")

        if self.cluster_nome:
            parti.append(f"Area tematica: {self.cluster_nome}")

        if self.valenza_media > 0.3:
            parti.append("Tono: positivo")
        elif self.valenza_media < -0.3:
            parti.append("Tono: difficile")

        if self.sta_accelerando:
            parti.append("Cambio di contesto in corso")
        elif self.in_territorio_familiare:
            parti.append("Territorio familiare, continuità tematica")

        return " | ".join(parti) if parti else "Spazio ancora inesplorato"


# ══════════════════════════════════════════════════════════════════
# VECTOR SPACE
# ══════════════════════════════════════════════════════════════════

class VectorSpace:
    """
    La stanza dove il modello vive.

    Il VectorSpace integra EmbeddingEngine + IndiceVettoriale
    e aggiunge la logica di alto livello:
    - Traccia la posizione corrente (media mobile pesata)
    - Calcola il movimento (velocità, direzione)
    - Fornisce contesto semantico (vicini alla posizione)
    - Traduce lo stato in descrizione per il system prompt

    Thread-safe: usa un lock per le operazioni sull'indice.

    Uso tipico:
        spazio = VectorSpace(db=db, engine=engine)
        spazio.carica_da_db()

        # Quando arriva un messaggio:
        id = spazio.inserisci("ciao come stai?", tipo="messaggio",
                               importanza=0.5, valenza=0.2)

        # Per il contesto del prossimo turno:
        stato = spazio.stato_corrente()
        contesto = spazio.contesto_per_prompt(stato)
    """

    def __init__(self, db=None, engine: EmbeddingEngine = None):
        """
        Args:
            db:     Database per persistenza. Se None, solo in memoria.
            engine: EmbeddingEngine. Se None, crea uno locale.
        """
        self._db = db
        self._engine = engine or EmbeddingEngine(db=db)
        self._indice = IndiceVettoriale(dimensioni=self._engine.dimensioni)
        self._lock = threading.Lock()

        # Finestra posizione: ultimi N vettori per calcolare la posizione corrente
        self._finestra_vettori: deque = deque(maxlen=FINESTRA_POSIZIONE)
        self._finestra_valenze: deque = deque(maxlen=FINESTRA_POSIZIONE)

        # Ultima posizione calcolata (cache)
        self._posizione_cache: Optional[np.ndarray] = None
        self._posizione_valida: bool = False

        # Vettore precedente (per calcolare velocità)
        self._posizione_precedente: Optional[np.ndarray] = None

        # Statistiche
        self._n_inserimenti: int = 0
        self._timestamp_avvio: str = datetime.now().isoformat()

    # ── Caricamento ──────────────────────────────────────────

    def carica_da_db(self) -> int:
        """
        Carica tutti i vettori dal DB nell'indice in memoria.

        Chiamare all'avvio per ripristinare lo stato.

        Returns:
            Numero di vettori caricati.
        """
        if self._db is None:
            return 0

        with self._lock:
            n = self._indice.carica_da_db(self._db)

        # Carica anche la finestra posizione dagli ultimi vettori
        if self._db is not None:
            ultimi = self._db.ultimi_vettori_spazio(n=FINESTRA_POSIZIONE)
            for _, _, _, vettore, metadati, _ in ultimi:
                if len(vettore) == self._engine.dimensioni:
                    self._finestra_vettori.append(vettore)
                    self._finestra_valenze.append(
                        float(metadati.get("valenza", 0.0))
                    )
            self._posizione_valida = False

        return n

    # ── Inserimento ──────────────────────────────────────────

    def inserisci(
        self,
        testo: str,
        tipo: str = "messaggio",
        importanza: float = 0.5,
        valenza: float = 0.0,
        metadati: Dict = None,
        riferimento_id: int = None,
    ) -> int:
        """
        Inserisce un testo nel vector space.

        Pipeline:
        1. Genera l'embedding del testo
        2. Aggiunge all'indice in memoria
        3. Aggiorna la finestra di posizione
        4. Persiste nel DB (se disponibile)
        5. Invalida la cache della posizione

        Args:
            testo:          Testo da inserire.
            tipo:           Tipo di entità.
            importanza:     Peso dell'entità (0.0-1.0).
            valenza:        Tono emotivo (-1.0 a +1.0).
            metadati:       Dati extra.
            riferimento_id: ID nella tabella originale.

        Returns:
            ID dell'entità inserita.
        """
        if not testo or not testo.strip():
            return -1

        # Genera embedding
        vettore = self._engine.embed(testo)

        # Metadati completi
        meta = {
            "importanza": importanza,
            "valenza": valenza,
            **(metadati or {}),
        }

        # Persisti nel DB
        id_entita = -1
        if self._db is not None:
            id_entita = self._db.salva_vettore_spazio(
                tipo=tipo,
                testo_ref=testo[:300],
                vettore=vettore,
                riferimento_id=riferimento_id,
                metadati=meta,
            )
        else:
            # ID sintetico se non c'è DB
            self._n_inserimenti += 1
            id_entita = self._n_inserimenti

        ts = datetime.now().isoformat()

        # Aggiungi all'indice
        with self._lock:
            self._indice.aggiungi(
                id=id_entita,
                vettore=vettore,
                tipo=tipo,
                testo_ref=testo[:200],
                metadati=meta,
                timestamp=ts,
            )
            # Aggiorna finestra posizione
            self._finestra_vettori.append(vettore)
            self._finestra_valenze.append(valenza)
            self._posizione_valida = False
            self._n_inserimenti += 1

        return id_entita

    def inserisci_batch(
        self,
        items: List[Tuple[str, str, float, float, Dict]],
    ) -> List[int]:
        """
        Inserimento di più testi in una sola operazione.

        Args:
            items: Lista di (testo, tipo, importanza, valenza, metadati).

        Returns:
            Lista di ID inseriti.
        """
        if not items:
            return []

        testi = [item[0] for item in items]
        vettori = self._engine.embed_batch(testi)

        ids = []
        for (testo, tipo, importanza, valenza, metadati), vettore in zip(items, vettori):
            meta = {"importanza": importanza, "valenza": valenza, **(metadati or {})}
            ts = datetime.now().isoformat()

            id_entita = -1
            if self._db is not None:
                id_entita = self._db.salva_vettore_spazio(
                    tipo=tipo, testo_ref=testo[:300],
                    vettore=vettore, metadati=meta)
            else:
                self._n_inserimenti += 1
                id_entita = self._n_inserimenti

            with self._lock:
                self._indice.aggiungi(
                    id=id_entita, vettore=vettore, tipo=tipo,
                    testo_ref=testo[:200], metadati=meta, timestamp=ts)
                self._finestra_vettori.append(vettore)
                self._finestra_valenze.append(valenza)

            ids.append(id_entita)

        self._posizione_valida = False
        return ids

    # ── Ricerca ──────────────────────────────────────────────

    def cerca(
        self,
        query: str,
        k: int = DEFAULT_K_VICINI,
        tipo: str = None,
        score_minimo: float = 0.1,
    ) -> List[RisultatoRicerca]:
        """
        Trova le entità più semanticamente vicine alla query.

        Args:
            query:       Testo di ricerca.
            k:           Numero di risultati.
            tipo:        Filtra per tipo di entità.
            score_minimo: Score minimo per includere un risultato.

        Returns:
            Lista di RisultatoRicerca per score decrescente.
        """
        vettore_query = self._engine.embed(query)
        with self._lock:
            return self._indice.cerca(
                query=vettore_query,
                k=k,
                tipo=tipo,
                score_minimo=score_minimo,
            )

    def cerca_vicini_posizione(
        self,
        k: int = DEFAULT_K_VICINI,
        tipo: str = None,
        score_minimo: float = 0.05,
    ) -> List[RisultatoRicerca]:
        """
        Trova le entità vicine alla posizione CORRENTE del modello.

        Questa è la ricerca principale per il recupero contestuale:
        non "trovami qualcosa di simile a X" ma "trovami qualcosa
        di simile a dove MI TROVO adesso".

        La differenza è fondamentale: qui non c'è una query esplicita,
        c'è la posizione che emerge dall'intera storia recente.
        """
        posizione = self.posizione_corrente()
        if posizione is None:
            return []

        with self._lock:
            return self._indice.cerca(
                query=posizione,
                k=k,
                tipo=tipo,
                score_minimo=score_minimo,
            )

    def cerca_per_vettore(
        self,
        vettore: np.ndarray,
        k: int = DEFAULT_K_VICINI,
        tipo: str = None,
    ) -> List[RisultatoRicerca]:
        """Ricerca diretta per vettore (già calcolato)."""
        with self._lock:
            return self._indice.cerca(query=vettore, k=k, tipo=tipo)

    # ── Posizione e movimento ────────────────────────────────

    def posizione_corrente(self) -> Optional[np.ndarray]:
        """
        Calcola la posizione corrente nel vector space.

        La posizione è la media mobile esponenzialmente pesata
        degli ultimi FINESTRA_POSIZIONE vettori inseriti.
        I vettori più recenti pesano di più.

        Returns:
            np.ndarray normalizzato, o None se lo spazio è vuoto.
        """
        with self._lock:
            if self._posizione_valida and self._posizione_cache is not None:
                return self._posizione_cache

            if not self._finestra_vettori:
                return None

            # Pesi decrescenti: il più recente pesa DECAY^0 = 1.0,
            # il penultimo DECAY^1, etc.
            n = len(self._finestra_vettori)
            pesi = np.array([
                DECAY_POSIZIONE ** (n - i - 1)
                for i in range(n)
            ], dtype=np.float32)
            pesi = pesi / pesi.sum()  # normalizza i pesi

            # Media pesata
            matrice = np.stack(list(self._finestra_vettori), axis=0)
            posizione = (matrice * pesi[:, np.newaxis]).sum(axis=0)

            # Normalizza L2
            norma = np.linalg.norm(posizione)
            if norma > 1e-8:
                posizione = posizione / norma

            self._posizione_cache = posizione.astype(np.float32)
            self._posizione_valida = True
            return self._posizione_cache

    def velocita(self) -> float:
        """
        Velocità di spostamento nel vector space.

        Misura quanto è cambiata la posizione dall'ultimo aggiornamento.
        Alta velocità = cambio di argomento.
        Bassa velocità = continuità tematica.

        Returns:
            Float 0.0-1.0 (0 = fermo, 1 = cambio totale).
        """
        pos_corrente = self.posizione_corrente()
        if pos_corrente is None or self._posizione_precedente is None:
            return 0.0

        sim = float(np.dot(pos_corrente, self._posizione_precedente))
        # Converti similarità (1=identico) in velocità (0=fermo)
        return max(0.0, 1.0 - sim)

    def aggiorna_posizione_precedente(self) -> None:
        """Salva la posizione corrente come 'precedente' per il calcolo della velocità."""
        pos = self.posizione_corrente()
        if pos is not None:
            self._posizione_precedente = pos.copy()

    def valenza_zona(self) -> float:
        """
        Valenza emotiva media della zona corrente.

        Derivata dalle valenze delle entità nella finestra di posizione.
        Positiva = zona semanticamente positiva.
        Negativa = zona semanticamente difficile/negativa.
        """
        if not self._finestra_valenze:
            return 0.0
        n = len(self._finestra_valenze)
        pesi = [DECAY_POSIZIONE ** (n - i - 1) for i in range(n)]
        somma_pesi = sum(pesi)
        if somma_pesi < 1e-8:
            return 0.0
        return sum(v * p for v, p in zip(self._finestra_valenze, pesi)) / somma_pesi

    # ── Stato e contesto ─────────────────────────────────────

    def stato_corrente(self, cluster_engine=None) -> StatoPosizionale:
        """
        Calcola lo stato posizionale completo.

        Aggrega posizione, velocità, vicini, valenza in un oggetto
        che può essere usato per costruire il contesto per il modello.

        Args:
            cluster_engine: Se fornito, determina il cluster dominante.
        """
        posizione = self.posizione_corrente()
        vel = self.velocita()

        if posizione is None:
            return StatoPosizionale(
                posizione=np.zeros(self._engine.dimensioni, dtype=np.float32),
                velocita=0.0,
                direzione=np.zeros(self._engine.dimensioni, dtype=np.float32),
                timestamp=datetime.now().isoformat(),
            )

        # Direzione del movimento
        if self._posizione_precedente is not None:
            direzione = posizione - self._posizione_precedente
            norma = np.linalg.norm(direzione)
            if norma > 1e-8:
                direzione = direzione / norma
            else:
                direzione = np.zeros_like(posizione)
        else:
            direzione = np.zeros(self._engine.dimensioni, dtype=np.float32)

        # Vicini
        vicini = self.cerca_vicini_posizione(k=DEFAULT_K_VICINI)

        # Valenza zona
        valenza = self.valenza_zona()

        # Cluster (opzionale)
        cluster_id = -1
        cluster_nome = ""
        if cluster_engine is not None:
            try:
                cluster_id = cluster_engine.cluster_per_vettore(posizione)
                cluster_nome = cluster_engine.descrivi_cluster(cluster_id)
            except Exception:
                pass

        return StatoPosizionale(
            posizione=posizione,
            velocita=vel,
            direzione=direzione,
            cluster_id=cluster_id,
            cluster_nome=cluster_nome,
            vicini=vicini,
            valenza_media=valenza,
            timestamp=datetime.now().isoformat(),
        )

    def contesto_per_recupero(
        self,
        query: str = None,
        k_query: int = 5,
        k_posizione: int = 5,
    ) -> List[RisultatoRicerca]:
        """
        Recupera il contesto semantico per un turno di conversazione.

        Combina due tipi di recupero:
        1. Vicini alla posizione corrente (cosa è tematicamente vicino adesso)
        2. Vicini alla query esplicita (se fornita)

        I risultati sono unificati e deduplicati.

        Args:
            query:       Query esplicita (testo del messaggio utente).
            k_query:     Vicini da recuperare per la query.
            k_posizione: Vicini da recuperare per la posizione.

        Returns:
            Lista unificata di risultati, senza duplicati, per score.
        """
        ids_visti: Set[int] = set()
        tutti: List[RisultatoRicerca] = []

        # Vicini alla posizione corrente
        vicini_pos = self.cerca_vicini_posizione(k=k_posizione)
        for r in vicini_pos:
            if r.id not in ids_visti:
                ids_visti.add(r.id)
                tutti.append(r)

        # Vicini alla query
        if query:
            vicini_query = self.cerca(query, k=k_query)
            for r in vicini_query:
                if r.id not in ids_visti:
                    ids_visti.add(r.id)
                    tutti.append(r)

        # Ordina per score
        tutti.sort(key=lambda r: r.score, reverse=True)
        return tutti

    # ── Proiezione 2D ────────────────────────────────────────

    def proietta_2d(self, n_punti: int = 100) -> List[Tuple[float, float, str, str]]:
        """
        Proietta i vettori in 2D per la visualizzazione.

        Usa PCA semplificata (solo 2 componenti principali).
        Sufficiente per dare un'idea della struttura dello spazio.

        Returns:
            Lista di (x, y, tipo, testo_preview).
        """
        if not self._db:
            return []

        rows = self._db.ultimi_vettori_spazio(n=n_punti)
        if len(rows) < 3:
            return []

        vettori = np.stack([row[3] for row in rows])  # (N, dim)
        tipi = [row[1] for row in rows]
        testi = [row[2][:30] for row in rows]

        # PCA manuale: 2 componenti principali
        # 1. Centra
        media = vettori.mean(axis=0)
        centrato = vettori - media

        # 2. SVD troncata
        try:
            U, S, Vt = np.linalg.svd(centrato, full_matrices=False)
            proiettato = centrato @ Vt[:2].T  # (N, 2)
        except Exception:
            # Fallback: proiezione casuale
            np.random.seed(42)
            P = np.random.randn(vettori.shape[1], 2).astype(np.float32)
            proiettato = vettori @ P

        # Normalizza in [-1, 1]
        for i in range(2):
            rng = proiettato[:, i].max() - proiettato[:, i].min()
            if rng > 1e-8:
                proiettato[:, i] = (proiettato[:, i] - proiettato[:, i].min()) / rng * 2 - 1

        return [
            (float(proiettato[i, 0]), float(proiettato[i, 1]), tipi[i], testi[i])
            for i in range(len(rows))
        ]

    # ── Statistiche ──────────────────────────────────────────

    def statistiche(self) -> Dict:
        """Statistiche complete del vector space."""
        stats_indice = self._indice.statistiche()
        posizione = self.posizione_corrente()

        return {
            "dimensioni_embedding": self._engine.dimensioni,
            "backend_embedding": self._engine.backend,
            **stats_indice,
            "finestra_posizione": len(self._finestra_vettori),
            "velocita_corrente": round(self.velocita(), 3),
            "valenza_zona": round(self.valenza_zona(), 3),
            "ha_posizione": posizione is not None,
            "avvio": self._timestamp_avvio,
        }

    def __repr__(self) -> str:
        n = self._indice.dimensione()
        return (f"VectorSpace(entita={n}, "
                f"dim={self._engine.dimensioni}, "
                f"backend={self._engine.backend!r})")
