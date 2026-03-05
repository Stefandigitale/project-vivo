"""
MEMORIA/RECUPERO — Retrieval semantico dal vector space.

Il recupero è il momento in cui il vector space diventa utile:
dato un contesto, trova i ricordi più rilevanti.

La differenza fondamentale dalla ricerca per keyword:
  - Keyword: trova "memoria" → restituisce testi che contengono "memoria"
  - Semantico: trova "memoria" → restituisce testi sul ricordare,
    sull'apprendimento, sulle esperienze passate — anche se la parola
    "memoria" non appare mai

Il recupero non è solo "trova il più simile".
È un bilanciamento tra:
  1. Rilevanza semantica (similarità coseno)
  2. Freschezza (forza attuale secondo Ebbinghaus)
  3. Importanza assoluta
  4. Valenza emotiva (se cerchiamo contesto positivo/negativo)
  5. Tipo di memoria (vogliamo fatti o pensieri o conversazioni?)

Modalità di recupero:
  - Per query:     data una stringa di testo
  - Per posizione: data la posizione corrente nel vector space
  - Per valenza:   filtrando per tono emotivo
  - Misto:         combinazione di più criteri
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from terminale_vivo.memoria.traccia import TracciaMemoria, SOGLIA_DIMENTICANZA


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

# Score minimo per includere un ricordo nel recupero
SCORE_MIN_RECUPERO = 0.1

# Numero default di ricordi da recuperare
K_DEFAULT = 5

# Peso dei componenti nel score composito
PESO_SIMILARITA = 0.55
PESO_FORZA = 0.30
PESO_IMPORTANZA = 0.15


# ══════════════════════════════════════════════════════════════════
# STRUTTURA RISULTATO
# ══════════════════════════════════════════════════════════════════

@dataclass
class RicordoRecuperato:
    """
    Un ricordo recuperato con il suo score e contesto.

    Lo score composito bilancia rilevanza semantica, forza attuale
    e importanza assoluta.
    """
    traccia: TracciaMemoria
    score_composito: float             # score finale usato per l'ordinamento
    score_semantico: float             # solo la similarità coseno
    score_forza: float                 # forza attuale della traccia
    motivazione: str = ""              # perché questo ricordo è stato recuperato

    @property
    def testo(self) -> str:
        return self.traccia.testo

    @property
    def tipo(self) -> str:
        return self.traccia.tipo

    @property
    def valenza(self) -> float:
        return self.traccia.valenza

    @property
    def importanza(self) -> float:
        return self.traccia.importanza

    def per_contesto(self) -> str:
        """Formatta il ricordo per l'inclusione nel contesto del prompt."""
        forza = self.score_forza
        if forza > 0.7:
            intensita = "ricordo vivo"
        elif forza > 0.3:
            intensita = "ricordo presente"
        else:
            intensita = "ricordo sbiadito"

        return f"[{self.tipo} — {intensita}] {self.testo[:300]}"

    def __repr__(self) -> str:
        preview = self.traccia.testo[:50].replace("\n", " ")
        return (f"RicordoRecuperato(score={self.score_composito:.3f}, "
                f"sim={self.score_semantico:.3f}, "
                f"tipo={self.tipo!r}, "
                f"testo={preview!r})")


# ══════════════════════════════════════════════════════════════════
# RECUPERATORE SEMANTICO
# ══════════════════════════════════════════════════════════════════

class RecuperatoreSemantico:
    """
    Sistema di recupero semantico dal vector space.

    Funziona su due livelli:
    1. IndiceVettoriale → trova i vettori più vicini (geometria pura)
    2. TracciaMemoria → riordina per score composito (geometria + tempo + emozione)

    Uso:
        recuperatore = RecuperatoreSemantico(spazio=spazio, db=db, engine=engine)
        ricordi = recuperatore.recupera("come mi sentivo ieri?")
        ricordi_pos = recuperatore.recupera_per_posizione(posizione)
        contesto = recuperatore.per_contesto("cosa stiamo discutendo?")
    """

    def __init__(self, spazio=None, db=None, engine=None):
        """
        Args:
            spazio:  VectorSpace — per la ricerca vettoriale.
            db:      Database — per caricare le tracce complete.
            engine:  EmbeddingEngine — per embed della query.
        """
        self._spazio = spazio
        self._db = db
        self._engine = engine
        self._cache_tracce: Dict[int, TracciaMemoria] = {}  # id → traccia

    # ── Recupero per query ───────────────────────────────────

    def recupera(
        self,
        query: str,
        k: int = K_DEFAULT,
        tipo: str = None,
        valenza_min: float = None,
        valenza_max: float = None,
        score_minimo: float = SCORE_MIN_RECUPERO,
        registra_accesso: bool = True,
    ) -> List[RicordoRecuperato]:
        """
        Recupera ricordi per query testuale.

        Il recupero bilanciato:
        1. Trova i k*3 candidati più vicini semanticamente
        2. Carica le tracce complete (con info decadimento)
        3. Filtra per valenza se richiesto
        4. Riordina per score composito
        5. Restituisce i migliori k

        Args:
            query:          Testo da usare come query.
            k:              Numero di risultati.
            tipo:           Filtra per tipo ('chat', 'ricordo', 'fatto', etc.)
            valenza_min:    Score emotivo minimo (-1.0 a 1.0).
            valenza_max:    Score emotivo massimo (-1.0 a 1.0).
            score_minimo:   Score minimo per includere un risultato.
            registra_accesso: Se True, incrementa il contatore accessi.

        Returns:
            Lista di RicordoRecuperato ordinata per score_composito desc.
        """
        if not self._spazio or not self._engine:
            return []

        # Embedding della query
        vettore_query = self._engine.embed(query)

        # Cerca candidati (k*3 per avere margine dopo i filtri)
        candidati = self._spazio.cerca(
            query=query,
            k=k * 3,
            tipo=tipo,
            score_minimo=score_minimo * 0.3,  # soglia più bassa per i candidati
        )

        if not candidati:
            return []

        # Carica tracce e calcola score composito
        risultati = self._score_candidati(candidati, vettore_query, valenza_min, valenza_max)

        # Ordina per score composito
        risultati.sort(key=lambda r: r.score_composito, reverse=True)

        # Filtra per score minimo
        risultati = [r for r in risultati if r.score_composito >= score_minimo]

        # Top-k
        risultati = risultati[:k]

        # Registra accessi
        if registra_accesso:
            for r in risultati:
                r.traccia.registra_accesso()

        return risultati

    # ── Recupero per posizione ───────────────────────────────

    def recupera_per_posizione(
        self,
        posizione: np.ndarray = None,
        k: int = K_DEFAULT,
        tipo: str = None,
        score_minimo: float = SCORE_MIN_RECUPERO * 0.5,
    ) -> List[RicordoRecuperato]:
        """
        Recupera ricordi vicini alla posizione corrente nel vector space.

        Non c'è una query esplicita: il contesto emerge dalla geometria.
        I ricordi restituiti sono quelli che il modello "sente" vicini
        a dove si trova in questo momento.

        Args:
            posizione:    Vettore posizione. Se None, usa la posizione corrente
                          del VectorSpace.
            k:            Numero di risultati.
            tipo:         Filtra per tipo.
            score_minimo: Score minimo.
        """
        if not self._spazio:
            return []

        if posizione is None:
            posizione = self._spazio.posizione_corrente()

        if posizione is None:
            return []

        candidati = self._spazio.cerca_per_vettore(posizione, k=k * 3, tipo=tipo)

        if not candidati:
            return []

        risultati = self._score_candidati(candidati, posizione)
        risultati.sort(key=lambda r: r.score_composito, reverse=True)
        risultati = [r for r in risultati if r.score_composito >= score_minimo]

        return risultati[:k]

    # ── Recupero misto ───────────────────────────────────────

    def recupera_contestuale(
        self,
        query: str = None,
        k_query: int = 4,
        k_posizione: int = 3,
        tipo: str = None,
    ) -> List[RicordoRecuperato]:
        """
        Recupero contestuale: combina query esplicita e posizione corrente.

        Questo è il metodo principale usato durante la generazione:
        recupera i ricordi più rilevanti sia rispetto a quello che
        l'utente sta dicendo sia rispetto a dove si trova il modello.

        Args:
            query:         Messaggio utente corrente.
            k_query:       Ricordi da recuperare per la query.
            k_posizione:   Ricordi da recuperare per la posizione.
            tipo:          Filtra per tipo.

        Returns:
            Lista unificata senza duplicati, ordinata per score.
        """
        ids_visti: Set[int] = set()
        tutti: List[RicordoRecuperato] = []

        # Ricordi per posizione (contesto ambientale)
        ricordi_pos = self.recupera_per_posizione(k=k_posizione, tipo=tipo)
        for r in ricordi_pos:
            if r.traccia.id not in ids_visti:
                ids_visti.add(r.traccia.id)
                r.motivazione = "posizione"
                tutti.append(r)

        # Ricordi per query (contesto esplicito)
        if query:
            ricordi_query = self.recupera(query, k=k_query, tipo=tipo)
            for r in ricordi_query:
                if r.traccia.id not in ids_visti:
                    ids_visti.add(r.traccia.id)
                    r.motivazione = "query"
                    tutti.append(r)

        # Riordina per score composito
        tutti.sort(key=lambda r: r.score_composito, reverse=True)
        return tutti

    def recupera_per_valenza(
        self,
        valenza_target: float,
        k: int = K_DEFAULT,
        tolleranza: float = 0.3,
    ) -> List[RicordoRecuperato]:
        """
        Recupera ricordi con una certa valenza emotiva.

        Utile quando il sistema vuole cercare ricordi positivi
        (per rispondere in modo ottimistico) o neutrali.

        Args:
            valenza_target: Valenza target (-1.0 a +1.0).
            k:              Numero di risultati.
            tolleranza:     Finestra di valenza accettabile (±tolleranza).
        """
        return self.recupera_per_posizione(
            k=k * 3,
            valenza_min=valenza_target - tolleranza,
            valenza_max=valenza_target + tolleranza,
        )[:k] if hasattr(self, '_spazio') else []

    # ── Contesto per il prompt ───────────────────────────────

    def per_contesto(
        self,
        query: str = None,
        max_chars: int = 2000,
        k: int = 5,
    ) -> str:
        """
        Genera la sezione CONTESTO RICORDATO per il system prompt.

        Recupera i ricordi più rilevanti e li formatta in modo
        che il modello possa usarli naturalmente.

        Args:
            query:     Contesto corrente (messaggio utente).
            max_chars: Limite caratteri per il contesto.
            k:         Numero di ricordi da includere.

        Returns:
            Stringa formattata per il system prompt.
        """
        ricordi = self.recupera_contestuale(query=query, k_query=k//2 + 1, k_posizione=k//2)

        if not ricordi:
            return "(nessun ricordo rilevante)"

        parti = []
        char_usati = 0

        for r in ricordi:
            riga = r.per_contesto()
            if char_usati + len(riga) > max_chars:
                break
            parti.append(riga)
            char_usati += len(riga)

        return "\n".join(parti)

    # ── Internals ────────────────────────────────────────────

    def _score_candidati(
        self,
        candidati,                     # List[RisultatoRicerca]
        vettore_query: np.ndarray,
        valenza_min: float = None,
        valenza_max: float = None,
    ) -> List[RicordoRecuperato]:
        """
        Calcola lo score composito per una lista di candidati.

        Carica le tracce complete dal DB (o dalla cache) e
        calcola il bilanciamento rilevanza/forza/importanza.
        """
        ora = datetime.now()
        risultati = []

        for candidato in candidati:
            # Carica o costruisci la traccia
            traccia = self._carica_traccia(candidato)
            if traccia is None:
                continue

            # Filtro valenza
            if valenza_min is not None and traccia.valenza < valenza_min:
                continue
            if valenza_max is not None and traccia.valenza > valenza_max:
                continue

            # Score componenti
            score_sem = max(0.0, float(np.dot(traccia.vettore, vettore_query)))
            score_forza = traccia.forza_attuale(ora)
            score_imp = traccia.importanza

            # Score composito
            score = (PESO_SIMILARITA * score_sem
                     + PESO_FORZA * score_forza
                     + PESO_IMPORTANZA * score_imp)

            risultati.append(RicordoRecuperato(
                traccia=traccia,
                score_composito=score,
                score_semantico=score_sem,
                score_forza=score_forza,
            ))

        return risultati

    def _carica_traccia(self, candidato) -> Optional[TracciaMemoria]:
        """
        Carica una TracciaMemoria da un RisultatoRicerca.

        Prima controlla la cache in memoria, poi costruisce
        la traccia dai dati disponibili nel candidato stesso.
        """
        id_candidato = candidato.id

        # Cache
        if id_candidato in self._cache_tracce:
            return self._cache_tracce[id_candidato]

        # Costruisci dai dati del candidato (disponibili nell'IndiceVettoriale)
        meta = candidato.metadati or {}

        # Recupera il vettore dalla ricerca (già normalizzato)
        vettore = None
        if self._spazio and self._spazio._db:
            rows = self._spazio._db.carica_vettori_spazio()
            for row_id, tipo, testo, v, m, ts in rows:
                if row_id == id_candidato:
                    vettore = v
                    break

        if vettore is None:
            # Usa il vettore dalla posizione corrente come proxy (non ideale ma funziona)
            if self._spazio:
                pos = self._spazio.posizione_corrente()
                vettore = pos if pos is not None else np.zeros(512, dtype=np.float32)
            else:
                return None

        # Controlla anche la tabella memoria_lunga per info extra
        importanza = float(meta.get("importanza", 0.5))
        valenza = float(meta.get("valenza", 0.0))

        if self._db:
            row = self._db.cerca_memoria_lunga(candidato.testo_ref[:50], n=1)
            if row:
                _, _, imp, cat = row[0]
                importanza = max(importanza, float(imp))

        traccia = TracciaMemoria(
            id=id_candidato,
            testo=candidato.testo_ref,
            vettore=vettore,
            tipo=candidato.tipo,
            importanza=importanza,
            valenza=valenza,
            timestamp=candidato.timestamp or datetime.now().isoformat(),
            metadati=meta,
        )

        self._cache_tracce[id_candidato] = traccia
        return traccia

    def invalida_cache(self):
        """Svuota la cache delle tracce (chiamare dopo aggiornamenti DB)."""
        self._cache_tracce.clear()

    def statistiche(self) -> Dict:
        """Statistiche del recuperatore."""
        return {
            "tracce_in_cache": len(self._cache_tracce),
            "spazio_disponibile": self._spazio is not None,
            "db_disponibile": self._db is not None,
            "engine_disponibile": self._engine is not None,
        }
