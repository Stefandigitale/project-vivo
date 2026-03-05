"""
PROFILO/EVOLUZIONE — Tracciamento dell'evoluzione del profilo nel tempo.

Il profilo non è statico: cambia ogni volta che l'utente interagisce.
Questo modulo cattura quella dinamica:
  - Snapshot periodici dello stato del profilo
  - Differenze tra snapshot (cosa è cambiato)
  - Tendenze emergenti (il profilo si sta spostando verso X)
  - Predizione degli interessi (probabilità che l'utente sia interessato a Y)

Il meccanismo base è la derivata del profilo nel tempo:
  - Un concetto che appare sempre più spesso → interesse crescente
  - Un tono che cambia da formale a informale → relazione che si approfondisce
  - Argomenti che si diversificano → curiosità esplorativa

La predizione degli interessi usa:
  1. Frequenza storica dell'argomento (quante volte è comparso)
  2. Tendenza recente (sta aumentando o diminuendo)
  3. Distanza semantica dagli argomenti dominanti (concetti vicini → probabile interesse)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

MAX_SNAPSHOT_MEMORIA = 100          # Snapshot massimi tenuti in memoria
MIN_DELTA_SNAPSHOT_ORE = 1.0        # Minimo intervallo tra snapshot
PESO_TENDENZA_RECENTE = 0.7         # Peso delle osservazioni recenti vs storiche
SOGLIA_CAMBIAMENTO_SIGNIFICATIVO = 0.15  # Variazione minima per essere "significativa"


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class SnapshotProfilo:
    """
    Fotografia del profilo in un istante.

    Cattura lo stato rilevante per tracciare l'evoluzione:
    non tutto il grafo (troppo pesante), ma le metriche aggregate.
    """
    timestamp: str
    n_nodi: int
    n_relazioni: int
    top_concetti: List[Tuple[str, float]]    # (concetto, peso) — top 10
    distribuzione_toni: Dict[str, int]       # tono → n osservazioni
    argomenti_dominanti: List[str]           # top 5 argomenti
    pattern_attivi: List[Tuple[str, str]]    # (tipo, valore) dei pattern rilevati
    stile_comunicativo: str
    n_messaggi_totali: int
    lunghezza_media_messaggi: float
    ora_tipica: Optional[int]

    @classmethod
    def da_profilo(
        cls,
        grafo=None,
        analista=None,
        n_messaggi: int = 0,
    ) -> "SnapshotProfilo":
        """
        Crea uno snapshot a partire dagli oggetti profilo live.

        Args:
            grafo:       GrafoProfilo — per concetti e relazioni.
            analista:    AnalistaPattern — per statistiche comunicative.
            n_messaggi:  Numero totale di messaggi analizzati.
        """
        # Top concetti dal grafo
        top_concetti: List[Tuple[str, float]] = []
        distribuzione_toni: Dict[str, int] = {}
        argomenti: List[str] = []
        n_nodi = 0
        n_relazioni = 0

        if grafo is not None:
            try:
                flat = grafo.a_dict_flat()
                top_concetti = [
                    (k, v) for k, v in
                    sorted(flat.items(), key=lambda x: x[1], reverse=True)[:10]
                ]
                n_nodi = len(grafo._nodi) if hasattr(grafo, "_nodi") else 0
                n_relazioni = len(grafo._relazioni) if hasattr(grafo, "_relazioni") else 0
                argomenti = [k for k, _ in top_concetti[:5]]
            except Exception:
                pass

        # Statistiche dal pattern analyst
        pattern_attivi: List[Tuple[str, str]] = []
        stile = "non rilevato"
        lunghezza_media = 0.0
        ora_tipica = None

        if analista is not None:
            try:
                pattern_attivi = [
                    (p.tipo, p.valore)
                    for p in analista.pattern_correnti(min_confidenza=0.4)
                ]

                # Stima distribuzione toni dai pattern
                p_tono = None
                for tipo, valore in pattern_attivi:
                    if tipo == "tono":
                        p_tono = valore
                        break
                if p_tono:
                    distribuzione_toni[p_tono] = n_messaggi

                stile = analista.stile_comunicativo()
                lunghezza_media = analista.lunghezza_media_messaggi()
                ora_tipica = analista.ora_tipica_attivita()
            except Exception:
                pass

        return cls(
            timestamp=datetime.now().isoformat(),
            n_nodi=n_nodi,
            n_relazioni=n_relazioni,
            top_concetti=top_concetti,
            distribuzione_toni=distribuzione_toni,
            argomenti_dominanti=argomenti,
            pattern_attivi=pattern_attivi,
            stile_comunicativo=stile,
            n_messaggi_totali=n_messaggi,
            lunghezza_media_messaggi=lunghezza_media,
            ora_tipica=ora_tipica,
        )

    def ora_dt(self) -> datetime:
        """Converte il timestamp in datetime."""
        try:
            return datetime.fromisoformat(self.timestamp)
        except (ValueError, TypeError):
            return datetime.now()

    def concetti_set(self) -> Set[str]:
        """Insieme dei concetti presenti nello snapshot."""
        return {c for c, _ in self.top_concetti}

    def peso_concetto(self, concetto: str) -> float:
        """Peso di un concetto in questo snapshot (0.0 se assente)."""
        for c, p in self.top_concetti:
            if c == concetto:
                return p
        return 0.0


@dataclass
class DeltaProfilo:
    """Differenza tra due snapshot del profilo."""
    snapshot_vecchio: str      # timestamp
    snapshot_nuovo: str        # timestamp
    delta_ore: float

    # Concetti
    concetti_nuovi: List[str]
    concetti_persi: List[str]
    concetti_cresciuti: List[Tuple[str, float]]    # (concetto, Δpeso)
    concetti_calati: List[Tuple[str, float]]       # (concetto, Δpeso)

    # Struttura
    delta_nodi: int
    delta_relazioni: int

    # Comportamento
    cambio_stile: Optional[Tuple[str, str]]        # (vecchio, nuovo) se cambiato
    cambio_ora_tipica: Optional[Tuple[int, int]]   # (vecchia, nuova) se cambiato

    # Sintesi
    significativo: bool        # True se i cambiamenti superano la soglia

    def descrivi(self) -> str:
        """Descrizione testuale del delta."""
        if not self.significativo:
            return f"profilo stabile ({self.delta_ore:.1f}h fa)"

        parti = []

        if self.concetti_nuovi:
            parti.append(f"nuovi interessi: {', '.join(self.concetti_nuovi[:3])}")

        if self.concetti_cresciuti:
            top = self.concetti_cresciuti[0]
            parti.append(f"interesse crescente in '{top[0]}'")

        if self.concetti_calati:
            top = self.concetti_calati[0]
            parti.append(f"interesse calato in '{top[0]}'")

        if self.cambio_stile:
            parti.append(f"stile: {self.cambio_stile[0]} → {self.cambio_stile[1]}")

        if self.delta_nodi > 0:
            parti.append(f"+{self.delta_nodi} nuovi concetti nel grafo")

        return "; ".join(parti) if parti else "piccole variazioni nel profilo"


# ══════════════════════════════════════════════════════════════════
# EVOLUZIONE PROFILO
# ══════════════════════════════════════════════════════════════════

class EvoluzioneProfilo:
    """
    Traccia come il profilo dell'utente evolve nel tempo.

    Mantiene una serie temporale di snapshot e fornisce:
    - Differenze tra snapshot (cosa è cambiato)
    - Tendenze emergenti (verso dove si sta muovendo il profilo)
    - Predizione degli interessi (quanto è probabile che l'utente sia interessato a X)

    Integrazione:
        evoluzione = EvoluzioneProfilo(db=db)
        evoluzione.carica_da_db()

        # Scatta uno snapshot periodicamente
        snapshot = evoluzione.snapshot(grafo=grafo, analista=analista, n_messaggi=n)

        # Analizza cosa è cambiato
        delta = evoluzione.differenza()  # ultimo vs penultimo
        print(delta.descrivi())

        # Prevedi interesse
        prob = evoluzione.predici_interesse("machine learning")
        print(f"Interesse ML: {prob:.0%}")
    """

    def __init__(self, db=None):
        self._db = db
        self._snapshots: List[SnapshotProfilo] = []
        self._cache_tendenze: Optional[str] = None
        self._cache_ts: Optional[str] = None

    # ── Snapshot ──────────────────────────────────────────────

    def snapshot(
        self,
        grafo=None,
        analista=None,
        n_messaggi: int = 0,
        forza: bool = False,
    ) -> Optional[SnapshotProfilo]:
        """
        Cattura uno snapshot del profilo corrente.

        Non fa uno snapshot se è passato troppo poco tempo dall'ultimo
        (vedi MIN_DELTA_SNAPSHOT_ORE), a meno che forza=True.

        Returns:
            Il nuovo SnapshotProfilo, o None se non era il momento.
        """
        # Controlla se è il momento
        if not forza and self._snapshots:
            ultimo = self._snapshots[-1]
            try:
                delta_ore = (
                    datetime.now() - ultimo.ora_dt()
                ).total_seconds() / 3600
                if delta_ore < MIN_DELTA_SNAPSHOT_ORE:
                    return None
            except Exception:
                pass

        snap = SnapshotProfilo.da_profilo(
            grafo=grafo,
            analista=analista,
            n_messaggi=n_messaggi,
        )

        self._snapshots.append(snap)

        # Limita la memoria
        if len(self._snapshots) > MAX_SNAPSHOT_MEMORIA:
            self._snapshots = self._snapshots[-MAX_SNAPSHOT_MEMORIA:]

        # Invalida cache tendenze
        self._cache_tendenze = None

        # Persisti se DB disponibile
        if self._db:
            try:
                self._db.salva_snapshot_profilo(
                    snap.timestamp,
                    snap.top_concetti,
                    snap.n_nodi,
                    snap.n_relazioni,
                    snap.stile_comunicativo,
                    snap.n_messaggi_totali,
                )
            except Exception:
                pass

        return snap

    def carica_da_db(self) -> int:
        """Carica gli snapshot storici dal DB."""
        if not self._db:
            return 0
        try:
            rows = self._db.carica_snapshots_profilo(limite=50)
            for ts, concetti_json, n_nodi, n_rel, stile, n_msg in rows:
                snap = SnapshotProfilo(
                    timestamp=ts,
                    n_nodi=n_nodi,
                    n_relazioni=n_rel,
                    top_concetti=concetti_json if isinstance(concetti_json, list) else [],
                    distribuzione_toni={},
                    argomenti_dominanti=[c for c, _ in (concetti_json or [])[:5]],
                    pattern_attivi=[],
                    stile_comunicativo=stile or "non rilevato",
                    n_messaggi_totali=n_msg or 0,
                    lunghezza_media_messaggi=0.0,
                    ora_tipica=None,
                )
                self._snapshots.append(snap)
            return len(rows)
        except Exception:
            return 0

    # ── Differenza ────────────────────────────────────────────

    def differenza(
        self,
        idx_vecchio: int = -2,
        idx_nuovo: int = -1,
    ) -> Optional[DeltaProfilo]:
        """
        Calcola la differenza tra due snapshot.

        Args:
            idx_vecchio: Indice snapshot vecchio (default: penultimo).
            idx_nuovo:   Indice snapshot nuovo (default: ultimo).

        Returns:
            DeltaProfilo o None se non ci sono abbastanza snapshot.
        """
        if len(self._snapshots) < 2:
            return None

        try:
            s_old = self._snapshots[idx_vecchio]
            s_new = self._snapshots[idx_nuovo]
        except IndexError:
            return None

        delta_ore = (s_new.ora_dt() - s_old.ora_dt()).total_seconds() / 3600

        # Differenze nei concetti
        set_old = s_old.concetti_set()
        set_new = s_new.concetti_set()

        concetti_nuovi = list(set_new - set_old)
        concetti_persi = list(set_old - set_new)

        # Variazioni di peso nei concetti comuni
        comuni = set_old & set_new
        variazioni = []
        for c in comuni:
            delta = s_new.peso_concetto(c) - s_old.peso_concetto(c)
            variazioni.append((c, delta))

        concetti_cresciuti = sorted(
            [(c, d) for c, d in variazioni if d > 0],
            key=lambda x: x[1], reverse=True
        )
        concetti_calati = sorted(
            [(c, d) for c, d in variazioni if d < 0],
            key=lambda x: x[1]
        )

        # Cambio stile
        cambio_stile = None
        if s_old.stile_comunicativo != s_new.stile_comunicativo:
            cambio_stile = (s_old.stile_comunicativo, s_new.stile_comunicativo)

        # Cambio ora tipica
        cambio_ora = None
        if s_old.ora_tipica != s_new.ora_tipica and s_old.ora_tipica is not None and s_new.ora_tipica is not None:
            cambio_ora = (s_old.ora_tipica, s_new.ora_tipica)

        # Valuta significatività
        n_cambiamenti = (
            len(concetti_nuovi) +
            len(concetti_persi) +
            len([v for _, v in variazioni if abs(v) > SOGLIA_CAMBIAMENTO_SIGNIFICATIVO])
        )
        significativo = n_cambiamenti > 0 or cambio_stile is not None

        return DeltaProfilo(
            snapshot_vecchio=s_old.timestamp,
            snapshot_nuovo=s_new.timestamp,
            delta_ore=delta_ore,
            concetti_nuovi=concetti_nuovi,
            concetti_persi=concetti_persi,
            concetti_cresciuti=concetti_cresciuti,
            concetti_calati=concetti_calati,
            delta_nodi=s_new.n_nodi - s_old.n_nodi,
            delta_relazioni=s_new.n_relazioni - s_old.n_relazioni,
            cambio_stile=cambio_stile,
            cambio_ora_tipica=cambio_ora,
            significativo=significativo,
        )

    def differenza_con_primo(self) -> Optional[DeltaProfilo]:
        """Confronta l'ultimo snapshot con il primo (evoluzione totale)."""
        if len(self._snapshots) < 2:
            return None
        return self.differenza(idx_vecchio=0, idx_nuovo=-1)

    # ── Tendenze ──────────────────────────────────────────────

    def tendenze(self) -> str:
        """
        Descrizione testuale di dove si sta muovendo il profilo.

        Analizza gli ultimi N snapshot e identifica:
        - Concetti in crescita costante
        - Concetti in calo costante
        - Cambi di stile
        - Nuove aree di interesse

        Returns:
            Stringa descrittiva delle tendenze rilevate.
        """
        # Cache: ricalcola solo se ci sono nuovi snapshot
        ultimo_ts = self._snapshots[-1].timestamp if self._snapshots else None
        if self._cache_tendenze and self._cache_ts == ultimo_ts:
            return self._cache_tendenze

        if len(self._snapshots) < 3:
            risultato = "dati insufficienti per rilevare tendenze (servono almeno 3 snapshot)"
            self._cache_tendenze = risultato
            self._cache_ts = ultimo_ts
            return risultato

        # Usa gli ultimi 10 snapshot per le tendenze
        recenti = self._snapshots[-10:]

        # Calcola il trend di ogni concetto
        tutti_concetti: Set[str] = set()
        for snap in recenti:
            tutti_concetti.update(snap.concetti_set())

        trend_per_concetto: Dict[str, List[float]] = defaultdict(list)
        for snap in recenti:
            for c in tutti_concetti:
                trend_per_concetto[c].append(snap.peso_concetto(c))

        # Calcola la slope lineare per ogni concetto
        in_crescita: List[Tuple[str, float]] = []
        in_calo: List[Tuple[str, float]] = []

        for concetto, valori in trend_per_concetto.items():
            if len(valori) < 3:
                continue
            slope = self._slope_lineare(valori)
            if slope > 0.02:
                in_crescita.append((concetto, slope))
            elif slope < -0.02:
                in_calo.append((concetto, abs(slope)))

        in_crescita.sort(key=lambda x: x[1], reverse=True)
        in_calo.sort(key=lambda x: x[1], reverse=True)

        # Calcola trend stile comunicativo
        stili = [s.stile_comunicativo for s in recenti]
        stile_dominante = max(set(stili), key=stili.count) if stili else None

        # Costruisci descrizione
        parti = []

        if in_crescita:
            top = [c for c, _ in in_crescita[:3]]
            parti.append(f"interessi in crescita: {', '.join(top)}")

        if in_calo:
            top = [c for c, _ in in_calo[:2]]
            parti.append(f"interessi in calo: {', '.join(top)}")

        # Trend lunghezza messaggi
        lunghezze = [s.lunghezza_media_messaggi for s in recenti if s.lunghezza_media_messaggi > 0]
        if len(lunghezze) >= 3:
            slope_lungh = self._slope_lineare(lunghezze)
            if slope_lungh > 1.5:
                parti.append("messaggi sempre più lunghi (utente più elaborato)")
            elif slope_lungh < -1.5:
                parti.append("messaggi sempre più brevi (utente più diretto)")

        # Trend nodi grafo
        n_nodi_serie = [s.n_nodi for s in recenti]
        if len(n_nodi_serie) >= 3:
            slope_nodi = self._slope_lineare(n_nodi_serie)
            if slope_nodi > 2:
                parti.append("profilo in rapida espansione (molti nuovi concetti)")
            elif slope_nodi < 0:
                parti.append("profilo consolidato (pochi argomenti nuovi)")

        if stile_dominante and stile_dominante != "non rilevato":
            parti.append(f"stile prevalente: {stile_dominante}")

        risultato = "; ".join(parti) if parti else "profilo stabile, nessuna tendenza significativa"

        self._cache_tendenze = risultato
        self._cache_ts = ultimo_ts
        return risultato

    # ── Predizione interesse ──────────────────────────────────

    def predici_interesse(self, argomento: str) -> float:
        """
        Stima la probabilità che l'utente sia interessato all'argomento.

        Formula:
          score = frequenza_storica * 0.5
                + tendenza_recente * 0.3
                + prossimita_argomenti_dominanti * 0.2

        Args:
            argomento: Testo dell'argomento da valutare.

        Returns:
            Probabilità in [0.0, 1.0].
        """
        if not self._snapshots:
            return 0.5  # prior neutro senza dati

        argomento_lower = argomento.lower()

        # 1. Frequenza storica: in quanti snapshot compare l'argomento?
        n_presente = sum(
            1 for s in self._snapshots
            if any(argomento_lower in c.lower() for c in s.concetti_set())
        )
        freq_storica = n_presente / len(self._snapshots)

        # 2. Tendenza recente: negli ultimi 5 snapshot, sta crescendo o calando?
        recenti = self._snapshots[-5:]
        pesi_recenti = []
        for snap in recenti:
            peso = max(
                (p for c, p in snap.top_concetti if argomento_lower in c.lower()),
                default=0.0
            )
            pesi_recenti.append(peso)

        tendenza = 0.5  # neutro
        if len(pesi_recenti) >= 3:
            slope = self._slope_lineare(pesi_recenti)
            # Normalizza: slope tipica è -1..+1, mappiamo a 0..1
            tendenza = max(0.0, min(1.0, 0.5 + slope * 2))

        # 3. Prossimità agli argomenti dominanti: se l'argomento è
        #    semanticamente vicino a ciò di cui l'utente parla spesso,
        #    probabilmente è interessante.
        #    Approssimazione semplice: overlap di parole con i top concetti.
        prossimita = 0.0
        if self._snapshots:
            ultimo = self._snapshots[-1]
            parole_arg = set(argomento_lower.split())
            for concetto, peso in ultimo.top_concetti[:5]:
                parole_conc = set(concetto.lower().split())
                overlap = len(parole_arg & parole_conc)
                if overlap > 0:
                    prossimita = max(prossimita, min(1.0, peso * overlap))

        # Score finale pesato
        score = (
            freq_storica * 0.5
            + tendenza * 0.3
            + prossimita * 0.2
        )

        return min(1.0, max(0.0, score))

    def predici_interessi_lista(
        self,
        argomenti: List[str],
        soglia: float = 0.3,
    ) -> List[Tuple[str, float]]:
        """
        Predice l'interesse per una lista di argomenti.

        Returns:
            Lista di (argomento, probabilità) per quelli sopra la soglia,
            ordinati per probabilità decrescente.
        """
        risultati = [
            (a, self.predici_interesse(a))
            for a in argomenti
        ]
        filtrati = [(a, p) for a, p in risultati if p >= soglia]
        return sorted(filtrati, key=lambda x: x[1], reverse=True)

    # ── Statistiche e utilità ─────────────────────────────────

    def n_snapshots(self) -> int:
        """Numero di snapshot disponibili."""
        return len(self._snapshots)

    def intervallo_osservazione(self) -> Optional[float]:
        """
        Ore totali di osservazione (dal primo all'ultimo snapshot).
        None se meno di 2 snapshot.
        """
        if len(self._snapshots) < 2:
            return None
        try:
            primo = self._snapshots[0].ora_dt()
            ultimo = self._snapshots[-1].ora_dt()
            return (ultimo - primo).total_seconds() / 3600
        except Exception:
            return None

    def concetti_persistenti(self, min_presenza: float = 0.6) -> List[str]:
        """
        Concetti presenti in almeno min_presenza frazione degli snapshot.

        Questi sono gli interessi "stabili" dell'utente — non trend passeggeri.
        """
        if not self._snapshots:
            return []

        tutti: Set[str] = set()
        for s in self._snapshots:
            tutti.update(s.concetti_set())

        persistenti = []
        for c in tutti:
            freq = sum(1 for s in self._snapshots if c in s.concetti_set())
            if freq / len(self._snapshots) >= min_presenza:
                persistenti.append(c)

        return sorted(persistenti)

    def stato_evoluzione(self) -> str:
        """
        Descrizione breve dell'evoluzione per il system prompt.

        Usato dal loop cognitivo per arricchire il contesto.
        """
        if len(self._snapshots) < 2:
            return ""

        parti = []

        tendenze_str = self.tendenze()
        if tendenze_str and "insufficienti" not in tendenze_str:
            parti.append(tendenze_str)

        persistenti = self.concetti_persistenti()
        if persistenti:
            parti.append(f"interessi stabili: {', '.join(persistenti[:5])}")

        delta = self.differenza()
        if delta and delta.significativo:
            parti.append(delta.descrivi())

        return "; ".join(parti) if parti else ""

    def statistiche(self) -> Dict:
        """Statistiche sull'evoluzione."""
        return {
            "n_snapshots": self.n_snapshots(),
            "intervallo_ore": round(self.intervallo_osservazione() or 0, 1),
            "concetti_persistenti": self.concetti_persistenti(),
            "tendenze": self.tendenze(),
        }

    # ── Internals ─────────────────────────────────────────────

    @staticmethod
    def _slope_lineare(valori: List[float]) -> float:
        """
        Calcola la slope di una regressione lineare semplice.

        Usa il metodo dei minimi quadrati: slope = Σ(xi*yi) - n*x̄*ȳ / (Σxi² - n*x̄²)
        Restituisce 0.0 se la lista è vuota o costante.
        """
        n = len(valori)
        if n < 2:
            return 0.0

        x = list(range(n))
        x_mean = sum(x) / n
        y_mean = sum(valori) / n

        num = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, valori))
        den = sum((xi - x_mean) ** 2 for xi in x)

        if abs(den) < 1e-10:
            return 0.0

        return num / den
