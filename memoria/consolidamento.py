"""
MEMORIA/CONSOLIDAMENTO — Da memoria episodica a memoria semantica.

Il consolidamento è il processo con cui le esperienze recenti
(memoria episodica — "cosa è successo") diventano conoscenza
stabile (memoria semantica — "cosa so").

Nel cervello biologico, il consolidamento avviene principalmente
durante il sonno: l'ippocampo riproduce le esperienze della giornata
e la corteccia le integra nella struttura cognitiva permanente.

Qui lo simuliamo periodicamente in background:
  1. Raggruppa le tracce recenti per cluster semantico
  2. Identifica i cluster con alta densità di ripetizione
  3. Estrae il "succo" del cluster (sintesi del tema)
  4. Salva come memoria semantica con alta importanza e tau lungo

Regole di consolidamento:
  - Un cluster viene consolidato se ha ≥ MIN_TRACCE_CLUSTER tracce
  - E se la traccia più vecchia del cluster ha più di MIN_ORE_PER_CONSOLIDA ore
  - Il risultato è un'unica TracciaMemoria di tipo "ricordo" con:
    * tau_ore lungo (giorni/settimane)
    * importanza media pesata del cluster
    * valenza media del cluster
    * testo = sintesi delle tracce principali
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from terminale_vivo.memoria.traccia import TracciaMemoria, TAU_PER_TIPO


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

MIN_TRACCE_CLUSTER = 3             # Minimo tracce per consolidare un cluster
MIN_ORE_PER_CONSOLIDA = 6.0        # Attendi almeno 6 ore prima di consolidare
MAX_TESTO_CONSOLIDATO = 500        # Caratteri max per il testo consolidato
SIMILARITA_STESSO_CLUSTER = 0.65   # Soglia per raggruppare tracce nello stesso cluster
MAX_RICORDI_PER_SESSIONE = 50      # Limite ricordi consolidati per sessione


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class GruppoConsolidamento:
    """Un gruppo di tracce semanticamente simili pronte per il consolidamento."""
    id: int
    tracce: List[TracciaMemoria]
    centroide: np.ndarray
    importanza_media: float
    valenza_media: float
    eta_media_ore: float             # età media delle tracce nel gruppo

    @property
    def pronto_per_consolida(self) -> bool:
        """True se il gruppo ha abbastanza tracce ed è abbastanza vecchio."""
        return (len(self.tracce) >= MIN_TRACCE_CLUSTER
                and self.eta_media_ore >= MIN_ORE_PER_CONSOLIDA)

    @property
    def n_tracce(self) -> int:
        return len(self.tracce)


@dataclass
class RisultatoConsolidamento:
    """Esito di una sessione di consolidamento."""
    n_gruppi_trovati: int
    n_gruppi_consolidati: int
    n_tracce_processate: int
    ricordi_creati: List[TracciaMemoria]
    tempo_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ══════════════════════════════════════════════════════════════════
# CONSOLIDATORE
# ══════════════════════════════════════════════════════════════════

class ConsolidatoreMemoria:
    """
    Converte tracce episodiche in ricordi semantici stabili.

    Il processo:
    1. Carica le tracce recenti non ancora consolidate dal vector space
    2. Le raggruppa per prossimità semantica (clustering greedy)
    3. Per ogni gruppo abbastanza denso e vecchio:
       a. Calcola il centroide del gruppo
       b. Sintetizza il testo (le tracce più importanti/vicine al centroide)
       c. Crea una nuova TracciaMemoria di tipo "ricordo"
       d. Salva nel DB con tau lungo
    4. Marca le tracce originali come consolidate

    Il consolidamento non cancella le tracce originali — le marca solo.
    Restano recuperabili ma con peso ridotto nel recupero normale.

    Uso:
        consolidatore = ConsolidatoreMemoria(db=db, spazio=spazio, engine=engine)
        risultato = consolidatore.consolida()
        print(f"Creati {len(risultato.ricordi_creati)} ricordi")
    """

    def __init__(self, db=None, spazio=None, engine=None):
        self._db = db
        self._spazio = spazio
        self._engine = engine
        self._ultimo_consolidamento: float = 0.0
        self._ids_consolidati: Set[int] = set()  # tracce già consolidate questa sessione

    # ── Consolidamento principale ────────────────────────────

    def consolida(
        self,
        ore_indietro: float = 48.0,
        forza: bool = False,
    ) -> RisultatoConsolidamento:
        """
        Esegui il consolidamento delle tracce recenti.

        Args:
            ore_indietro: Quante ore di tracce considerare.
            forza:        Se True, consolida anche tracce giovani.

        Returns:
            RisultatoConsolidamento con le statistiche dell'operazione.
        """
        import time
        t0 = time.monotonic()

        # Carica tracce da consolidare
        tracce = self._carica_tracce_recenti(ore_indietro)

        if len(tracce) < MIN_TRACCE_CLUSTER:
            return RisultatoConsolidamento(
                n_gruppi_trovati=0,
                n_gruppi_consolidati=0,
                n_tracce_processate=len(tracce),
                ricordi_creati=[],
                tempo_ms=0.0,
            )

        # Raggruppa per prossimità semantica
        gruppi = self._raggruppa(tracce)

        # Consolida i gruppi pronti
        ricordi_creati = []
        for gruppo in gruppi:
            if not forza and not gruppo.pronto_per_consolida:
                continue
            if len(ricordi_creati) >= MAX_RICORDI_PER_SESSIONE:
                break

            ricordo = self._consolida_gruppo(gruppo)
            if ricordo:
                ricordi_creati.append(ricordo)
                # Marca le tracce come consolidate
                for t in gruppo.tracce:
                    self._ids_consolidati.add(t.id)

        tempo_ms = (time.monotonic() - t0) * 1000
        self._ultimo_consolidamento = time.time()

        return RisultatoConsolidamento(
            n_gruppi_trovati=len(gruppi),
            n_gruppi_consolidati=len(ricordi_creati),
            n_tracce_processate=len(tracce),
            ricordi_creati=ricordi_creati,
            tempo_ms=tempo_ms,
        )

    # ── Raggruppamento ───────────────────────────────────────

    def _raggruppa(self, tracce: List[TracciaMemoria]) -> List[GruppoConsolidamento]:
        """
        Raggruppa le tracce per prossimità semantica.

        Algoritmo greedy single-pass:
        1. Prendi la prima traccia → nuovo gruppo
        2. Per ogni traccia successiva:
           - Se è simile al centroide di un gruppo esistente → aggiungila
           - Altrimenti → nuovo gruppo
        3. Aggiorna i centroidi incrementalmente

        È O(N*K) dove K è il numero di gruppi.
        Veloce, deterministico, non richiede K prefissato.
        """
        if not tracce:
            return []

        gruppi: List[GruppoConsolidamento] = []
        centroidi: List[np.ndarray] = []

        for traccia in tracce:
            if traccia.id in self._ids_consolidati:
                continue

            v = traccia.vettore
            migliore_gruppo = -1
            migliore_sim = SIMILARITA_STESSO_CLUSTER

            # Trova il gruppo più simile
            for i, centroide in enumerate(centroidi):
                sim = float(np.dot(v, centroide))
                if sim > migliore_sim:
                    migliore_sim = sim
                    migliore_gruppo = i

            if migliore_gruppo >= 0:
                # Aggiungi al gruppo esistente
                g = gruppi[migliore_gruppo]
                g.tracce.append(traccia)

                # Aggiorna centroide (media incrementale)
                n = len(g.tracce)
                nuovo_centroide = (centroidi[migliore_gruppo] * (n - 1) + v) / n
                norma = np.linalg.norm(nuovo_centroide)
                if norma > 1e-8:
                    centroidi[migliore_gruppo] = nuovo_centroide / norma
                g.centroide = centroidi[migliore_gruppo]

                # Aggiorna statistiche del gruppo
                g.importanza_media = sum(t.importanza for t in g.tracce) / n
                g.valenza_media = sum(t.valenza for t in g.tracce) / n
                g.eta_media_ore = self._eta_media(g.tracce)
            else:
                # Nuovo gruppo
                eta = self._eta_traccia(traccia)
                nuovo_gruppo = GruppoConsolidamento(
                    id=len(gruppi),
                    tracce=[traccia],
                    centroide=v.copy(),
                    importanza_media=traccia.importanza,
                    valenza_media=traccia.valenza,
                    eta_media_ore=eta,
                )
                gruppi.append(nuovo_gruppo)
                centroidi.append(v.copy())

        # Ordina per dimensione (i più grandi prima)
        gruppi.sort(key=lambda g: g.n_tracce, reverse=True)
        return gruppi

    # ── Consolidamento singolo gruppo ────────────────────────

    def _consolida_gruppo(self, gruppo: GruppoConsolidamento) -> Optional[TracciaMemoria]:
        """
        Consolida un gruppo in un singolo ricordo semantico.

        Il testo consolidato è la sintesi delle tracce principali:
        prendiamo le tracce più vicine al centroide e le uniamo.
        """
        if not self._spazio:
            return None

        # Seleziona le tracce più rappresentative (più vicine al centroide)
        centroide = gruppo.centroide
        tracce_con_sim = [
            (t, float(np.dot(t.vettore, centroide)))
            for t in gruppo.tracce
        ]
        tracce_con_sim.sort(key=lambda x: x[1], reverse=True)

        # Prendi le più rappresentative per il testo
        n_rappresentative = min(5, len(tracce_con_sim))
        rappresentative = [t for t, _ in tracce_con_sim[:n_rappresentative]]

        # Sintetizza il testo
        testo_consolidato = self._sintetizza_testo(rappresentative)
        if not testo_consolidato:
            return None

        # Parametri del ricordo consolidato
        importanza = min(1.0, gruppo.importanza_media * 1.2)  # leggermente aumentata
        valenza = gruppo.valenza_media
        tau = TAU_PER_TIPO["ricordo"] + gruppo.n_tracce * 12.0  # più tracce → più duraturo

        # Inserisci nel vector space
        id_ricordo = self._spazio.inserisci(
            testo=testo_consolidato,
            tipo="ricordo",
            importanza=importanza,
            valenza=valenza,
            metadati={
                "consolidato_da": [t.id for t in gruppo.tracce],
                "n_tracce_originali": gruppo.n_tracce,
                "eta_media_ore": round(gruppo.eta_media_ore, 1),
            }
        )

        # Salva anche nella tabella memoria_lunga per compatibilità
        if self._db:
            concetti = self._estrai_concetti(testo_consolidato)
            self._db.salva_memoria_lunga(
                contenuto=testo_consolidato,
                importanza=importanza,
                valenza=valenza,
                categoria="consolidato",
                concetti=concetti,
            )

        # Crea e restituisce la traccia
        vettore = self._engine.embed(testo_consolidato) if self._engine else centroide
        traccia = TracciaMemoria(
            id=id_ricordo,
            testo=testo_consolidato,
            vettore=vettore,
            tipo="ricordo",
            importanza=importanza,
            valenza=valenza,
            tau_ore=tau,
            consolidata=True,
            metadati={
                "n_tracce_originali": gruppo.n_tracce,
                "gruppi_ids": [t.id for t in gruppo.tracce],
            }
        )

        return traccia

    # ── Sintesi testo ────────────────────────────────────────

    def _sintetizza_testo(self, tracce: List[TracciaMemoria]) -> str:
        """
        Sintetizza il testo da un gruppo di tracce.

        Strategia semplice (senza LLM):
        1. Ordina le tracce per importanza
        2. Prendi le più importanti
        3. Uniscile con separatore

        Non usiamo il LLM per la sintesi per due motivi:
        1. Costo (chiamata API extra)
        2. Il consolidamento gira in background, vogliamo zero latenza

        La qualità semantica viene dalla posizione nel vector space
        (il centroide del cluster), non solo dal testo.
        """
        if not tracce:
            return ""

        # Ordina per importanza decrescente
        tracce_ord = sorted(tracce, key=lambda t: t.importanza, reverse=True)

        parti = []
        char_usati = 0

        for traccia in tracce_ord:
            # Prendi solo la parte significativa del testo
            testo = traccia.testo.strip()
            if not testo:
                continue

            # Limita la lunghezza di ogni contributo
            contributo = testo[:150] if len(testo) > 150 else testo
            if char_usati + len(contributo) > MAX_TESTO_CONSOLIDATO:
                break

            parti.append(contributo)
            char_usati += len(contributo)

        if not parti:
            return ""

        return " | ".join(parti)

    def _estrai_concetti(self, testo: str) -> List[str]:
        """Estrae concetti chiave dal testo consolidato."""
        from terminale_vivo.vettori.embedding import STOPWORDS
        parole = testo.lower().split()
        concetti = []
        for parola in parole:
            parola = parola.strip(".,;:!?\"'()[]{}«»-")
            if len(parola) > 4 and parola not in STOPWORDS:
                concetti.append(parola)
        # Rimuovi duplicati mantenendo ordine
        visti = set()
        unici = []
        for c in concetti:
            if c not in visti:
                visti.add(c)
                unici.append(c)
        return unici[:10]

    # ── Utilità ──────────────────────────────────────────────

    def _carica_tracce_recenti(self, ore_indietro: float) -> List[TracciaMemoria]:
        """Carica le tracce recenti dal vector space (non consolidate)."""
        if not self._spazio or not self._spazio._db:
            return []

        cutoff = datetime.now() - timedelta(hours=ore_indietro)
        rows = self._spazio._db.carica_vettori_spazio()

        tracce = []
        for row_id, tipo, testo, vettore, metadati, ts in rows:
            if metadati.get("consolidato_da"):
                continue  # già un ricordo consolidato
            if row_id in self._ids_consolidati:
                continue

            try:
                ts_dt = datetime.fromisoformat(ts)
                if ts_dt < cutoff:
                    continue
            except (ValueError, TypeError):
                continue

            from terminale_vivo.memoria.traccia import TracciaMemoria
            traccia = TracciaMemoria(
                id=row_id,
                testo=testo,
                vettore=vettore,
                tipo=tipo,
                importanza=float(metadati.get("importanza", 0.5)),
                valenza=float(metadati.get("valenza", 0.0)),
                timestamp=ts,
                metadati=metadati,
            )
            tracce.append(traccia)

        return tracce

    def _eta_traccia(self, traccia: TracciaMemoria) -> float:
        """Età di una traccia in ore."""
        try:
            ts = datetime.fromisoformat(traccia.timestamp)
            return (datetime.now() - ts).total_seconds() / 3600
        except (ValueError, TypeError):
            return 0.0

    def _eta_media(self, tracce: List[TracciaMemoria]) -> float:
        """Età media di un gruppo di tracce in ore."""
        if not tracce:
            return 0.0
        return sum(self._eta_traccia(t) for t in tracce) / len(tracce)

    def statistiche(self) -> Dict:
        """Statistiche del consolidatore."""
        import time
        return {
            "ids_consolidati_questa_sessione": len(self._ids_consolidati),
            "ultimo_consolidamento": self._ultimo_consolidamento,
            "ore_fa": round((time.time() - self._ultimo_consolidamento) / 3600, 1)
                if self._ultimo_consolidamento > 0 else None,
        }
