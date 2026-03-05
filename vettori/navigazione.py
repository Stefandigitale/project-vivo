"""
VETTORI/NAVIGAZIONE — Come il modello si muove nello spazio.

La navigazione è il livello di interpretazione sopra la geometria pura.
Mentre VectorSpace sa *dove* si trova il modello (numeri, vettori),
il NavigatoreSpaziale sa *cosa significa* trovarsi lì.

Domande a cui risponde:
  - "Stiamo esplorando territorio nuovo o tornando su cose già dette?"
  - "Il cambio di argomento è stato brusco o graduale?"
  - "Quali aree del vector space sono le più frequentate?"
  - "Verso cosa si sta muovendo la conversazione?"

Il navigatore mantiene la storia completa del movimento
e la interpreta per fornire contesto narrativo al sistema.

Analogia: il GPS del cervello.
Il VectorSpace dà le coordinate. Il NavigatoreSpaziale
dice "sei in centro a Milano, stai andando verso la stazione".
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

STORIA_MAX = 200              # Massimo punti nella storia del movimento
FINESTRA_VELOCITA = 5         # Punti per calcolare la velocità istantanea
FINESTRA_MOMENTUM = 10        # Punti per calcolare il momentum (direzione media)
SOGLIA_BRUSCO = 0.4           # Sopra questa velocità, il cambio è "brusco"
SOGLIA_LENTO = 0.05           # Sotto questa velocità, il movimento è "stazionario"
SOGLIA_RITORNO = 0.85         # Similarità per considerare un "ritorno" a zona precedente
ZONA_FAMILIARE_MIN = 3        # Minimo visite per considerare una zona "familiare"


# ══════════════════════════════════════════════════════════════════
# EVENTO DI NAVIGAZIONE
# ══════════════════════════════════════════════════════════════════

@dataclass
class EventoNavigazione:
    """
    Un singolo evento nella storia del movimento.

    Registra ogni aggiornamento di posizione con il contesto.
    """
    posizione: np.ndarray
    velocita: float
    timestamp: str
    tipo_input: str = "messaggio"      # tipo dell'input che ha causato il movimento
    testo_trigger: str = ""            # testo che ha scatenato lo spostamento
    cluster_id: int = -1
    novita: float = 0.0                # quanto è "nuovo" il territorio (0=familiare, 1=inesplorato)


# ══════════════════════════════════════════════════════════════════
# NAVIGATORE SPAZIALE
# ══════════════════════════════════════════════════════════════════

class NavigatoreSpaziale:
    """
    Interpreta e traccia il movimento del modello nel vector space.

    Mantiene la storia del movimento, calcola metriche di navigazione
    e genera descrizioni narrative della posizione e del percorso.

    Collabora con VectorSpace (ottiene le posizioni) e
    ClusterEngine (interpreta le zone) ma non li conosce direttamente:
    riceve i dati già processati tramite i metodi di aggiornamento.
    """

    def __init__(self, dimensioni: int = 512):
        self.dimensioni = dimensioni

        # Storia del movimento
        self._storia: deque = deque(maxlen=STORIA_MAX)

        # Mappa delle zone visitate: cluster_id → numero di visite
        self._zone_visitate: Dict[int, int] = {}

        # Vettori di "casa" — zone dove il modello torna spesso
        self._zone_casa: List[np.ndarray] = []

        # Ultimo cluster visitato (per rilevare ritorni)
        self._ultimo_cluster: int = -1

        # Momentum: media del vettore direzione negli ultimi N passi
        self._vettori_direzione: deque = deque(maxlen=FINESTRA_MOMENTUM)

        # Statistiche
        self._n_cambi_bruschi: int = 0
        self._n_ritorni: int = 0
        self._distanza_totale: float = 0.0
        self._timestamp_avvio: str = datetime.now().isoformat()

    # ── Aggiornamento ────────────────────────────────────────

    def aggiorna(
        self,
        nuova_posizione: np.ndarray,
        tipo_input: str = "messaggio",
        testo_trigger: str = "",
        cluster_id: int = -1,
    ) -> "AnalisiMovimento":
        """
        Registra un nuovo punto nella traiettoria.

        Chiamare ogni volta che il modello si sposta (nuovo input/output).

        Args:
            nuova_posizione: Nuovo vettore posizione normalizzato L2.
            tipo_input:      Tipo di entità che ha causato lo spostamento.
            testo_trigger:   Testo sorgente (per log).
            cluster_id:      Cluster in cui si trova la nuova posizione.

        Returns:
            AnalisiMovimento con l'interpretazione del movimento.
        """
        ts = datetime.now().isoformat()

        # Calcola velocità
        vel = self._calcola_velocita(nuova_posizione)

        # Calcola novità (quanto è diverso dai posti visitati)
        novita = self._calcola_novita(nuova_posizione)

        # Registra evento
        evento = EventoNavigazione(
            posizione=nuova_posizione.copy(),
            velocita=vel,
            timestamp=ts,
            tipo_input=tipo_input,
            testo_trigger=testo_trigger[:100],
            cluster_id=cluster_id,
            novita=novita,
        )
        self._storia.append(evento)

        # Aggiorna statistiche
        self._distanza_totale += vel
        if vel > SOGLIA_BRUSCO:
            self._n_cambi_bruschi += 1

        # Aggiorna zone visitate
        if cluster_id >= 0:
            self._zone_visitate[cluster_id] = (
                self._zone_visitate.get(cluster_id, 0) + 1
            )
            if self._zone_visitate[cluster_id] >= ZONA_FAMILIARE_MIN:
                self._aggiorna_zone_casa(nuova_posizione)

        # Aggiorna direzione
        if len(self._storia) >= 2:
            penultima = list(self._storia)[-2].posizione
            direzione = nuova_posizione - penultima
            norma = np.linalg.norm(direzione)
            if norma > 1e-8:
                self._vettori_direzione.append(direzione / norma)

        # Rilevamento ritorno
        ritorno = self._rileva_ritorno(nuova_posizione, cluster_id)
        if ritorno:
            self._n_ritorni += 1

        self._ultimo_cluster = cluster_id

        return AnalisiMovimento(
            velocita=vel,
            tipo_movimento=self._classifica_movimento(vel),
            novita=novita,
            e_ritorno=ritorno,
            momentum=self.momentum(),
            interpretazione=self._interpreta(vel, novita, ritorno, cluster_id),
        )

    # ── Calcolo metriche ─────────────────────────────────────

    def _calcola_velocita(self, nuova_posizione: np.ndarray) -> float:
        """
        Velocità di spostamento: distanza coseno dalla posizione precedente.

        Returns:
            Float 0.0-1.0. 0 = fermo, 1 = cambio completo direzione.
        """
        if not self._storia:
            return 0.0

        ultima = list(self._storia)[-1].posizione
        sim = float(np.dot(nuova_posizione, ultima))
        return max(0.0, 1.0 - max(-1.0, min(1.0, sim)))

    def _calcola_velocita_media(self) -> float:
        """Velocità media sugli ultimi FINESTRA_VELOCITA passi."""
        if len(self._storia) < 2:
            return 0.0
        ultimi = list(self._storia)[-FINESTRA_VELOCITA:]
        velocita = [e.velocita for e in ultimi]
        return sum(velocita) / len(velocita)

    def _calcola_novita(self, posizione: np.ndarray) -> float:
        """
        Misura quanto è "nuovo" il territorio.

        Confronta la posizione con tutte le posizioni precedenti.
        Se è simile a posti già visitati → bassa novità.
        Se è in territorio inesplorato → alta novità.

        Returns:
            Float 0.0-1.0. 0 = territorio familiare, 1 = completamente nuovo.
        """
        if len(self._storia) < 3:
            return 1.0  # Territorio sempre nuovo all'inizio

        posizioni_storiche = np.stack([e.posizione for e in self._storia])
        similarita_max = float((posizioni_storiche @ posizione).max())
        return max(0.0, 1.0 - max(-1.0, min(1.0, similarita_max)))

    def _rileva_ritorno(
        self,
        posizione: np.ndarray,
        cluster_id: int,
    ) -> bool:
        """
        Rileva se stiamo tornando in un'area già visitata.

        Due criteri:
        1. Il cluster è lo stesso di uno visitato di recente (dopo essersene allontanati)
        2. La posizione è molto simile a una posizione precedente nella storia
        """
        if not self._storia:
            return False

        # Criterio 1: ritorno al cluster precedente dopo averlo lasciato
        storia_list = list(self._storia)
        if (cluster_id >= 0
                and cluster_id != self._ultimo_cluster
                and len(storia_list) > 5):
            cluster_recenti = [e.cluster_id for e in storia_list[-5:]]
            if cluster_id in cluster_recenti[:-1]:
                return True

        # Criterio 2: alta similarità con una posizione nella storia recente
        if len(storia_list) > 10:
            posizioni_lontane = np.stack([e.posizione for e in storia_list[-20:-5]])
            sim_max = float((posizioni_lontane @ posizione).max())
            if sim_max > SOGLIA_RITORNO:
                return True

        return False

    def _aggiorna_zone_casa(self, posizione: np.ndarray) -> None:
        """
        Aggiorna le zone "di casa" (aree frequentate).

        Se la posizione è vicina a una zona casa esistente, aggiorna
        quella zona. Altrimenti ne aggiunge una nuova.
        """
        MAX_ZONE_CASA = 5

        if not self._zone_casa:
            self._zone_casa.append(posizione.copy())
            return

        zone_matrix = np.stack(self._zone_casa)
        sim = float((zone_matrix @ posizione).max())

        if sim < 0.8 and len(self._zone_casa) < MAX_ZONE_CASA:
            self._zone_casa.append(posizione.copy())
        elif sim >= 0.8:
            # Aggiorna la zona più vicina (media mobile)
            idx = int(np.argmax(zone_matrix @ posizione))
            self._zone_casa[idx] = (self._zone_casa[idx] * 0.9 + posizione * 0.1)
            norma = np.linalg.norm(self._zone_casa[idx])
            if norma > 1e-8:
                self._zone_casa[idx] /= norma

    def _classifica_movimento(self, velocita: float) -> str:
        """Classifica il tipo di movimento in base alla velocità."""
        if velocita < SOGLIA_LENTO:
            return "stazionario"
        elif velocita < SOGLIA_BRUSCO:
            return "fluido"
        else:
            return "brusco"

    def _interpreta(
        self,
        velocita: float,
        novita: float,
        e_ritorno: bool,
        cluster_id: int,
    ) -> str:
        """Genera un'interpretazione narrativa del movimento."""
        parti = []

        # Tipo di movimento
        if velocita < SOGLIA_LENTO:
            parti.append("Approfondimento in corso")
        elif velocita < SOGLIA_BRUSCO:
            parti.append("Transizione graduale")
        else:
            parti.append("Cambio di argomento")

        # Novità del territorio
        if novita > 0.7:
            parti.append("Territorio inesplorato")
        elif novita < 0.2:
            parti.append("Zona familiare")

        # Ritorno
        if e_ritorno:
            parti.append("Ritorno a tema precedente")

        return " — ".join(parti) if parti else "Movimento nel vector space"

    # ── Query sulla traiettoria ──────────────────────────────

    def momentum(self) -> Optional[np.ndarray]:
        """
        Vettore di momentum: direzione media del movimento recente.

        Indica "verso dove sta andando" la conversazione.
        Se le ultime N direzioni convergono, il momentum è forte.
        Se sono sparse, il momentum è debole (cambiamenti caotici).

        Returns:
            Vettore normalizzato L2, o None se non ci sono abbastanza dati.
        """
        if len(self._vettori_direzione) < 2:
            return None

        media = np.stack(list(self._vettori_direzione)).mean(axis=0)
        norma = np.linalg.norm(media)
        if norma < 1e-8:
            return None

        return (media / norma).astype(np.float32)

    def forza_momentum(self) -> float:
        """
        Forza del momentum (0 = nessuna direzione, 1 = direzione chiara).

        Alta = la conversazione si sta muovendo in modo coerente.
        Bassa = cambiamenti di argomento frequenti e dispersivi.
        """
        if len(self._vettori_direzione) < 2:
            return 0.0

        direzioni = np.stack(list(self._vettori_direzione))
        # La forza del momentum è la magnitudine della media
        # Se tutte le direzioni sono uguali → norma = 1.0
        # Se sono sparse → norma ≈ 0.0
        media = direzioni.mean(axis=0)
        return float(np.linalg.norm(media))

    def velocita_corrente(self) -> float:
        """Velocità dell'ultimo spostamento."""
        if not self._storia:
            return 0.0
        return list(self._storia)[-1].velocita

    def velocita_media(self) -> float:
        """Velocità media recente."""
        return self._calcola_velocita_media()

    def zona_corrente(self) -> Optional[int]:
        """Cluster ID della posizione corrente."""
        if not self._storia:
            return None
        return list(self._storia)[-1].cluster_id

    def in_zona_familiare(self) -> bool:
        """True se siamo in una zona frequentata."""
        cluster_id = self.zona_corrente()
        if cluster_id is None or cluster_id < 0:
            return False
        return self._zone_visitate.get(cluster_id, 0) >= ZONA_FAMILIARE_MIN

    def zone_piu_visitate(self, n: int = 3) -> List[Tuple[int, int]]:
        """
        Cluster più visitati.

        Returns:
            Lista di (cluster_id, n_visite) per visite decrescenti.
        """
        ordinati = sorted(
            self._zone_visitate.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return ordinati[:n]

    def traiettoria_recente(self, n: int = 20) -> List[EventoNavigazione]:
        """Ultimi N eventi nella traiettoria."""
        return list(self._storia)[-n:]

    # ── Contesto per il sistema ──────────────────────────────

    def contesto_per_prompt(self) -> str:
        """
        Genera la descrizione del movimento per il system prompt.

        Traduce la geometria della navigazione in istruzioni
        che il modello può usare naturalmente.
        """
        if not self._storia:
            return "Spazio ancora inesplorato."

        ultimo = list(self._storia)[-1]
        vel_media = self._calcola_velocita_media()
        parti = []

        # Velocità di spostamento
        if vel_media < SOGLIA_LENTO:
            parti.append("La conversazione è in approfondimento")
        elif vel_media < SOGLIA_BRUSCO:
            parti.append("La conversazione si muove fluidamente")
        else:
            parti.append("La conversazione cambia direzione rapidamente")

        # Novità del territorio
        if ultimo.novita > 0.7:
            parti.append("territorio semantico nuovo")
        elif ultimo.novita < 0.2:
            parti.append("territorio familiare e esplorato")

        # Momentum
        forza_m = self.forza_momentum()
        if forza_m > 0.7:
            parti.append("direzione coerente")
        elif forza_m < 0.2 and len(self._storia) > 5:
            parti.append("direzione dispersiva")

        # Ritorno
        if self._n_ritorni > 0 and len(self._storia) > 0:
            ultimi_5 = list(self._storia)[-5:]
            if any(e.novita < 0.2 for e in ultimi_5):
                parti.append("ritorno a temi precedenti")

        return ". ".join(parti).capitalize() + "."

    # ── Statistiche ──────────────────────────────────────────

    def statistiche(self) -> Dict:
        """Statistiche complete della navigazione."""
        return {
            "passi_totali": len(self._storia),
            "distanza_totale": round(self._distanza_totale, 3),
            "distanza_media_per_passo": round(
                self._distanza_totale / max(1, len(self._storia)), 3),
            "velocita_corrente": round(self.velocita_corrente(), 3),
            "velocita_media": round(self.velocita_media(), 3),
            "n_cambi_bruschi": self._n_cambi_bruschi,
            "n_ritorni": self._n_ritorni,
            "n_zone_visitate": len(self._zone_visitate),
            "n_zone_casa": len(self._zone_casa),
            "in_zona_familiare": self.in_zona_familiare(),
            "forza_momentum": round(self.forza_momentum(), 3),
            "avvio": self._timestamp_avvio,
        }

    def __repr__(self) -> str:
        return (f"NavigatoreSpaziale(passi={len(self._storia)}, "
                f"vel={self.velocita_corrente():.3f}, "
                f"zone={len(self._zone_visitate)})")


# ══════════════════════════════════════════════════════════════════
# ANALISI MOVIMENTO
# ══════════════════════════════════════════════════════════════════

@dataclass
class AnalisiMovimento:
    """
    Risultato dell'analisi di un singolo spostamento.

    Restituito da NavigatoreSpaziale.aggiorna().
    """
    velocita: float
    tipo_movimento: str                # 'stazionario', 'fluido', 'brusco'
    novita: float
    e_ritorno: bool
    momentum: Optional[np.ndarray]
    interpretazione: str

    @property
    def e_cambio_argomento(self) -> bool:
        return self.tipo_movimento == "brusco"

    @property
    def e_approfondimento(self) -> bool:
        return self.tipo_movimento == "stazionario"

    def __repr__(self) -> str:
        return (f"AnalisiMovimento({self.tipo_movimento}, "
                f"vel={self.velocita:.3f}, "
                f"novita={self.novita:.3f}, "
                f"ritorno={self.e_ritorno})")
