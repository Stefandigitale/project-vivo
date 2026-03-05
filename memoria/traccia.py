"""
MEMORIA/TRACCIA — Ogni memoria come oggetto vettoriale.

Una traccia di memoria non è solo testo salvato.
È un oggetto vivente con:
  - Una posizione nello spazio vettoriale (dove vive concettualmente)
  - Un'importanza che riflette quanto vale la pena ricordarlo
  - Una valenza emotiva che colora il ricordo
  - Un decadimento temporale (la curva di Ebbinghaus)
  - Un contatore di accessi (le cose ricordate spesso si rafforzano)

La curva di Ebbinghaus:
  Hermann Ebbinghaus scoprì nel 1885 che la memoria decade
  esponenzialmente nel tempo, ma si rafforza con la ripetizione.
  Formula: forza(t) = importanza * e^(-t / tau)
  dove tau dipende dal tipo di memoria:
    - Chat recente:    tau = 24 ore (decade velocemente)
    - Fatto importante: tau = 720 ore (dura mesi)
    - Evento emotivo:   tau proporzionale all'intensità emotiva

  Ogni volta che una traccia viene acceduta, tau aumenta
  (spaced repetition — come il cervello consolida).

Il sistema non "dimentica" mai completamente — le tracce
con forza < SOGLIA_DIMENTICANZA non vengono recuperate attivamente
ma restano nel DB e possono essere recuperate con query esplicita.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

# Tau di decadimento per tipo (in ore)
TAU_PER_TIPO = {
    "chat":       24.0,      # Conversazione normale: 1 giorno
    "pensiero":   48.0,      # Pensiero spontaneo: 2 giorni
    "ricordo":    720.0,     # Ricordo consolidato: 30 giorni
    "fatto":      2160.0,    # Fatto importante: 90 giorni
    "emozione":   168.0,     # Evento emotivo: 1 settimana (modulato da intensità)
    "default":    72.0,      # Default: 3 giorni
}

# Bonus tau per ogni accesso (spaced repetition)
TAU_BONUS_PER_ACCESSO = 12.0    # ore aggiuntive di vita per ogni volta che viene ricordata

# Sotto questa soglia, la traccia è "dimenticata" (non recuperata attivamente)
SOGLIA_DIMENTICANZA = 0.05

# Importanza minima per essere considerata nel recupero
IMPORTANZA_MINIMA = 0.1


# ══════════════════════════════════════════════════════════════════
# TRACCIA DI MEMORIA
# ══════════════════════════════════════════════════════════════════

@dataclass
class TracciaMemoria:
    """
    Una singola traccia di memoria nel vector space.

    La forza della traccia è dinamica: decresce nel tempo
    secondo la curva di Ebbinghaus ma aumenta ogni volta
    che viene acceduta (spaced repetition).

    Attributi:
        id:              ID univoco (dal DB).
        testo:           Contenuto testuale della memoria.
        vettore:         Posizione nello spazio vettoriale.
        tipo:            Tipo di memoria (chat, ricordo, fatto, emozione, pensiero).
        importanza:      Importanza iniziale (0.0-1.0).
        valenza:         Tono emotivo (-1.0 a +1.0).
        timestamp:       Quando è stata creata.
        accessi:         Numero di volte che è stata recuperata.
        tau_ore:         Costante di decadimento in ore (maggiore = più duratura).
        metadati:        Informazioni aggiuntive libere.
        consolidata:     True se è passata da memoria episodica a semantica.
    """
    id: int
    testo: str
    vettore: np.ndarray
    tipo: str = "chat"
    importanza: float = 0.5
    valenza: float = 0.0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    accessi: int = 0
    tau_ore: float = 0.0              # 0 = usa il default per il tipo
    metadati: Dict = field(default_factory=dict)
    consolidata: bool = False

    def __post_init__(self):
        """Calcola tau_ore se non fornito esplicitamente."""
        if self.tau_ore <= 0:
            self.tau_ore = self._calcola_tau()

    def _calcola_tau(self) -> float:
        """
        Calcola la costante di decadimento in base al tipo e alla valenza.

        Le memorie emotive durano più a lungo (effetto Von Restorff/flashbulb).
        """
        tau_base = TAU_PER_TIPO.get(self.tipo, TAU_PER_TIPO["default"])

        # Le emozioni forti allungano la vita della memoria
        bonus_emotivo = abs(self.valenza) * 24.0  # fino a 24 ore bonus per valenza massima

        # L'alta importanza allunga la vita
        bonus_importanza = self.importanza * 48.0  # fino a 48 ore bonus

        # Ogni accesso pregresso allunga la vita
        bonus_accessi = self.accessi * TAU_BONUS_PER_ACCESSO

        return tau_base + bonus_emotivo + bonus_importanza + bonus_accessi

    # ── Forza della traccia ──────────────────────────────────

    def forza_attuale(self, ora: datetime = None) -> float:
        """
        Forza corrente della traccia secondo la curva di Ebbinghaus.

        Formula: importanza * e^(-delta_ore / tau)

        Args:
            ora: Momento di valutazione. Default: adesso.

        Returns:
            Float 0.0-1.0. 0 = dimenticata, 1 = vivida come appena creata.
        """
        if ora is None:
            ora = datetime.now()

        try:
            ts = datetime.fromisoformat(self.timestamp)
        except (ValueError, TypeError):
            ts = datetime.now()

        delta_ore = max(0.0, (ora - ts).total_seconds() / 3600)
        tau = max(1.0, self.tau_ore)  # tau minimo 1 ora

        forza = self.importanza * math.exp(-delta_ore / tau)
        return max(0.0, min(1.0, forza))

    def e_dimenticata(self, ora: datetime = None) -> bool:
        """True se la forza è scesa sotto la soglia di dimenticanza."""
        return self.forza_attuale(ora) < SOGLIA_DIMENTICANZA

    def ore_rimanenti(self, ora: datetime = None) -> float:
        """
        Ore prima che la traccia scenda sotto la soglia di dimenticanza.

        Utile per decidere quando consolidare (prima che venga dimenticata).
        Formula inversa: t = -tau * ln(soglia / importanza)
        """
        if self.importanza < SOGLIA_DIMENTICANZA:
            return 0.0

        tau = max(1.0, self.tau_ore)
        t_totale = -tau * math.log(SOGLIA_DIMENTICANZA / max(0.001, self.importanza))

        if ora is None:
            ora = datetime.now()

        try:
            ts = datetime.fromisoformat(self.timestamp)
        except (ValueError, TypeError):
            ts = datetime.now()

        delta_ore = (ora - ts).total_seconds() / 3600
        rimanenti = t_totale - delta_ore
        return max(0.0, rimanenti)

    # ── Accesso e rinforzo ───────────────────────────────────

    def registra_accesso(self):
        """
        Registra un accesso a questa traccia.

        Ogni accesso aumenta tau (spaced repetition):
        le cose ricordate spesso restano più a lungo.
        """
        self.accessi += 1
        # Ricalcola tau con il nuovo contatore accessi
        self.tau_ore = self._calcola_tau()

    def rinforza(self, delta_importanza: float = 0.1):
        """
        Rinforza la memoria aumentando l'importanza.

        Chiamare quando la traccia viene recuperata in modo rilevante
        (non solo acceduta ma usata attivamente nel contesto).
        """
        self.importanza = min(1.0, self.importanza + delta_importanza)
        self.tau_ore = self._calcola_tau()

    # ── Similarità ───────────────────────────────────────────

    def similarita_con(self, altro: "TracciaMemoria") -> float:
        """Similarità coseno con un'altra traccia."""
        return float(np.dot(self.vettore, altro.vettore))

    def distanza_da(self, altro: "TracciaMemoria") -> float:
        """Distanza coseno da un'altra traccia (0=identici, 1=opposti)."""
        return 1.0 - self.similarita_con(altro)

    def similarita_con_vettore(self, vettore: np.ndarray) -> float:
        """Similarità coseno con un vettore diretto."""
        return float(np.dot(self.vettore, vettore))

    # ── Score combinato per recupero ────────────────────────

    def score_recupero(self, vettore_query: np.ndarray, ora: datetime = None) -> float:
        """
        Score composito per il recupero semantico.

        Combina:
        - Similarità semantica con la query (peso alto)
        - Forza attuale della traccia (peso medio)
        - Importanza assoluta (peso basso)

        Questo bilancia rilevanza semantica e "freschezza" della memoria.
        Una memoria molto rilevante ma quasi dimenticata viene comunque
        recuperata, ma con score più basso.

        Formula:
            score = sim * 0.6 + forza * 0.3 + importanza * 0.1
        """
        sim = self.similarita_con_vettore(vettore_query)
        if sim < 0:
            sim = 0.0

        forza = self.forza_attuale(ora)

        return sim * 0.6 + forza * 0.3 + self.importanza * 0.1

    # ── Serializzazione ──────────────────────────────────────

    def to_dict(self) -> Dict:
        """Serializza per il DB (senza il vettore — quello va in vettori_spazio)."""
        return {
            "id": self.id,
            "testo": self.testo,
            "tipo": self.tipo,
            "importanza": self.importanza,
            "valenza": self.valenza,
            "timestamp": self.timestamp,
            "accessi": self.accessi,
            "tau_ore": self.tau_ore,
            "consolidata": self.consolidata,
            "metadati": self.metadati,
        }

    @classmethod
    def from_dict(cls, d: Dict, vettore: np.ndarray) -> "TracciaMemoria":
        """Ricostruisce da dict + vettore."""
        return cls(
            id=d["id"],
            testo=d.get("testo", ""),
            vettore=vettore,
            tipo=d.get("tipo", "chat"),
            importanza=d.get("importanza", 0.5),
            valenza=d.get("valenza", 0.0),
            timestamp=d.get("timestamp", datetime.now().isoformat()),
            accessi=d.get("accessi", 0),
            tau_ore=d.get("tau_ore", 0.0),
            consolidata=d.get("consolidata", False),
            metadati=d.get("metadati", {}),
        )

    # ── Display ──────────────────────────────────────────────

    def descrizione_decadimento(self, ora: datetime = None) -> str:
        """Descrizione testuale dello stato di decadimento."""
        forza = self.forza_attuale(ora)
        ore_rim = self.ore_rimanenti(ora)

        if forza > 0.8:
            stato = "vivida"
        elif forza > 0.5:
            stato = "presente"
        elif forza > 0.2:
            stato = "sbiadita"
        elif forza > SOGLIA_DIMENTICANZA:
            stato = "quasi dimenticata"
        else:
            stato = "dimenticata"

        if ore_rim > 720:
            durata = f"dura ancora {ore_rim/720:.0f} mesi"
        elif ore_rim > 24:
            durata = f"dura ancora {ore_rim/24:.0f} giorni"
        elif ore_rim > 0:
            durata = f"dura ancora {ore_rim:.0f} ore"
        else:
            durata = "sotto soglia"

        return f"{stato} (forza={forza:.2f}, {durata}, accessi={self.accessi})"

    def __repr__(self) -> str:
        preview = self.testo[:50].replace("\n", " ")
        return (f"TracciaMemoria(id={self.id}, tipo={self.tipo!r}, "
                f"forza={self.forza_attuale():.2f}, testo={preview!r})")


# ══════════════════════════════════════════════════════════════════
# FACTORY
# ══════════════════════════════════════════════════════════════════

def crea_traccia(
    id: int,
    testo: str,
    vettore: np.ndarray,
    tipo: str = "chat",
    importanza: float = None,
    valenza: float = 0.0,
) -> TracciaMemoria:
    """
    Factory per creare tracce con importanza calcolata automaticamente.

    Se importanza non è fornita, la stima in base al testo:
    - Testi più lunghi tendono ad essere più importanti
    - Testi con domande (?) hanno alta importanza
    - Testi con esclamazioni (!) hanno alta importanza
    - Testi molto brevi hanno importanza bassa
    """
    if importanza is None:
        importanza = _stima_importanza(testo, tipo, valenza)

    return TracciaMemoria(
        id=id,
        testo=testo,
        vettore=vettore,
        tipo=tipo,
        importanza=importanza,
        valenza=valenza,
    )


def _stima_importanza(testo: str, tipo: str, valenza: float) -> float:
    """Stima euristica dell'importanza di un testo."""
    lunghezza = len(testo)
    importanza_base = 0.4

    # Lunghezza
    if lunghezza > 200:
        importanza_base += 0.2
    elif lunghezza > 100:
        importanza_base += 0.1
    elif lunghezza < 20:
        importanza_base -= 0.1

    # Segnali di importanza nel testo
    testo_lower = testo.lower()
    segnali_importanza = [
        "importante", "ricorda", "non dimenticare", "fondamentale",
        "sempre", "mai", "perché", "come mai", "capito",
    ]
    for segnale in segnali_importanza:
        if segnale in testo_lower:
            importanza_base += 0.05

    # Punteggiatura emotiva
    if "?" in testo:
        importanza_base += 0.05
    if "!" in testo:
        importanza_base += 0.05

    # Valenza emotiva forte
    importanza_base += abs(valenza) * 0.2

    # Tipo
    bonus_tipo = {
        "ricordo": 0.2,
        "fatto": 0.3,
        "pensiero": 0.1,
        "chat": 0.0,
    }
    importanza_base += bonus_tipo.get(tipo, 0.0)

    return max(IMPORTANZA_MINIMA, min(1.0, importanza_base))
