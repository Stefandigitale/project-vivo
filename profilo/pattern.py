"""
PROFILO/PATTERN — Rilevamento pattern comunicativi.

I pattern sono le costanti nel comportamento dell'utente:
  - Come scrive (lunghezza messaggi, punteggiatura, emoji)
  - Quando scrive (ore del giorno, frequenza)
  - Come esprime emozioni (diretto, indiretto, ironico)
  - Quali domande fa (tecnico, filosofico, pratico)
  - Come risponde alle proposte (accetta, rifiuta, modifica)
  - A che velocità risponde

Questi pattern emergono dall'osservazione delle conversazioni
e vengono usati dal sistema per adattare il tono e lo stile.

Esempio:
  "L'utente tende a mandare messaggi brevi (media 12 parole),
  risponde velocemente (<30 sec), usa domande aperte,
  preferisce risposte concise, scrive di sera (18-23h)"

Questo permette al modello di calibrarsi:
  - Non fare risposte lunghe se l'utente scrive breve
  - Non usare un tono formale se l'utente è informale
  - Essere più conciso la sera quando l'utente è probabilmente stanco
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class PatternComunicativo:
    """Un singolo pattern osservato nel comportamento dell'utente."""
    tipo: str
    valore: str
    confidenza: float              # 0.0-1.0
    osservazioni: int = 1
    primo_rilevamento: str = field(default_factory=lambda: datetime.now().isoformat())

    def __repr__(self) -> str:
        return f"Pattern({self.tipo!r}: {self.valore!r}, conf={self.confidenza:.2f})"


@dataclass
class AnalisiMessaggio:
    """Analisi di un singolo messaggio."""
    n_parole: int
    n_caratteri: int
    n_domande: int
    n_esclamazioni: int
    contiene_codice: bool
    tono_stimato: str              # 'formale', 'informale', 'tecnico', 'emotivo'
    urgenza: float                 # 0.0-1.0
    complessita: float             # 0.0-1.0 (linguaggio semplice vs complesso)
    ora: int                       # 0-23
    giorno_settimana: int          # 0=lunedì, 6=domenica


# ══════════════════════════════════════════════════════════════════
# ANALISTA PATTERN
# ══════════════════════════════════════════════════════════════════

class AnalistaPattern:
    """
    Rileva e traccia i pattern comunicativi dell'utente.

    Analizza ogni messaggio e aggiorna le statistiche aggregate.
    I pattern vengono usati per adattare il comportamento del modello.

    Uso:
        analista = AnalistaPattern(db=db)
        analista.carica_da_db()
        analista.analizza_messaggio("ciao, come stai? ho un problema con asyncio")
        pattern = analista.pattern_correnti()
        adattamento = analista.suggerisci_adattamento()
    """

    def __init__(self, db=None):
        self._db = db

        # Statistiche aggregate
        self._lunghezze_messaggi: List[int] = []
        self._ore_attivita: List[int] = []
        self._tipi_domande: Counter = Counter()
        self._argomenti_frequenti: Counter = Counter()
        self._n_messaggi_analizzati: int = 0

        # Pattern rilevati (tipo → valore e confidenza)
        self._pattern: Dict[str, PatternComunicativo] = {}

    # ── Caricamento ──────────────────────────────────────────

    def carica_da_db(self) -> int:
        """Carica i pattern dal DB."""
        if not self._db:
            return 0

        rows = self._db.carica_pattern()
        for tipo, valore, confidenza, osservazioni in rows:
            self._pattern[tipo] = PatternComunicativo(
                tipo=tipo,
                valore=valore,
                confidenza=confidenza,
                osservazioni=osservazioni,
            )
        return len(rows)

    # ── Analisi messaggio ────────────────────────────────────

    def analizza_messaggio(
        self,
        testo: str,
        timestamp: str = None,
    ) -> AnalisiMessaggio:
        """
        Analizza un messaggio e aggiorna le statistiche.

        Args:
            testo:     Testo del messaggio.
            timestamp: ISO timestamp (default: adesso).

        Returns:
            AnalisiMessaggio con le metriche rilevate.
        """
        ts = datetime.now() if not timestamp else self._parse_ts(timestamp)

        parole = testo.split()
        n_parole = len(parole)
        n_caratteri = len(testo)

        analisi = AnalisiMessaggio(
            n_parole=n_parole,
            n_caratteri=n_caratteri,
            n_domande=testo.count("?"),
            n_esclamazioni=testo.count("!"),
            contiene_codice=self._contiene_codice(testo),
            tono_stimato=self._stima_tono(testo),
            urgenza=self._stima_urgenza(testo),
            complessita=self._stima_complessita(testo, parole),
            ora=ts.hour,
            giorno_settimana=ts.weekday(),
        )

        # Aggiorna statistiche
        self._lunghezze_messaggi.append(n_parole)
        self._ore_attivita.append(ts.hour)
        self._n_messaggi_analizzati += 1

        # Aggiorna argomenti
        argomenti = self._estrai_argomenti(testo)
        self._argomenti_frequenti.update(argomenti)

        # Aggiorna pattern rilevati
        self._aggiorna_pattern(analisi)

        # Persisti ogni N messaggi
        if self._n_messaggi_analizzati % 5 == 0:
            self._persisti_pattern()

        return analisi

    def analizza_storico(self, messaggi: List[Tuple[str, str]]) -> int:
        """
        Analizza uno storico di messaggi passati.

        Args:
            messaggi: Lista di (testo, timestamp).

        Returns:
            Numero di messaggi analizzati.
        """
        n = 0
        for testo, ts in messaggi:
            self.analizza_messaggio(testo, ts)
            n += 1
        return n

    # ── Pattern correnti ─────────────────────────────────────

    def pattern_correnti(self, min_confidenza: float = 0.4) -> List[PatternComunicativo]:
        """
        Restituisce i pattern attivi (confidenza > soglia).

        Returns:
            Lista di PatternComunicativo ordinata per confidenza.
        """
        attivi = [p for p in self._pattern.values() if p.confidenza >= min_confidenza]
        return sorted(attivi, key=lambda p: p.confidenza, reverse=True)

    def lunghezza_media_messaggi(self) -> float:
        """Lunghezza media dei messaggi in parole."""
        if not self._lunghezze_messaggi:
            return 0.0
        return sum(self._lunghezze_messaggi) / len(self._lunghezze_messaggi)

    def ora_tipica_attivita(self) -> Optional[int]:
        """Ora del giorno in cui l'utente è più attivo."""
        if not self._ore_attivita:
            return None
        return Counter(self._ore_attivita).most_common(1)[0][0]

    def argomenti_dominanti(self, n: int = 5) -> List[Tuple[str, int]]:
        """Argomenti più discussi."""
        return self._argomenti_frequenti.most_common(n)

    def stile_comunicativo(self) -> str:
        """
        Descrizione dello stile comunicativo dell'utente.

        Utile per il system prompt: dice al modello come adattarsi.
        """
        if self._n_messaggi_analizzati < 3:
            return "stile non ancora rilevato"

        parti = []

        # Lunghezza messaggi
        media = self.lunghezza_media_messaggi()
        if media < 10:
            parti.append("messaggi brevi e diretti")
        elif media < 30:
            parti.append("messaggi di lunghezza media")
        else:
            parti.append("messaggi elaborati e dettagliati")

        # Domande
        dom_freq = self._calcola_frequenza_domande()
        if dom_freq > 0.5:
            parti.append("molte domande, stile curioso/esplorativo")
        elif dom_freq < 0.1:
            parti.append("prevalentemente affermativo")

        # Ora attività
        ora = self.ora_tipica_attivita()
        if ora is not None:
            if 6 <= ora < 12:
                parti.append("attivo di mattina")
            elif 12 <= ora < 18:
                parti.append("attivo di pomeriggio")
            elif 18 <= ora < 23:
                parti.append("attivo di sera")
            else:
                parti.append("attivo di notte")

        # Pattern rilevati
        p_tono = self._pattern.get("tono")
        if p_tono and p_tono.confidenza > 0.5:
            parti.append(f"tono {p_tono.valore}")

        return "; ".join(parti) if parti else "stile conversazionale standard"

    def suggerisci_adattamento(self) -> str:
        """
        Genera suggerimenti per adattare il comportamento del modello.

        Usato nel system prompt per istruire il modello.
        """
        if self._n_messaggi_analizzati < 5:
            return ""

        suggerimenti = []

        # Lunghezza risposta
        media = self.lunghezza_media_messaggi()
        if media < 8:
            suggerimenti.append("rispondi brevemente (l'utente scrive poco)")
        elif media > 50:
            suggerimenti.append("puoi rispondere in dettaglio (l'utente apprezza i dettagli)")

        # Ora attività
        ora = self.ora_tipica_attivita()
        if ora is not None and 21 <= ora <= 23:
            suggerimenti.append("è tardi, tieni le risposte concise")

        # Domande
        if self._calcola_frequenza_domande() > 0.6:
            suggerimenti.append("l'utente fa molte domande — rispondi e poi chiedi")

        return "; ".join(suggerimenti)

    # ── Internals ────────────────────────────────────────────

    def _aggiorna_pattern(self, analisi: AnalisiMessaggio) -> None:
        """Aggiorna i pattern rilevati con i dati dell'analisi corrente."""
        n = self._n_messaggi_analizzati

        # Pattern: lunghezza messaggi
        media = self.lunghezza_media_messaggi()
        if n >= 3:
            if media < 10:
                valore_lungh = "brevi"
            elif media < 30:
                valore_lungh = "medi"
            else:
                valore_lungh = "lunghi"
            confidenza_lungh = min(0.95, 0.3 + n * 0.05)
            self._aggiorna_singolo_pattern("lunghezza_messaggi", valore_lungh, confidenza_lungh)

        # Pattern: tono
        if analisi.tono_stimato:
            self._aggiorna_singolo_pattern("tono", analisi.tono_stimato, 0.6)

        # Pattern: usa codice
        if analisi.contiene_codice:
            self._aggiorna_singolo_pattern("usa_codice", "sì", 0.8)

        # Pattern: ora preferita
        ora = self.ora_tipica_attivita()
        if ora is not None and n >= 5:
            if 6 <= ora < 12:
                fascia = "mattina"
            elif 12 <= ora < 18:
                fascia = "pomeriggio"
            elif 18 <= ora < 23:
                fascia = "sera"
            else:
                fascia = "notte"
            self._aggiorna_singolo_pattern("fascia_oraria", fascia, min(0.9, 0.4 + n * 0.03))

    def _aggiorna_singolo_pattern(self, tipo: str, valore: str, confidenza: float) -> None:
        """Aggiorna o crea un singolo pattern."""
        if tipo in self._pattern:
            p = self._pattern[tipo]
            # Se il valore cambia, abbassa la confidenza
            if p.valore != valore:
                p.confidenza *= 0.7
                p.valore = valore
            else:
                p.confidenza = min(0.95, (p.confidenza + confidenza) / 2)
            p.osservazioni += 1
        else:
            self._pattern[tipo] = PatternComunicativo(
                tipo=tipo, valore=valore, confidenza=confidenza
            )

    def _calcola_frequenza_domande(self) -> float:
        """Frequenza di messaggi con almeno una domanda."""
        if self._n_messaggi_analizzati == 0:
            return 0.0
        n_domande = self._tipi_domande.get("domanda_generica", 0)
        return n_domande / self._n_messaggi_analizzati

    def _stima_tono(self, testo: str) -> str:
        """Stima il tono del messaggio."""
        t = testo.lower()
        parole = set(t.split())

        parole_tecniche = {"api", "codice", "funzione", "classe", "modello", "database",
                          "async", "await", "python", "git", "docker", "deploy"}
        parole_emotive = {"mi sento", "sono triste", "sono felice", "amo", "odio",
                         "bello", "brutto", "mi piace", "stanco"}
        parole_formali = {"gentilmente", "cortesemente", "saluti", "cordiali"}

        if parole & parole_tecniche:
            return "tecnico"
        elif any(e in t for e in parole_emotive):
            return "emotivo"
        elif parole & parole_formali:
            return "formale"
        else:
            return "informale"

    def _stima_urgenza(self, testo: str) -> float:
        """Stima l'urgenza del messaggio (0.0-1.0)."""
        t = testo.lower()
        segnali_urgenza = ["urgente", "subito", "adesso", "asap", "help", "aiuto",
                          "non funziona", "bloccato", "emergenza", "!!", "???"]
        score = sum(1 for s in segnali_urgenza if s in t)
        return min(1.0, score * 0.25)

    def _stima_complessita(self, testo: str, parole: List[str]) -> float:
        """Stima la complessità linguistica (0=semplice, 1=complesso)."""
        if not parole:
            return 0.0
        lunghezza_media_parole = sum(len(p) for p in parole) / len(parole)
        # Parole > 7 caratteri suggeriscono complessità
        return min(1.0, (lunghezza_media_parole - 4) / 6)

    def _contiene_codice(self, testo: str) -> bool:
        """True se il messaggio contiene codice."""
        indicatori = ["```", "def ", "class ", "import ", "from ", "->", "return ",
                     "for ", "while ", "if ", "lambda ", "async ", "await "]
        return any(ind in testo for ind in indicatori)

    def _estrai_argomenti(self, testo: str) -> List[str]:
        """Estrae argomenti/topic dal testo."""
        from terminale_vivo.vettori.embedding import STOPWORDS
        parole = [
            p.strip(".,;:!?").lower()
            for p in testo.split()
            if len(p) >= 5 and p.lower() not in STOPWORDS
        ]
        return parole[:5]

    def _parse_ts(self, ts: str) -> datetime:
        """Parsa un timestamp ISO."""
        try:
            return datetime.fromisoformat(ts)
        except (ValueError, TypeError):
            return datetime.now()

    def _persisti_pattern(self) -> None:
        """Salva i pattern nel DB."""
        if not self._db:
            return
        for tipo, p in self._pattern.items():
            self._db.salva_pattern(tipo, p.valore, p.confidenza)

    def statistiche(self) -> Dict:
        """Statistiche dell'analista."""
        return {
            "n_messaggi_analizzati": self._n_messaggi_analizzati,
            "lunghezza_media": round(self.lunghezza_media_messaggi(), 1),
            "ora_tipica": self.ora_tipica_attivita(),
            "n_pattern": len(self._pattern),
            "top_argomenti": self._argomenti_frequenti.most_common(3),
        }
