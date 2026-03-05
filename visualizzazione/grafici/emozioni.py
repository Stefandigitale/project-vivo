"""
GRAFICI/EMOZIONI — Timeline della valenza emotiva.

Mostra l'andamento della valenza (positivo/negativo) e dell'intensità
nel tempo, messaggio per messaggio.

Il grafico:
  - Asse X: sequenza messaggi (dal più vecchio al più recente)
  - Asse Y: valenza (-1 = negativo, 0 = neutro, +1 = positivo)
  - Barre colorate: verde positivo, rosso negativo, grigio neutro
  - Linea zero: asse di neutralità emotiva
  - Sparkline intensità: sotto le barre, mostra l'intensità

La descrizione interpreta il trend emotivo della conversazione:
  - Sta migliorando o peggiorando?
  - Ci sono picchi negativi recenti?
  - Come si confronta l'inizio con la fine?
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from rich.text import Text
from rich.console import RenderableType

from terminale_vivo.visualizzazione.grafici.base import (
    GraficoBase, SPARK,
    COLORE_POSITIVO, COLORE_NEGATIVO, COLORE_NEUTRO_GRIGIO,
)

LARGHEZZA_PLOT = 58
ALTEZZA_SOPRA = 6    # Righe per valenza positiva
ALTEZZA_SOTTO = 6    # Righe per valenza negativa


class GraficoEmozioni(GraficoBase):
    """
    Timeline della valenza emotiva della conversazione.

    Uso:
        grafico = GraficoEmozioni(valenze=[(0.3, 0.5), (-0.1, 0.2), ...])
        # valenze: Lista di (valenza, intensità)
    """

    def __init__(self, valenze: List[Tuple[float, float]] = None):
        """
        Args:
            valenze: Lista di (valenza, intensità) per ogni messaggio.
                     valenza ∈ [-1, 1], intensità ∈ [0, 1].
        """
        self._valenze = valenze or []

    @property
    def titolo(self) -> str:
        return "Emozioni — Timeline Valenza"

    def render(self) -> RenderableType:
        if not self._valenze:
            return Text("  [nessun dato emotivo disponibile]", style="dim")

        # Campiona se troppi punti
        dati = self._campiona(self._valenze, LARGHEZZA_PLOT - 4)

        n = len(dati)
        altezza_totale = ALTEZZA_SOPRA + ALTEZZA_SOTTO + 1  # +1 per asse zero

        testo = Text()

        # Header
        testo.append("  +1.0 ┤", style="dim")
        testo.append("\n")

        # Righe della griglia
        for r in range(altezza_totale):
            # Label asse Y
            if r == 0:
                label = "      "
            elif r == ALTEZZA_SOPRA:
                label = "   0  │"
            elif r == altezza_totale - 1:
                label = "  -1  "
            else:
                label = "      "

            testo.append(label, style="dim")

            for i, (valenza, intensita) in enumerate(dati):
                char, colore = self._cella(valenza, intensita, r)
                testo.append(char, style=colore)

            testo.append("\n")

        # Asse X
        testo.append("       └" + "─" * n + "\n", style="dim")

        # Sparkline intensità
        testo.append("  int  ", style="dim")
        for valenza, intensita in dati:
            char = SPARK[min(len(SPARK) - 1, int(intensita * len(SPARK)))]
            testo.append(char, style="dim yellow")
        testo.append("\n")

        # Labels asse X
        testo.append("       ")
        if n > 0:
            testo.append("◄ ", style="dim")
            testo.append("passato", style="dim")
            testo.append(" " * max(0, n - 20))
            testo.append("presente ►\n", style="dim")

        return testo

    def descrizione(self) -> str:
        if not self._valenze:
            return "Nessun dato emotivo registrato."

        valenze = [v for v, _ in self._valenze]
        media = sum(valenze) / len(valenze)

        # Trend: confronta prima metà con seconda
        meta = len(valenze) // 2
        if meta > 0:
            prima_meta = sum(valenze[:meta]) / meta
            seconda_meta = sum(valenze[meta:]) / len(valenze[meta:])
            trend = seconda_meta - prima_meta
        else:
            trend = 0.0

        # Picchi negativi recenti
        recenti = valenze[-5:] if len(valenze) >= 5 else valenze
        picco_neg_recente = min(recenti) if recenti else 0.0

        parti = []

        if media > 0.3:
            parti.append("Il tono della conversazione è prevalentemente positivo.")
        elif media < -0.2:
            parti.append("Il tono della conversazione è prevalentemente critico o problematico.")
        else:
            parti.append("Il tono della conversazione è neutro.")

        if trend > 0.2:
            parti.append("Il mood sta migliorando nel corso della sessione.")
        elif trend < -0.2:
            parti.append("Il mood si è abbassato rispetto all'inizio.")

        if picco_neg_recente < -0.5:
            parti.append("C'è stato un picco negativo recente — possibile frustrazione o problema urgente.")

        return " ".join(parti)

    def _cella(
        self,
        valenza: float,
        intensita: float,
        riga: int,
    ) -> Tuple[str, str]:
        """
        Restituisce (carattere, colore) per una cella della griglia.

        La griglia ha ALTEZZA_SOPRA righe positive + 1 riga zero + ALTEZZA_SOTTO righe negative.
        riga 0 = top (positivo), riga ALTEZZA_SOPRA = zero, riga altezza-1 = bottom (negativo)
        """
        # Altezza della barra in righe
        altezza_totale = ALTEZZA_SOPRA + ALTEZZA_SOTTO + 1

        if valenza >= 0:
            # Barra positiva: riempie le righe dall'asse zero verso l'alto
            n_righe_piene = int(valenza * ALTEZZA_SOPRA)
            riga_inizio = ALTEZZA_SOPRA - n_righe_piene  # riga dove la barra inizia
            if riga < ALTEZZA_SOPRA and riga >= riga_inizio:
                # Carattere barra con intensità
                char = "█" if intensita > 0.5 else "▒"
                return char, COLORE_POSITIVO
            elif riga == ALTEZZA_SOPRA:
                return "│", "dim"
            else:
                return " ", ""
        else:
            # Barra negativa: riempie le righe dall'asse zero verso il basso
            n_righe_piene = int(abs(valenza) * ALTEZZA_SOTTO)
            riga_fine = ALTEZZA_SOPRA + 1 + n_righe_piene
            if riga > ALTEZZA_SOPRA and riga <= ALTEZZA_SOPRA + n_righe_piene:
                char = "█" if intensita > 0.5 else "▒"
                return char, COLORE_NEGATIVO
            elif riga == ALTEZZA_SOPRA:
                return "│", "dim"
            else:
                return " ", ""

    @staticmethod
    def _campiona(dati: List, n_max: int) -> List:
        """Campiona una lista a massimo n_max elementi (stride fisso)."""
        if len(dati) <= n_max:
            return dati
        stride = len(dati) / n_max
        return [dati[int(i * stride)] for i in range(n_max)]
