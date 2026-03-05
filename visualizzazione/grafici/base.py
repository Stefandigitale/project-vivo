"""
GRAFICI/BASE — Classe base per tutti i widget grafici.

Ogni widget deve implementare:
  - render() → Rich Renderable (Panel, Table, ecc.)
  - descrizione() → str (spiegazione in linguaggio naturale)
  - titolo → str (nome del grafico)

Utilities condivise:
  - _normalizza(valori) → valori in [0, 1]
  - _scala_char(v, chars) → carattere ASCII proporzionale al valore
  - _asse_x(n, larghezza) → labels asse X
  - _colore_valenza(v) → colore Rich per valori -1..+1
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from rich.panel import Panel
from rich.text import Text
from rich.console import RenderableType


# ══════════════════════════════════════════════════════════════════
# COSTANTI CONDIVISE
# ══════════════════════════════════════════════════════════════════

LARGHEZZA_DEFAULT = 60
ALTEZZA_DEFAULT = 15

# Caratteri per barre orizzontali (dal più sottile al più spesso)
BARRE_H = ["▏", "▎", "▍", "▌", "▋", "▊", "▉", "█"]
# Caratteri per sparkline
SPARK = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"]
# Punti per scatter plot
PUNTI_SCATTER = ["·", "○", "◉", "●", "◆", "★"]

# Palette colori Rich
COLORE_POSITIVO = "green"
COLORE_NEUTRO = "cyan"
COLORE_NEGATIVO = "red"
COLORE_NEUTRO_GRIGIO = "dim white"
COLORE_TITOLO = "bold cyan"
COLORE_ETICHETTA = "dim"


# ══════════════════════════════════════════════════════════════════
# CLASSE BASE
# ══════════════════════════════════════════════════════════════════

class GraficoBase(ABC):
    """Interfaccia comune per tutti i widget grafici."""

    @property
    @abstractmethod
    def titolo(self) -> str:
        """Titolo del grafico."""
        ...

    @abstractmethod
    def render(self) -> RenderableType:
        """
        Genera il rendering Rich del grafico.

        Returns:
            Qualsiasi oggetto Rich renderable (Panel, Table, Text, ecc.).
        """
        ...

    @abstractmethod
    def descrizione(self) -> str:
        """
        Descrizione in linguaggio naturale di ciò che il grafico mostra.

        La descrizione deve:
        - Spiegare cosa rappresenta il grafico
        - Interpretare i valori correnti (non solo elencarli)
        - Essere leggibile da chi non ha background tecnico

        Returns:
            Stringa di 1-3 frasi.
        """
        ...

    def render_con_descrizione(self) -> RenderableType:
        """Render del grafico + descrizione in un Panel."""
        from rich.console import Group

        grafico = self.render()
        desc = Text(f"\n{self.descrizione()}", style="italic dim")

        return Panel(
            Group(grafico, desc),
            title=self.titolo,
            border_style="dim cyan",
        )

    # ── Utilità condivise ─────────────────────────────────────

    @staticmethod
    def _normalizza(valori: List[float]) -> List[float]:
        """Normalizza una lista di valori in [0, 1]."""
        if not valori:
            return []
        min_v = min(valori)
        max_v = max(valori)
        if max_v == min_v:
            return [0.5] * len(valori)
        return [(v - min_v) / (max_v - min_v) for v in valori]

    @staticmethod
    def _spark_char(v: float) -> str:
        """Restituisce il carattere sparkline per un valore in [0, 1]."""
        idx = min(len(SPARK) - 1, int(v * len(SPARK)))
        return SPARK[idx]

    @staticmethod
    def _barra(v: float, larghezza: int = 20) -> str:
        """Genera una barra orizzontale di larghezza proporzionale a v ∈ [0,1]."""
        n = int(v * larghezza)
        resto = v * larghezza - n
        barra = "█" * n
        if resto > 0 and n < larghezza:
            barra += BARRE_H[int(resto * len(BARRE_H))]
        barra = barra.ljust(larghezza)
        return barra

    @staticmethod
    def _colore_valenza(v: float) -> str:
        """Colore Rich per un valore di valenza in [-1, 1]."""
        if v > 0.3:
            return COLORE_POSITIVO
        elif v < -0.3:
            return COLORE_NEGATIVO
        return COLORE_NEUTRO

    @staticmethod
    def _colore_intensita(v: float) -> str:
        """Colore Rich per un valore di intensità in [0, 1]."""
        if v > 0.7:
            return "bold yellow"
        elif v > 0.4:
            return "yellow"
        return "dim white"

    @staticmethod
    def _tronca(s: str, n: int) -> str:
        """Tronca una stringa a n caratteri con '…'."""
        return s if len(s) <= n else s[:n - 1] + "…"

    @staticmethod
    def _griglia_vuota(larghezza: int, altezza: int) -> List[List[str]]:
        """Crea una griglia vuota di caratteri spazio."""
        return [[" "] * larghezza for _ in range(altezza)]

    @staticmethod
    def _griglia_a_testo(griglia: List[List[str]]) -> str:
        """Converte una griglia di caratteri in stringa multilinea."""
        return "\n".join("".join(riga) for riga in griglia)
