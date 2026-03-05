"""
GRAFICI/PROFILO — Visualizzazione del grafo relazionale dell'utente.

Mostra il grafo del profilo utente: nodi = concetti, archi = relazioni.
Usato il layout a stella/radiale: i concetti più importanti al centro.

Il grafico:
  - Nodi centrali (peso > 0.7): cerchio doppio ◉
  - Nodi medi (peso 0.4-0.7): cerchio pieno ●
  - Nodi periferici (peso < 0.4): punto ·
  - Relazioni visualizzate come linee ASCII tra i nodi
  - Label del nodo accanto al simbolo

In alternativa (layout tabellare per semplicità):
  Top concetti ordinati per peso + tipo relazione dominante.
  Più leggibile su terminale stretto.

La descrizione dice chi è l'utente secondo il suo profilo:
  interessi dominanti, stile, pattern rilevati.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from rich.table import Table
from rich.text import Text
from rich.panel import Panel
from rich.console import RenderableType

from terminale_vivo.visualizzazione.grafici.base import (
    GraficoBase, COLORE_POSITIVO, COLORE_NEUTRO,
    COLORE_NEGATIVO, COLORE_TITOLO,
)

MAX_NODI_VISUALIZZATI = 15
COLORI_CATEGORIA = {
    "interesse": "cyan",
    "identita": "bold white",
    "abitudine": "yellow",
    "avversione": "red",
    "tecnico": "blue",
    "generico": "dim white",
}


class GraficoProfilo(GraficoBase):
    """
    Visualizzazione del grafo profilo utente.

    Layout tabellare: top concetti con peso, categoria e relazioni.

    Uso:
        grafico = GraficoProfilo(grafo=grafo_profilo, analista=analista)
        console.print(grafico.render_con_descrizione())
    """

    def __init__(self, grafo=None, analista=None, evoluzione=None):
        self._grafo = grafo
        self._analista = analista
        self._evoluzione = evoluzione

    @property
    def titolo(self) -> str:
        return "Profilo Utente — Grafo Relazionale"

    def render(self) -> RenderableType:
        nodi = self._estrai_nodi()

        if not nodi:
            return Text("  [profilo vuoto — nessun dato ancora]", style="dim")

        # Tabella principale: top concetti
        tabella = Table(
            show_header=True,
            header_style="dim cyan",
            border_style="dim",
            expand=False,
        )
        tabella.add_column("Concetto", style="bold", max_width=22)
        tabella.add_column("Peso", justify="right", width=6)
        tabella.add_column("Cat.", width=12)
        tabella.add_column("Relazioni", style="dim", max_width=25)

        for label, peso, categoria, relazioni in nodi[:MAX_NODI_VISUALIZZATI]:
            # Barra del peso
            barra = self._barra(min(1.0, peso / 2.0), larghezza=8)
            colore_cat = COLORI_CATEGORIA.get(categoria, "dim white")

            tabella.add_row(
                label,
                f"[{colore_cat}]{barra}[/]",
                f"[{colore_cat}]{categoria}[/]",
                ", ".join(relazioni[:3]) if relazioni else "—",
            )

        # Panel con pattern comunicativi
        from rich.console import Group
        pattern_text = self._render_pattern()

        return Group(tabella, Text(""), pattern_text)

    def descrizione(self) -> str:
        nodi = self._estrai_nodi()

        if not nodi:
            return "Profilo vuoto — l'utente non ha ancora abbastanza interazioni per costruire un profilo."

        # Concetti più importanti
        top = [label for label, _, _, _ in nodi[:3]]

        parti = []
        if top:
            parti.append(f"Gli interessi dominanti dell'utente sono: {', '.join(top)}.")

        # Stile dal pattern analyst
        if self._analista:
            try:
                stile = self._analista.stile_comunicativo()
                if stile and "non ancora" not in stile:
                    parti.append(f"Stile comunicativo: {stile}.")
            except Exception:
                pass

        # Tendenze dall'evoluzione
        if self._evoluzione:
            try:
                n_snap = self._evoluzione.n_snapshots()
                if n_snap >= 3:
                    tendenze = self._evoluzione.tendenze()
                    if tendenze and "insufficienti" not in tendenze:
                        parti.append(f"Tendenze recenti: {tendenze}.")
            except Exception:
                pass

        return " ".join(parti) if parti else "Il profilo è in costruzione."

    def _estrai_nodi(self) -> List[Tuple[str, float, str, List[str]]]:
        """Estrae nodi dal grafo nel formato (label, peso, categoria, relazioni)."""
        if not self._grafo:
            return []

        risultati = []
        try:
            # Nodi dal grafo
            nodi = getattr(self._grafo, "_nodi", {})
            relazioni_raw = getattr(self._grafo, "_relazioni", [])

            # Mappa: nodo → relazioni
            rel_per_nodo: Dict[str, List[str]] = {}
            for rel in relazioni_raw:
                sog = getattr(rel, "soggetto", None)
                ogg = getattr(rel, "oggetto", None)
                tipo = getattr(rel, "tipo", "")
                if sog:
                    rel_per_nodo.setdefault(sog, []).append(f"→{ogg}" if ogg else tipo)

            for label, nodo in nodi.items():
                peso = getattr(nodo, "peso", 0.5)
                categoria = getattr(nodo, "categoria", "generico")
                relazioni = rel_per_nodo.get(label, [])
                risultati.append((label, peso, categoria, relazioni))

            # Ordina per peso
            risultati.sort(key=lambda x: x[1], reverse=True)

        except Exception:
            # Fallback: usa a_dict_flat()
            try:
                flat = self._grafo.a_dict_flat()
                for k, v in sorted(flat.items(), key=lambda x: x[1], reverse=True):
                    risultati.append((k, v, "generico", []))
            except Exception:
                pass

        return risultati

    def _render_pattern(self) -> RenderableType:
        """Render dei pattern comunicativi rilevati."""
        if not self._analista:
            return Text("")

        try:
            pattern = self._analista.pattern_correnti(min_confidenza=0.35)
            if not pattern:
                return Text("")

            testo = Text("  Pattern: ", style="dim")
            for p in pattern[:5]:
                conf_bar = "█" * int(p.confidenza * 5)
                testo.append(f"{p.tipo}={p.valore} [{conf_bar}]  ", style="dim cyan")
            return testo
        except Exception:
            return Text("")
