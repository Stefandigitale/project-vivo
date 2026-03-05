"""VISUALIZZAZIONE/DASHBOARD — Dashboard completa del sistema."""
from __future__ import annotations
from typing import Any, Optional

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.columns import Columns

from terminale_vivo.visualizzazione.grafici.posizione import GraficoPosizioneVettoriale
from terminale_vivo.visualizzazione.grafici.memoria import GraficoMemoria
from terminale_vivo.visualizzazione.grafici.emozioni import GraficoEmozioni
from terminale_vivo.visualizzazione.grafici.profilo import GraficoProfilo
from terminale_vivo.visualizzazione.grafici.cluster import GraficoCluster
from terminale_vivo.visualizzazione.grafici.movimento import GraficoMovimento
from terminale_vivo.visualizzazione.descrizioni import GeneratoreDescrizioni


class Dashboard:
    """
    Dashboard completa del sistema cognitivo.

    Comandi terminale:
      /dashboard  → vista completa
      /mappa      → solo spazio vettoriale
      /memoria    → solo curva memoria
      /profilo    → solo profilo utente
      /stato      → stato cognitivo corrente
    """

    def __init__(
        self,
        spazio=None,
        navigatore=None,
        recuperatore=None,
        cluster_engine=None,
        grafo=None,
        analista=None,
        evoluzione=None,
        loop_cognitivo=None,
    ):
        self._spazio = spazio
        self._nav = navigatore
        self._rec = recuperatore
        self._cluster = cluster_engine
        self._grafo = grafo
        self._analista = analista
        self._evoluzione = evoluzione
        self._loop = loop_cognitivo
        self._gen = GeneratoreDescrizioni()
        self._console = Console()

    # ── Viste principali ──────────────────────────────────────

    def mostra_dashboard(self) -> None:
        """Vista completa."""
        self._console.print(self._panel_stato())
        self._console.print(self._panel_spazio())
        self._console.print(self._panel_profilo())

    def mostra_mappa(self) -> None:
        g = GraficoPosizioneVettoriale(spazio=self._spazio)
        self._console.print(g.render_con_descrizione())

    def mostra_memoria(self) -> None:
        tracce = self._carica_tracce()
        g = GraficoMemoria(tracce=tracce)
        self._console.print(g.render_con_descrizione())

    def mostra_profilo(self) -> None:
        g = GraficoProfilo(
            grafo=self._grafo,
            analista=self._analista,
            evoluzione=self._evoluzione,
        )
        self._console.print(g.render_con_descrizione())

    def mostra_stato(self) -> None:
        self._console.print(self._panel_stato())

    def mostra_cluster(self) -> None:
        g = GraficoCluster(cluster_engine=self._cluster, spazio=self._spazio)
        self._console.print(g.render_con_descrizione())

    def mostra_movimento(self) -> None:
        g = GraficoMovimento(navigatore=self._nav, spazio=self._spazio)
        self._console.print(g.render_con_descrizione())

    # ── Panel interni ─────────────────────────────────────────

    def _panel_stato(self):
        stato = None
        if self._loop:
            stato = self._loop.ultimo_stato()

        t = Table.grid(padding=(0, 2))
        t.add_column(style="dim cyan")
        t.add_column()

        if stato:
            t.add_row("modalità", stato.modalita.value)
            t.add_row("velocità", f"{stato.velocita:.2f}")
            t.add_row("valenza zona", f"{stato.valenza_zona:+.2f}")
            t.add_row("messaggi analizzati", str(stato.messaggi_analizzati))
            if stato.stile_comunicativo:
                t.add_row("stile", stato.stile_comunicativo)
        else:
            if self._spazio:
                try:
                    n = self._spazio._indice.n_vettori() if hasattr(self._spazio, "_indice") else "?"
                    t.add_row("vettori", str(n))
                    t.add_row("velocità", f"{self._spazio.velocita():.2f}")
                    t.add_row("valenza zona", f"{self._spazio.valenza_zona():+.2f}")
                except Exception:
                    t.add_row("spazio", "attivo")
            else:
                return Text("  nessun dato disponibile", style="dim")

        return Panel(t, title="Stato Cognitivo", border_style="cyan")

    def _panel_spazio(self):
        g = GraficoPosizioneVettoriale(spazio=self._spazio)
        return Panel(
            Group(g.render(), Text(f"\n{g.descrizione()}", style="italic dim")),
            title=g.titolo,
            border_style="dim cyan",
        )

    def _panel_profilo(self):
        g = GraficoProfilo(
            grafo=self._grafo,
            analista=self._analista,
            evoluzione=self._evoluzione,
        )
        return Panel(
            Group(g.render(), Text(f"\n{g.descrizione()}", style="italic dim")),
            title=g.titolo,
            border_style="dim cyan",
        )

    def _carica_tracce(self):
        if not self._rec:
            return []
        try:
            ricordi = self._rec.recupera("", k=20)
            return [r.traccia for r in ricordi if hasattr(r, "traccia")]
        except Exception:
            return []
