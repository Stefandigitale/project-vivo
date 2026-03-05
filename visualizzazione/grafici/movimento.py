"""
GRAFICI/MOVIMENTO — Traiettoria del modello nello spazio vettoriale.

Visualizza come il modello si è spostato nel tempo:
  - Ogni punto = una posizione nel corso della conversazione
  - La freccia mostra la direzione di movimento corrente
  - La linea collega i punti in ordine temporale

Metriche mostrate:
  - Velocità media (quanto si sposta per messaggio)
  - Coerenza direzionale (momentum: 0=caotico, 1=lineare)
  - Distanza totale percorsa
  - Zona di "home" (dove il modello torna più spesso)

La descrizione interpreta il tipo di conversazione:
  - Alta velocità + basso momentum = esplorazione, molti argomenti
  - Bassa velocità + alto momentum = approfondimento coerente
  - Ritorno alle stesse zone = argomenti ricorrenti, comfort zone
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from rich.text import Text
from rich.table import Table
from rich.console import RenderableType

from terminale_vivo.visualizzazione.grafici.base import (
    GraficoBase, SPARK,
)

LARGHEZZA_PLOT = 52
ALTEZZA_PLOT = 14
MAX_PUNTI_TRAIETTORIA = 30


class GraficoMovimento(GraficoBase):
    """
    Traiettoria del modello nello spazio vettoriale.

    Uso:
        grafico = GraficoMovimento(navigatore=navigatore, spazio=spazio)
        console.print(grafico.render_con_descrizione())
    """

    def __init__(self, navigatore=None, spazio=None):
        self._nav = navigatore
        self._spazio = spazio

    @property
    def titolo(self) -> str:
        return "Movimento — Traiettoria Spaziale"

    def render(self) -> RenderableType:
        traiettoria = self._estrai_traiettoria()
        metriche = self._estrai_metriche()

        testo = Text()

        if not traiettoria:
            return Text("  [traiettoria non ancora disponibile]", style="dim")

        # Disegna la traiettoria come scatter ASCII
        griglia = self._griglia_vuota(LARGHEZZA_PLOT, ALTEZZA_PLOT)
        self._disegna_bordi(griglia)

        if len(traiettoria) >= 2:
            # Normalizza le coordinate
            xs = [p[0] for p in traiettoria]
            ys = [p[1] for p in traiettoria]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            dx = max(max_x - min_x, 1e-6)
            dy = max(max_y - min_y, 1e-6)

            n = len(traiettoria)
            for i, (x, y) in enumerate(traiettoria):
                nx = (x - min_x) / dx
                ny = (y - min_y) / dy
                col = int(nx * (LARGHEZZA_PLOT - 3)) + 1
                riga = int((1 - ny) * (ALTEZZA_PLOT - 3)) + 1
                col = max(1, min(LARGHEZZA_PLOT - 2, col))
                riga = max(1, min(ALTEZZA_PLOT - 2, riga))

                # Fade: punti più vecchi sono più tenues
                eta_rel = i / n
                if i == n - 1:
                    griglia[riga][col] = "◉"   # posizione corrente
                elif eta_rel > 0.7:
                    griglia[riga][col] = "●"   # recente
                elif eta_rel > 0.4:
                    griglia[riga][col] = "·"   # medio
                else:
                    griglia[riga][col] = "."   # vecchio

        # Converti griglia in testo
        for r, riga_chars in enumerate(griglia):
            for c, ch in enumerate(riga_chars):
                if ch == "◉":
                    testo.append(ch, style="bold white")
                elif ch == "●":
                    testo.append(ch, style="cyan")
                elif ch == "·":
                    testo.append(ch, style="dim cyan")
                elif ch == ".":
                    testo.append(ch, style="dim")
                elif ch in ("─", "│", "┌", "┐", "└", "┘"):
                    testo.append(ch, style="dim")
                else:
                    testo.append(ch)
            testo.append("\n")

        # Legenda punti
        testo.append("\n  ")
        testo.append(". vecchio  ", style="dim")
        testo.append("· medio  ", style="dim cyan")
        testo.append("● recente  ", style="cyan")
        testo.append("◉ posizione attuale\n", style="bold white")

        # Metriche in una mini-tabella
        if metriche:
            testo.append("\n")
            for label, valore, sparkline in metriche:
                barra = self._barra(min(1.0, valore), larghezza=12)
                testo.append(f"  {label:<16}", style="dim")
                testo.append(barra, style="cyan")
                testo.append(f"  {sparkline}\n", style="dim")

        return testo

    def descrizione(self) -> str:
        metriche = self._estrai_metriche()
        traiettoria = self._estrai_traiettoria()

        if not traiettoria:
            return "Nessun movimento registrato — la posizione nello spazio non è ancora determinata."

        n_passi = len(traiettoria)

        # Estrai velocità e momentum dalle metriche
        velocita = 0.0
        momentum = 0.0
        for label, valore, _ in metriche:
            if "velocità" in label.lower():
                velocita = valore
            elif "momentum" in label.lower() or "coerenza" in label.lower():
                momentum = valore

        parti = [f"Il modello ha compiuto {n_passi} spostamenti nello spazio vettoriale."]

        if velocita > 0.5 and momentum < 0.3:
            parti.append(
                "Alta velocità e bassa coerenza direzionale: la conversazione sta esplorando "
                "molti argomenti diversi in modo non lineare."
            )
        elif velocita < 0.2 and momentum > 0.5:
            parti.append(
                "Movimento lento e coerente: la conversazione sta approfondendo "
                "un singolo argomento in modo progressivo."
            )
        elif velocita > 0.4 and momentum > 0.5:
            parti.append(
                "Movimento rapido e direzionato: la conversazione avanza velocemente "
                "su una traiettoria chiara."
            )
        else:
            parti.append(
                "Il movimento è moderato — mix di esplorazione e approfondimento."
            )

        return " ".join(parti)

    def _estrai_traiettoria(self) -> List[Tuple[float, float]]:
        """Estrae la traiettoria 2D dal navigatore o dal vector space."""
        # Prima prova dal navigatore
        if self._nav:
            try:
                storia = getattr(self._nav, "_storia_movimenti", [])
                if storia:
                    # Usa le coordinate come proxy 2D
                    # Ogni movimento ha una direzione — usiamo la proiezione cumulativa
                    posizioni = []
                    x, y = 0.0, 0.0
                    for mov in storia[-MAX_PUNTI_TRAIETTORIA:]:
                        direzione = getattr(mov, "direzione", None)
                        if direzione is not None and len(direzione) >= 2:
                            x += float(direzione[0]) * 0.1
                            y += float(direzione[1]) * 0.1
                            posizioni.append((x, y))
                    if posizioni:
                        return posizioni
            except Exception:
                pass

        # Fallback: proiezione 2D del vector space
        if self._spazio:
            try:
                proiezione = self._spazio.proietta_2d(n_punti=MAX_PUNTI_TRAIETTORIA)
                if proiezione:
                    return [(x, y) for x, y, _, _ in proiezione]
            except Exception:
                pass

        return []

    def _estrai_metriche(self) -> List[Tuple[str, float, str]]:
        """Estrae metriche di movimento: (label, valore_norm, sparkline)."""
        metriche = []

        if self._nav:
            try:
                velocita = self._nav.velocita_corrente()
                vel_norm = min(1.0, velocita)
                spark = SPARK[min(len(SPARK) - 1, int(vel_norm * len(SPARK)))]
                metriche.append(("velocità", vel_norm, spark))
            except Exception:
                pass

            try:
                momentum = self._nav.forza_momentum()
                mom_norm = min(1.0, max(0.0, momentum))
                spark = SPARK[min(len(SPARK) - 1, int(mom_norm * len(SPARK)))]
                metriche.append(("coerenza dir.", mom_norm, spark))
            except Exception:
                pass

        elif self._spazio:
            try:
                velocita = self._spazio.velocita()
                vel_norm = min(1.0, velocita)
                spark = SPARK[min(len(SPARK) - 1, int(vel_norm * len(SPARK)))]
                metriche.append(("velocità", vel_norm, spark))
            except Exception:
                pass

        return metriche

    def _disegna_bordi(self, griglia: List[List[str]]) -> None:
        W, H = LARGHEZZA_PLOT, ALTEZZA_PLOT
        for c in range(W):
            griglia[0][c] = "─"
            griglia[H - 1][c] = "─"
        for r in range(H):
            griglia[r][0] = "│"
            griglia[r][W - 1] = "│"
        griglia[0][0] = "┌"
        griglia[0][W - 1] = "┐"
        griglia[H - 1][0] = "└"
        griglia[H - 1][W - 1] = "┘"
