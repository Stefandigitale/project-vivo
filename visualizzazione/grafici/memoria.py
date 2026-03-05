"""
GRAFICI/MEMORIA — Curva di decadimento della memoria (Ebbinghaus).

Visualizza la forza residua delle memorie nel tempo.
Ogni curva rappresenta una singola memoria con il suo decadimento
esponenziale: forza = importanza × e^(-delta_ore / tau)

Il grafico mostra:
  - Asse X: tempo (ore fa)
  - Asse Y: forza della memoria (0-1)
  - Ogni linea: una memoria diversa (colorata per importanza)
  - Linea tratteggiata: soglia di recupero (0.1)

La descrizione interpreta:
  - Quante memorie sono ancora attive
  - Quali stanno per svanire
  - Il tau medio (quanto durano le memorie di questo utente)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from rich.panel import Panel
from rich.text import Text
from rich.console import RenderableType

from terminale_vivo.visualizzazione.grafici.base import (
    GraficoBase, LARGHEZZA_DEFAULT, ALTEZZA_DEFAULT,
    COLORE_POSITIVO, COLORE_NEUTRO, COLORE_NEGATIVO,
)

LARGHEZZA_PLOT = 58
ALTEZZA_PLOT = 14
SOGLIA_RECUPERO = 0.1
ORE_MAX_ASSE = 72.0    # Asse X: 72 ore (3 giorni)
MAX_CURVE = 6          # Massimo curve da disegnare


class GraficoMemoria(GraficoBase):
    """
    Curva di decadimento della memoria.

    Mostra come le memorie perdono forza nel tempo.

    Uso:
        grafico = GraficoMemoria(tracce=lista_tracce)
        console.print(grafico.render_con_descrizione())
    """

    def __init__(self, tracce: List[Any] = None):
        """
        Args:
            tracce: Lista di TracciaMemoria con .forza_attuale(), .importanza, .tau_ore, .testo
        """
        self._tracce = tracce or []

    @property
    def titolo(self) -> str:
        return "Memoria — Curva di Decadimento (Ebbinghaus)"

    def render(self) -> RenderableType:
        if not self._tracce:
            return Text("  [nessuna traccia di memoria disponibile]", style="dim")

        # Seleziona le tracce più importanti
        tracce_ord = sorted(
            self._tracce,
            key=lambda t: getattr(t, "importanza", 0.5),
            reverse=True,
        )[:MAX_CURVE]

        griglia = self._griglia_vuota(LARGHEZZA_PLOT, ALTEZZA_PLOT)

        # Disegna asse X e Y
        for r in range(ALTEZZA_PLOT - 1):
            griglia[r][0] = "│"
        for c in range(1, LARGHEZZA_PLOT):
            griglia[ALTEZZA_PLOT - 1][c] = "─"
        griglia[ALTEZZA_PLOT - 1][0] = "└"

        # Soglia di recupero (linea tratteggiata orizzontale)
        soglia_riga = self._valore_a_riga(SOGLIA_RECUPERO)
        for c in range(1, LARGHEZZA_PLOT):
            if griglia[soglia_riga][c] == " ":
                griglia[soglia_riga][c] = "·" if c % 2 == 0 else " "

        # Labels asse X
        for i, ore in enumerate([0, 12, 24, 48, 72]):
            c = self._ore_a_col(ore)
            if 0 < c < LARGHEZZA_PLOT:
                label = str(ore) + "h"
                for j, ch in enumerate(label):
                    if c + j < LARGHEZZA_PLOT:
                        # scrivi sotto l'asse (non c'è spazio, quindi nei bordi)
                        pass

        # Curva per ogni traccia
        colori_curve = ["cyan", "green", "yellow", "magenta", "blue", "red"]
        testo_risultato = Text()

        for idx_riga in range(ALTEZZA_PLOT):
            for idx_col in range(LARGHEZZA_PLOT):
                char = griglia[idx_riga][idx_col]
                if char == "·":
                    testo_risultato.append(char, style="dim")
                else:
                    testo_risultato.append(char, style="dim")
            testo_risultato.append("\n")

        # Ricrea con le curve colorate
        testo_finale = Text()
        cell_colori: Dict[Tuple[int, int], str] = {}

        for t_idx, traccia in enumerate(tracce_ord):
            colore = colori_curve[t_idx % len(colori_curve)]
            importanza = getattr(traccia, "importanza", 0.5)
            tau = getattr(traccia, "tau_ore", 24.0)

            # Campiona la curva su tutto l'asse X
            prev_col = None
            for c in range(1, LARGHEZZA_PLOT):
                ore = (c / (LARGHEZZA_PLOT - 1)) * ORE_MAX_ASSE
                forza = importanza * math.exp(-ore / max(tau, 0.1))
                forza = max(0.0, min(1.0, forza))

                r = self._valore_a_riga(forza)
                if 0 <= r < ALTEZZA_PLOT - 1:
                    # Scegli carattere: punto o tratto verticale se salto
                    if prev_col is not None and abs(r - prev_col) > 1:
                        # Riempi il gap verticale
                        r_min = min(r, prev_col)
                        r_max = max(r, prev_col)
                        for rr in range(r_min, r_max + 1):
                            if griglia[rr][c] not in ("│", "─", "└"):
                                cell_colori[(rr, c)] = colore
                                griglia[rr][c] = "│"
                    else:
                        if griglia[r][c] not in ("│", "─", "└"):
                            cell_colori[(r, c)] = colore
                            griglia[r][c] = "▪"
                    prev_col = r

        # Render finale
        testo_finale = Text()
        for r in range(ALTEZZA_PLOT):
            for c in range(LARGHEZZA_PLOT):
                char = griglia[r][c]
                colore = cell_colori.get((r, c), "")
                if char == "·":
                    testo_finale.append(char, style="dim red")
                elif char in ("│", "─", "└"):
                    testo_finale.append(char, style="dim")
                elif colore:
                    testo_finale.append(char, style=colore)
                else:
                    testo_finale.append(char)
            testo_finale.append("\n")

        # Legenda
        legenda = Text("\n  ")
        for i, traccia in enumerate(tracce_ord):
            colore = colori_curve[i % len(colori_curve)]
            testo_ref = getattr(traccia, "testo", "?")[:20]
            tau = getattr(traccia, "tau_ore", 24.0)
            legenda.append(f"▪ {testo_ref}… (τ={tau:.0f}h)  ", style=colore)

        legenda.append("· soglia recupero", style="dim red")

        from rich.console import Group
        return Group(testo_finale, legenda)

    def descrizione(self) -> str:
        if not self._tracce:
            return "Nessuna memoria disponibile per la visualizzazione."

        from datetime import datetime
        attive = 0
        in_pericolo = 0
        tau_valori = []

        for t in self._tracce:
            try:
                forza = t.forza_attuale()
                tau = getattr(t, "tau_ore", 24.0)
                tau_valori.append(tau)
                if forza >= SOGLIA_RECUPERO:
                    attive += 1
                if SOGLIA_RECUPERO <= forza < SOGLIA_RECUPERO * 2:
                    in_pericolo += 1
            except Exception:
                pass

        tau_medio = sum(tau_valori) / len(tau_valori) if tau_valori else 24.0

        parti = [f"Su {len(self._tracce)} memorie, {attive} sono ancora attive (forza > {SOGLIA_RECUPERO:.0%})."]

        if in_pericolo > 0:
            parti.append(f"{in_pericolo} {'stanno' if in_pericolo > 1 else 'sta'} per svanire — riaccedi a questi argomenti per rinforzarle.")

        if tau_medio < 12:
            parti.append(f"Tau medio {tau_medio:.0f}h: memorie a breve termine, la sessione è recente.")
        elif tau_medio > 200:
            parti.append(f"Tau medio {tau_medio:.0f}h: molti ricordi consolidati a lungo termine.")
        else:
            parti.append(f"Tau medio {tau_medio:.0f}h: mix equilibrato di memorie recenti e durature.")

        return " ".join(parti)

    def _valore_a_riga(self, v: float) -> int:
        """Converte un valore [0,1] in riga della griglia (0=top)."""
        return max(0, min(ALTEZZA_PLOT - 2, int((1.0 - v) * (ALTEZZA_PLOT - 2))))

    def _ore_a_col(self, ore: float) -> int:
        """Converte ore in colonna della griglia."""
        return max(1, min(LARGHEZZA_PLOT - 1, int(ore / ORE_MAX_ASSE * (LARGHEZZA_PLOT - 1))))
