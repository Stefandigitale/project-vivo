"""
GRAFICI/POSIZIONE — Scatter plot 2D dello spazio vettoriale.

Proietta tutti i vettori dello spazio in 2D usando PCA (SVD troncata)
e li disegna come scatter plot ASCII.

Il punto "×" mostra la posizione corrente del modello.
I punti sono colorati per tipo:
  ● chat (cyan)    ◆ pensiero (yellow)    ▲ ricordo (green)

La descrizione spiega dove si trova il modello e con che densità
è popolata quella zona del suo spazio cognitivo.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from rich.panel import Panel
from rich.text import Text
from rich.console import RenderableType

from terminale_vivo.visualizzazione.grafici.base import (
    GraficoBase, LARGHEZZA_DEFAULT, ALTEZZA_DEFAULT,
    COLORE_TITOLO, COLORE_ETICHETTA,
)

LARGHEZZA_PLOT = 56
ALTEZZA_PLOT = 18

SIMBOLI_TIPO = {
    "chat":     ("·", "cyan"),
    "pensiero": ("◆", "yellow"),
    "ricordo":  ("▲", "green"),
    "fatto":    ("■", "blue"),
    "emozione": ("❤", "red"),
}
SIMBOLO_POSIZIONE = ("×", "bold white")
SIMBOLO_DEFAULT = ("·", "dim white")


class GraficoPosizioneVettoriale(GraficoBase):
    """
    Scatter plot 2D dello spazio vettoriale.

    Mostra dove si trovano i punti nello spazio proiettato via PCA
    e indica la posizione corrente del modello con un marker speciale.

    Uso:
        grafico = GraficoPosizioneVettoriale(spazio=spazio)
        console.print(grafico.render_con_descrizione())
    """

    def __init__(self, spazio=None, n_punti: int = 150):
        self._spazio = spazio
        self._n_punti = n_punti
        self._cache: Optional[Tuple] = None  # (punti_2d, posizione_2d)

    @property
    def titolo(self) -> str:
        return "Spazio Vettoriale — Proiezione 2D"

    def render(self) -> RenderableType:
        punti, posizione = self._calcola_proiezione()

        if not punti:
            return Text("  [nessun dato nel vector space]", style="dim")

        griglia = self._griglia_vuota(LARGHEZZA_PLOT, ALTEZZA_PLOT)
        self._disegna_bordi(griglia)
        self._disegna_punti(griglia, punti)

        if posizione:
            x, y, _, _ = posizione
            col, riga = self._coords_a_griglia(x, y)
            if 1 <= riga < ALTEZZA_PLOT - 1 and 1 <= col < LARGHEZZA_PLOT - 1:
                griglia[riga][col] = SIMBOLO_POSIZIONE[0]

        # Converti la griglia in testo Rich con colori
        testo = Text()
        for r, riga in enumerate(griglia):
            for c, char in enumerate(riga):
                # Trova il colore per questo punto
                colore = self._colore_cella(char, punti, r, c, posizione)
                testo.append(char, style=colore)
            testo.append("\n")

        # Legenda
        legenda = Text()
        legenda.append("\n  ")
        for tipo, (simbolo, colore) in SIMBOLI_TIPO.items():
            legenda.append(f"{simbolo} {tipo}  ", style=colore)
        legenda.append(f"{SIMBOLO_POSIZIONE[0]} posizione corrente", style=SIMBOLO_POSIZIONE[1])

        from rich.console import Group
        return Group(testo, legenda)

    def descrizione(self) -> str:
        punti, posizione = self._calcola_proiezione()

        if not punti:
            return "Il vector space è vuoto — nessun dato ancora inserito."

        n_totale = len(punti)
        tipi = {}
        for _, _, tipo, _ in punti:
            tipi[tipo] = tipi.get(tipo, 0) + 1

        tipo_dominante = max(tipi, key=tipi.get) if tipi else "sconosciuto"
        desc_tipo = {
            "chat": "conversazioni",
            "pensiero": "pensieri autonomi",
            "ricordo": "ricordi consolidati",
            "fatto": "fatti appresi",
        }

        parti = [f"Lo spazio contiene {n_totale} punti, prevalentemente {desc_tipo.get(tipo_dominante, tipo_dominante)}."]

        if posizione:
            x, y, _, _ = posizione
            # Stima densità intorno alla posizione corrente
            vicini = sum(
                1 for px, py, _, _ in punti
                if abs(px - x) < 0.3 and abs(py - y) < 0.3
            )
            if vicini > n_totale * 0.3:
                parti.append("La posizione corrente si trova in una zona densa — argomento già molto esplorato.")
            elif vicini < 3:
                parti.append("La posizione corrente è in territorio poco esplorato.")
            else:
                parti.append(f"Intorno alla posizione corrente ci sono {vicini} punti vicini.")

        return " ".join(parti)

    # ── Internals ─────────────────────────────────────────────

    def _calcola_proiezione(self) -> Tuple[List[Tuple], Optional[Tuple]]:
        """Calcola la proiezione 2D dal vector space."""
        if self._cache:
            return self._cache

        if not self._spazio:
            return [], None

        try:
            proiezione = self._spazio.proietta_2d(n_punti=self._n_punti)
            # proiezione: List[Tuple[float, float, str, str]]
            # (x, y, tipo, testo_ref)

            posizione = None
            pos_vec = self._spazio.posizione_corrente()
            if pos_vec is not None and proiezione:
                # La posizione corrente non è già nella lista — aggiungila
                # con coordinate calcolate dalle medie degli ultimi punti
                # Per semplicità: prendi il centroide dei punti più recenti
                if len(proiezione) >= 3:
                    xs = [p[0] for p in proiezione[-5:]]
                    ys = [p[1] for p in proiezione[-5:]]
                    px = sum(xs) / len(xs)
                    py = sum(ys) / len(ys)
                    posizione = (px, py, "posizione", "")

            self._cache = (proiezione, posizione)
            return proiezione, posizione

        except Exception:
            return [], None

    def _disegna_bordi(self, griglia: List[List[str]]) -> None:
        """Disegna il bordo del plot."""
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

    def _disegna_punti(
        self,
        griglia: List[List[str]],
        punti: List[Tuple],
    ) -> None:
        """Disegna i punti nella griglia."""
        if not punti:
            return

        xs = [p[0] for p in punti]
        ys = [p[1] for p in punti]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        for x, y, tipo, _ in punti:
            col, riga = self._coords_a_griglia_range(
                x, y, min_x, max_x, min_y, max_y
            )
            if 1 <= riga < ALTEZZA_PLOT - 1 and 1 <= col < LARGHEZZA_PLOT - 1:
                simbolo = SIMBOLI_TIPO.get(tipo, SIMBOLO_DEFAULT)[0]
                griglia[riga][col] = simbolo

    def _coords_a_griglia(self, x: float, y: float) -> Tuple[int, int]:
        """Converti coordinate normalizzate [-1,1] in posizione griglia."""
        col = int((x + 1) / 2 * (LARGHEZZA_PLOT - 2)) + 1
        riga = int((1 - (y + 1) / 2) * (ALTEZZA_PLOT - 2)) + 1
        return (
            max(1, min(LARGHEZZA_PLOT - 2, col)),
            max(1, min(ALTEZZA_PLOT - 2, riga)),
        )

    def _coords_a_griglia_range(
        self,
        x: float, y: float,
        min_x: float, max_x: float,
        min_y: float, max_y: float,
    ) -> Tuple[int, int]:
        """Converti coordinate con range specifico in posizione griglia."""
        dx = max_x - min_x
        dy = max_y - min_y
        if dx < 1e-8:
            nx = 0.5
        else:
            nx = (x - min_x) / dx
        if dy < 1e-8:
            ny = 0.5
        else:
            ny = (y - min_y) / dy

        col = int(nx * (LARGHEZZA_PLOT - 2)) + 1
        riga = int((1 - ny) * (ALTEZZA_PLOT - 2)) + 1
        return (
            max(1, min(LARGHEZZA_PLOT - 2, col)),
            max(1, min(ALTEZZA_PLOT - 2, riga)),
        )

    def _colore_cella(
        self,
        char: str,
        punti: List[Tuple],
        riga: int,
        col: int,
        posizione: Optional[Tuple],
    ) -> str:
        """Determina il colore di una cella della griglia."""
        if char in ("─", "│", "┌", "┐", "└", "┘"):
            return "dim"
        if char == " ":
            return ""

        # Posizione corrente
        if char == SIMBOLO_POSIZIONE[0]:
            return SIMBOLO_POSIZIONE[1]

        # Trova il tipo del punto in questa cella
        for tipo, (simbolo, colore) in SIMBOLI_TIPO.items():
            if char == simbolo:
                return colore

        return "dim white"

    def invalida_cache(self) -> None:
        """Forza il ricalcolo della proiezione al prossimo render."""
        self._cache = None
