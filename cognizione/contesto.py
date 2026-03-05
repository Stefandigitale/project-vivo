"""
COGNIZIONE/CONTESTO — Assemblatore del contesto per la generazione.

Questo modulo risolve uno dei problemi fondamentali dei LLM:
il contesto è piatto (lista di messaggi) ma la cognizione è spaziale.

L'AssemblatoreContesto costruisce il contesto per ogni risposta
non dalla semplice storia conversazionale, ma da:
  1. La posizione corrente nello spazio vettoriale
  2. I ricordi semanticamente rilevanti per il messaggio attuale
  3. I ricordi fisicamente vicini alla posizione corrente
  4. Il profilo dell'utente (concetti dominanti, pattern, tendenze)
  5. Lo stato emotivo/cognitivo corrente (valenza, velocità, cluster)
  6. La storia recente (ultimi N messaggi, non tutta la storia)

Il risultato è un ContestoAssemblato che ha:
  - system_prompt: stringa per il modello
  - messaggi: lista filtrata e arricchita
  - n_tokens_stimati: stima del costo
  - fonti: cosa ha contribuito al contesto (per debug/visualizzazione)

Budget token:
  Il contesto ha un budget massimo. L'assemblatore lo usa per decidere
  quanta storia includere, quanti ricordi, quanto profilo.
  Se il budget è stretto, priorità a: posizione > ricordi > storia recente.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

MAX_MESSAGGI_STORIA = 20            # Massimo messaggi storia da includere
MAX_RICORDI_CONTESTO = 8            # Massimo ricordi da includere nel contesto
MAX_CHARS_RICORDO = 300             # Caratteri massimi per ricordo nel contesto
MAX_CHARS_PROFILO = 600             # Caratteri massimi per la sezione profilo
MAX_CHARS_STATO = 400               # Caratteri massimi per la sezione stato
BUDGET_TOKEN_DEFAULT = 6000         # Budget token default per il contesto
CHARS_PER_TOKEN = 4                 # Stima: 4 caratteri ≈ 1 token (italiano/inglese misto)

SEZIONE_MEMORIA = "memoria"
SEZIONE_PROFILO = "profilo"
SEZIONE_STATO = "stato"
SEZIONE_STORIA = "storia"
SEZIONE_POSIZIONE = "posizione"


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class FonteContesto:
    """Una singola fonte che ha contribuito al contesto assemblato."""
    tipo: str          # 'memoria', 'profilo', 'posizione', 'storia', 'stato'
    descrizione: str   # cosa è stato incluso
    n_chars: int       # peso nel contesto
    score: float = 0.0 # rilevanza (per le memorie)


@dataclass
class ContestoAssemblato:
    """
    Il contesto completo pronto per essere inviato al modello.

    Contiene tutto il necessario per la generazione:
    - system_prompt: istruzioni per il modello
    - messaggi: storia conversazionale filtrata
    - n_tokens_stimati: stima del costo
    - fonti: debug info su cosa è stato incluso
    """
    system_prompt: str
    messaggi: List[Dict[str, str]]     # [{role: ..., content: ...}]
    n_tokens_stimati: int
    fonti: List[FonteContesto] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def per_log(self) -> str:
        """Sintesi per il logging."""
        fonti_str = ", ".join(f"{f.tipo}({f.n_chars}ch)" for f in self.fonti)
        return (
            f"contesto: {self.n_tokens_stimati} token stimati | "
            f"{len(self.messaggi)} messaggi | fonti: [{fonti_str}]"
        )

    def debug_fonti(self) -> str:
        """Descrizione dettagliata delle fonti per debug."""
        if not self.fonti:
            return "nessuna fonte"
        righe = []
        for f in self.fonti:
            score_str = f" (score={f.score:.2f})" if f.score > 0 else ""
            righe.append(f"  [{f.tipo}] {f.descrizione} — {f.n_chars} chars{score_str}")
        return "\n".join(righe)


# ══════════════════════════════════════════════════════════════════
# ASSEMBLATORE
# ══════════════════════════════════════════════════════════════════

class AssemblatoreContesto:
    """
    Costruisce il contesto per la generazione LLM.

    Sostituisce la semplice storia piatta con un contesto arricchito
    dalla geometria dello spazio vettoriale.

    Uso:
        assemblatore = AssemblatoreContesto(
            spazio=spazio,
            recuperatore=recuperatore,
            grafo_profilo=grafo,
            analista_pattern=analista,
            evoluzione=evoluzione,
        )

        contesto = assemblatore.assembla(
            messaggio_utente="come funziona asyncio?",
            storia=storia_recente,
            system_base="Sei un assistente...",
        )

        # Usa contesto.system_prompt e contesto.messaggi per la chiamata API
    """

    def __init__(
        self,
        spazio=None,
        recuperatore=None,
        grafo_profilo=None,
        analista_pattern=None,
        evoluzione=None,
        budget_token: int = BUDGET_TOKEN_DEFAULT,
    ):
        self._spazio = spazio
        self._recuperatore = recuperatore
        self._grafo = grafo_profilo
        self._analista = analista_pattern
        self._evoluzione = evoluzione
        self._budget_token = budget_token

    # ── Assemblaggio principale ───────────────────────────────

    def assembla(
        self,
        messaggio_utente: str,
        storia: List[Dict[str, str]],
        system_base: str = "",
        include_posizione: bool = True,
        include_ricordi: bool = True,
        include_profilo: bool = True,
        include_stato: bool = True,
    ) -> ContestoAssemblato:
        """
        Assembla il contesto completo per la risposta al messaggio_utente.

        Args:
            messaggio_utente: Il testo del messaggio da rispondere.
            storia:           Lista [{role, content}] della conversazione.
            system_base:      System prompt di partenza del modello.
            include_*:        Flag per includere/escludere sezioni.

        Returns:
            ContestoAssemblato pronto per l'API.
        """
        fonti: List[FonteContesto] = []
        sezioni_system: List[str] = []

        if system_base:
            sezioni_system.append(system_base)

        # 1. Posizione nel vector space
        if include_posizione and self._spazio:
            sezione, fonte = self._sezione_posizione()
            if sezione:
                sezioni_system.append(sezione)
                fonti.append(fonte)

        # 2. Ricordi rilevanti
        if include_ricordi and self._recuperatore:
            sezione, fonti_ricordi = self._sezione_ricordi(messaggio_utente)
            if sezione:
                sezioni_system.append(sezione)
                fonti.extend(fonti_ricordi)

        # 3. Profilo utente
        if include_profilo:
            sezione, fonte = self._sezione_profilo()
            if sezione:
                sezioni_system.append(sezione)
                fonti.append(fonte)

        # 4. Stato cognitivo
        if include_stato and self._spazio:
            sezione, fonte = self._sezione_stato()
            if sezione:
                sezioni_system.append(sezione)
                fonti.append(fonte)

        # Assembla system prompt
        system_prompt = "\n\n---\n\n".join(s for s in sezioni_system if s)

        # 5. Filtra la storia per rispettare il budget
        chars_system = len(system_prompt)
        budget_rimanente_chars = self._budget_token * CHARS_PER_TOKEN - chars_system
        messaggi_filtrati, fonte_storia = self._filtra_storia(
            storia, budget_rimanente_chars
        )
        if fonte_storia:
            fonti.append(fonte_storia)

        n_tokens = (len(system_prompt) + sum(
            len(m.get("content", "")) for m in messaggi_filtrati
        )) // CHARS_PER_TOKEN

        return ContestoAssemblato(
            system_prompt=system_prompt,
            messaggi=messaggi_filtrati,
            n_tokens_stimati=n_tokens,
            fonti=fonti,
        )

    # ── Sezioni del system prompt ─────────────────────────────

    def _sezione_posizione(self) -> Tuple[str, Optional[FonteContesto]]:
        """Sezione: posizione corrente nello spazio vettoriale."""
        try:
            stato = self._spazio.stato_corrente()
            if not stato:
                return "", None

            testo = stato.per_prompt()
            if not testo:
                return "", None

            sezione = f"[POSIZIONE COGNITIVA]\n{testo}"
            fonte = FonteContesto(
                tipo=SEZIONE_POSIZIONE,
                descrizione="stato spazio vettoriale",
                n_chars=len(sezione),
            )
            return sezione, fonte
        except Exception:
            return "", None

    def _sezione_ricordi(
        self,
        query: str,
    ) -> Tuple[str, List[FonteContesto]]:
        """Sezione: ricordi semanticamente rilevanti."""
        try:
            ricordi = self._recuperatore.recupera_contestuale(
                query=query,
                k_query=MAX_RICORDI_CONTESTO,
                k_posizione=3,
            )
            if not ricordi:
                return "", []

            fonti = []
            righe = []

            for r in ricordi[:MAX_RICORDI_CONTESTO]:
                testo = r.per_contesto()
                if len(testo) > MAX_CHARS_RICORDO:
                    testo = testo[:MAX_CHARS_RICORDO] + "…"
                righe.append(f"• {testo}")
                fonti.append(FonteContesto(
                    tipo=SEZIONE_MEMORIA,
                    descrizione=r.tipo,
                    n_chars=len(testo),
                    score=r.score,
                ))

            if not righe:
                return "", []

            sezione = "[RICORDI RILEVANTI]\n" + "\n".join(righe)
            return sezione, fonti

        except Exception:
            return "", []

    def _sezione_profilo(self) -> Tuple[str, Optional[FonteContesto]]:
        """Sezione: profilo utente aggregato."""
        parti = []

        # Dal grafo profilo
        if self._grafo:
            try:
                desc = self._grafo.descrivi()
                if desc and "non disponibile" not in desc:
                    parti.append(desc)
            except Exception:
                pass

        # Dall'analista pattern
        if self._analista:
            try:
                stile = self._analista.stile_comunicativo()
                if stile and "non ancora" not in stile:
                    parti.append(f"stile comunicativo: {stile}")

                adattamento = self._analista.suggerisci_adattamento()
                if adattamento:
                    parti.append(f"adattamento: {adattamento}")
            except Exception:
                pass

        # Dall'evoluzione profilo
        if self._evoluzione:
            try:
                stato_ev = self._evoluzione.stato_evoluzione()
                if stato_ev:
                    parti.append(f"evoluzione: {stato_ev}")
            except Exception:
                pass

        if not parti:
            return "", None

        testo = "\n".join(parti)
        if len(testo) > MAX_CHARS_PROFILO:
            testo = testo[:MAX_CHARS_PROFILO] + "…"

        sezione = f"[PROFILO UTENTE]\n{testo}"
        fonte = FonteContesto(
            tipo=SEZIONE_PROFILO,
            descrizione="grafo + pattern + evoluzione",
            n_chars=len(sezione),
        )
        return sezione, fonte

    def _sezione_stato(self) -> Tuple[str, Optional[FonteContesto]]:
        """Sezione: stato cognitivo/emotivo corrente."""
        try:
            stato = self._spazio.stato_corrente()
            if not stato:
                return "", None

            parti = []

            # Valenza della zona
            valenza = stato.valenza_zona
            if valenza > 0.3:
                parti.append(f"zona emotiva positiva ({valenza:+.2f})")
            elif valenza < -0.3:
                parti.append(f"zona emotiva negativa ({valenza:+.2f})")

            # Velocità di movimento
            velocita = stato.velocita
            if velocita > 0.5:
                parti.append("conversazione in rapida evoluzione")
            elif velocita < 0.05 and velocita > 0:
                parti.append("argomento stabile, poca variazione")

            # Cluster corrente
            if stato.cluster_corrente is not None:
                parti.append(f"cluster semantico #{stato.cluster_corrente}")

            if not parti:
                return "", None

            sezione = "[STATO CORRENTE]\n" + "; ".join(parti)
            if len(sezione) > MAX_CHARS_STATO:
                sezione = sezione[:MAX_CHARS_STATO] + "…"

            fonte = FonteContesto(
                tipo=SEZIONE_STATO,
                descrizione="valenza + velocità + cluster",
                n_chars=len(sezione),
            )
            return sezione, fonte

        except Exception:
            return "", None

    # ── Filtraggio storia ─────────────────────────────────────

    def _filtra_storia(
        self,
        storia: List[Dict[str, str]],
        budget_chars: int,
    ) -> Tuple[List[Dict[str, str]], Optional[FonteContesto]]:
        """
        Filtra la storia per rispettare il budget di caratteri.

        Strategia:
        - Mantieni sempre gli ultimi MAX_MESSAGGI_STORIA messaggi
        - Se la storia supera il budget, taglia da sinistra
        - Mantieni sempre almeno l'ultimo messaggio utente

        Returns:
            (messaggi_filtrati, FonteContesto)
        """
        if not storia:
            return [], None

        # Limita a MAX_MESSAGGI_STORIA recenti
        recenti = storia[-MAX_MESSAGGI_STORIA:]

        # Conta i caratteri totali
        chars_totali = sum(len(m.get("content", "")) for m in recenti)

        if chars_totali <= budget_chars:
            fonte = FonteContesto(
                tipo=SEZIONE_STORIA,
                descrizione=f"{len(recenti)} messaggi",
                n_chars=chars_totali,
            )
            return recenti, fonte

        # Taglia da sinistra finché non rientra nel budget
        # Tieni sempre almeno 2 messaggi (ultimo user + eventuale assistant)
        filtrati = list(recenti)
        while len(filtrati) > 2:
            chars = sum(len(m.get("content", "")) for m in filtrati)
            if chars <= budget_chars:
                break
            filtrati.pop(0)

        chars_finali = sum(len(m.get("content", "")) for m in filtrati)
        n_tagliati = len(recenti) - len(filtrati)

        fonte = FonteContesto(
            tipo=SEZIONE_STORIA,
            descrizione=f"{len(filtrati)} messaggi (tagliati {n_tagliati})",
            n_chars=chars_finali,
        )
        return filtrati, fonte

    # ── Utilità ───────────────────────────────────────────────

    def stima_token(self, testo: str) -> int:
        """Stima il numero di token in un testo."""
        return len(testo) // CHARS_PER_TOKEN

    def imposta_budget(self, budget_token: int) -> None:
        """Aggiorna il budget token dell'assemblatore."""
        self._budget_token = max(1000, budget_token)

    def statistiche(self) -> Dict:
        """Statistiche dell'assemblatore."""
        return {
            "budget_token": self._budget_token,
            "max_messaggi_storia": MAX_MESSAGGI_STORIA,
            "max_ricordi": MAX_RICORDI_CONTESTO,
            "componenti": {
                "spazio": self._spazio is not None,
                "recuperatore": self._recuperatore is not None,
                "grafo": self._grafo is not None,
                "analista": self._analista is not None,
                "evoluzione": self._evoluzione is not None,
            }
        }
