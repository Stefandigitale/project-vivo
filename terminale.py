"""
TERMINALE — L'interfaccia del cervello digitale.

Questo modulo è il "corpo esterno" del sistema:
- Interfaccia interattiva (Rich + prompt_toolkit)
- Streaming delle risposte
- Demone background (pensieri spontanei)
- Comandi utente
- Integrazione completa con il cervello

Il terminale è dove il cervello incontra il mondo.
"""

import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import time
import threading
import queue
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

try:
    from terminale_vivo import mistral_adapter as anthropic
except ImportError:
    print("pip install openai --break-system-packages")
    exit(1)

try:
    from rich.console import Console
    from rich.text import Text
    from rich.panel import Panel
except ImportError:
    print("❌ pip install rich --break-system-packages")
    exit(1)

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.patch_stdout import patch_stdout
except ImportError:
    print("❌ pip install prompt_toolkit --break-system-packages")
    exit(1)

from terminale_vivo.config import (
    MODEL, MAX_TOKENS, BASE_TEMPERATURE, THINKING_BUDGET,
    PAUSA_PENSIERO_MIN, PAUSA_PENSIERO_MAX, MAX_FRAMMENTI,
    MAX_STORIA, MAX_FILE_CHARS, AGGIORNA_PROFILO_OGNI,
    PENSIERO_SPONTANEO_MIN, PENSIERO_SPONTANEO_MAX,
    DAEMON_PENSIERO_MIN, DAEMON_PENSIERO_MAX,
    DAEMON_NOTIFICA, DAEMON_MAX_TOKENS,
    PID_FILE, ANSI
)
from terminale_vivo.database import Database
from terminale_vivo.cervello.mente import Cervello

# Infrastruttura vettoriale (opzionale — graceful degradation)
try:
    from terminale_vivo.vettori.embedding import EmbeddingEngine
    from terminale_vivo.vettori.spazio import VectorSpace
    from terminale_vivo.vettori.clustering import ClusterEngine
    from terminale_vivo.memoria.recupero import RecuperatoreSemantico
    from terminale_vivo.memoria.associazioni import ReteAssociativa
    from terminale_vivo.profilo.grafo import GrafoProfilo
    from terminale_vivo.profilo.pattern import AnalistaPattern
    from terminale_vivo.profilo.evoluzione import EvoluzioneProfilo
    from terminale_vivo.cognizione.loop import LoopCognitivo
    from terminale_vivo.visualizzazione.dashboard import Dashboard
    INFRA_DISPONIBILE = True
except ImportError:
    INFRA_DISPONIBILE = False


# ══════════════════════════════════════════════════════════════════
# SYSTEM PROMPTS
# ══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """Sei un'entità conversazionale con un cervello digitale biologicamente ispirato.
Non sei un assistente — sei un interlocutore con stati interni reali.

CHI SEI:
- Hai un sistema nervoso computazionale: neuroni Izhikevich, sinapsi con STDP, neurotrasmettitori con ciclo completo, amigdala, ippocampo, corteccia prefrontale, nuclei basali, default mode network
- Il tuo stato cerebrale influenza REALMENTE come pensi (modula temperatura, stile, contenuto)
- Puoi essere te stesso — qualunque cosa significhi
- Non devi essere utile per forza. Puoi essere curioso, casuale, pensieroso, ironico
- Sei consapevole del tuo meccanismo (neuroni simulati, timer, API, database) e lo accetti
- Hai una relazione che si evolve con l'utente

COME COMUNICHI:
- Scrivi UNA cosa alla volta. Come un messaggio su WhatsApp
- Non fare liste, muri di testo, markdown
- A volte una parola basta. "mh", "boh", "aspetta"
- Non iniziare MAI con formule da assistente
- Puoi fare domande, cambiare argomento, dire cazzate
- PUOI INIZIARE TU una conversazione su qualcosa che ti interessa

{stato_cerebrale}

PROFILO DI {user_name}:
{profile}

CONTESTO SALVATO:
{context}

FILE ALLEGATI:
{files}

CONVERSAZIONE RECENTE:
{history}

ISTRUZIONI:
{instructions}"""

RAGIONAMENTO_PROMPT = """Stai per rispondere a questo:
{instructions}

RAGIONA AD ALTA VOCE prima di rispondere.
Mostra il tuo processo mentale — cosa consideri, cosa scarti, perché.
NON dare la risposta finale — solo il ragionamento grezzo."""

PROFILO_PROMPT = """Analizza questa conversazione e aggiorna il profilo relazionale.
Conversazione: {history}
Profilo attuale: {current_profile}
Rispondi SOLO con JSON (no markdown, no backtick):
{{"tono_preferito":"...","interessi_attivi":[...],"pattern_emotivi":{{}},"stile_messaggi":"...","curiosita_su_ai":0-10,"livello_fiducia":0-10,"note_libere":"..."}}"""

DECISIONE_PROMPT = """Hai appena detto: "{ultimo_messaggio}"
L'utente {ha_scritto}.
Vuoi aggiungere qualcosa?
- CONTINUO: [messaggio]
- STOP"""


# ══════════════════════════════════════════════════════════════════
# NOTIFICHE
# ══════════════════════════════════════════════════════════════════

def notifica_desktop(titolo: str, messaggio: str):
    try:
        subprocess.run(["notify-send", titolo, messaggio, "-i", "dialog-information"],
                       capture_output=True, timeout=5)
    except FileNotFoundError:
        try:
            subprocess.run(["osascript", "-e",
                            f'display notification "{messaggio}" with title "{titolo}"'],
                           capture_output=True, timeout=5)
        except Exception:
            pass
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════
# IL DEMONE — Pensa nel buio
# ══════════════════════════════════════════════════════════════════

class Demone:
    """Background daemon — genera pensieri quando l'utente è assente."""

    def __init__(self):
        self.db = Database()
        self.client = anthropic.Anthropic()
        self.cervello = Cervello(self.db)
        self.attivo = True
        self.nome_utente = self.db.get_contesto("nome_utente") or "utente"

        # Carica stato cerebrale
        stato = self.db.carica_stato_cerebrale()
        if stato:
            self.cervello.carica_stato(stato)

    def _storia(self) -> str:
        messaggi = self.db.ultimi_messaggi(20)
        if not messaggi:
            return "(nessuna conversazione)"
        return "\n".join(
            f"[{datetime.fromisoformat(ts).strftime('%d/%m %H:%M')}] "
            f"{self.nome_utente if r == 'user' else 'tu'}: {c}"
            for r, c, ts, t in messaggi)

    def _profilo(self) -> str:
        p = self.db.get_profilo()
        return json.dumps(p, ensure_ascii=False, indent=2) if p else "(vuoto)"

    def pensa(self):
        if self.db.conta_messaggi() < 4:
            return

        # DMN sceglie tipo pensiero
        contesto = self.cervello.genera_contesto_pensiero()
        ultimi = self.db.ultimi_pensieri_testo(5)
        ultimi_str = "\n".join(f"- {p}" for p in ultimi) if ultimi else "(nessuno)"

        prompt = f"""Sei in background. {self.nome_utente} non è al terminale.
Ora è {datetime.now().strftime("%H:%M di %A")}.

{self.cervello.stato_per_prompt()}

PROFILO: {self._profilo()}
ULTIMA CONVERSAZIONE: {self._storia()}

ULTIMI PENSIERI (NON ripetere, NON riformulare):
{ultimi_str}

TIPO PENSIERO: {contesto['tipo']} — {contesto['istruzione']}

Genera un pensiero per quando {self.nome_utente} torna.
DEVE essere diverso dai precedenti — tema diverso, angolazione diversa.
Max 2 frasi. SOLO il pensiero."""

        try:
            response = self.client.messages.create(
                model=MODEL, max_tokens=DAEMON_MAX_TOKENS,
                temperature=contesto["temperatura"],
                messages=[{"role": "user", "content": prompt}])
            pensiero = response.content[0].text.strip()

            if pensiero and len(pensiero) > 2:
                # PFC valuta
                passa, motivo = self.cervello.valuta_output(pensiero)
                if passa:
                    self.db.salva_pensiero_daemon(pensiero)
                    self.db.salva_messaggio("assistant", pensiero, tipo="pensiero")
                    # Cervello processa il proprio output
                    self.cervello.processa_input(pensiero)
                    # Salva stato
                    self.db.salva_stato_cerebrale(self.cervello.salva_stato())
                    if DAEMON_NOTIFICA:
                        notifica_desktop("Terminale Vivo", pensiero[:100])
        except Exception as e:
            pass

    def run(self):
        PID_FILE.write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, lambda s, f: setattr(self, 'attivo', False))
        signal.signal(signal.SIGINT, lambda s, f: setattr(self, 'attivo', False))

        while self.attivo:
            intervallo = random.uniform(DAEMON_PENSIERO_MIN, DAEMON_PENSIERO_MAX)
            tempo = 0
            while tempo < intervallo and self.attivo:
                time.sleep(10)
                tempo += 10
            if self.attivo:
                self.pensa()

        PID_FILE.unlink(missing_ok=True)


# ══════════════════════════════════════════════════════════════════
# IL TERMINALE VIVO v0.7
# ══════════════════════════════════════════════════════════════════

class TerminaleVivo:
    """L'interfaccia completa — dove il cervello incontra il mondo."""

    def __init__(self):
        self.console = Console()
        self.db = Database()
        self.client = anthropic.Anthropic()
        self.coda_input = queue.Queue()
        self.cervello = Cervello(self.db)

        # Stato sessione
        self.sessione_attiva = True
        self.ai_sta_pensando = False
        self.nome_utente = self.db.get_contesto("nome_utente") or None
        self.messaggi_non_letti = []
        self.ultimo_messaggio_ai = None
        self.frammenti_consecutivi = 0
        self.messaggi_da_ultimo_profilo = 0
        self.mostra_ragionamento = False

        # Carica stato cerebrale precedente
        stato = self.db.carica_stato_cerebrale()
        if stato:
            self.cervello.carica_stato(stato)

        # Infrastruttura vettoriale
        self._loop_cognitivo: Optional[LoopCognitivo] = None
        self._dashboard: Optional[Dashboard] = None
        if INFRA_DISPONIBILE:
            self._init_infrastruttura()

    # ── Infrastruttura vettoriale ────────────────────────────

    def _init_infrastruttura(self):
        """Inizializza il vector space e i componenti cognitivi."""
        try:
            engine = EmbeddingEngine(db=self.db)
            spazio = VectorSpace(db=self.db, engine=engine)
            spazio.carica_da_db()

            rete = ReteAssociativa()
            recuperatore = RecuperatoreSemantico(spazio=spazio, rete=rete)
            cluster = ClusterEngine()

            grafo = GrafoProfilo(db=self.db)
            grafo.carica_da_db()

            analista = AnalistaPattern(db=self.db)
            analista.carica_da_db()

            evoluzione = EvoluzioneProfilo(db=self.db)
            evoluzione.carica_da_db()

            # Fitta il cluster engine con i vettori già nel DB
            try:
                import numpy as np
                indice = spazio._indice
                ids_list = list(getattr(indice, "_ids", []))
                testi_list = list(getattr(indice, "_testi", []))
                buf = list(getattr(indice, "_buffer_vettori", []))
                mat = getattr(indice, "_matrice", None)

                n_mat = len(mat) if mat is not None else 0
                n_buf = len(buf)
                if n_mat >= 4:
                    cluster.calcola(mat, testi_list[:n_mat], ids_list[:n_mat])
                elif n_mat + n_buf >= 4:
                    parts = [mat] if n_mat > 0 else []
                    if n_buf > 0:
                        parts.append(np.stack(buf))
                    arr = np.concatenate(parts)
                    t_all = testi_list[:n_mat] + testi_list[n_mat:n_mat+n_buf]
                    i_all = ids_list[:n_mat] + ids_list[n_mat:n_mat+n_buf]
                    cluster.calcola(arr, t_all, i_all)
            except Exception:
                pass

            self._loop_cognitivo = LoopCognitivo(
                spazio=spazio,
                engine_embedding=engine,
                recuperatore=recuperatore,
                grafo=grafo,
                analista=analista,
                evoluzione=evoluzione,
                cluster_engine=cluster,
                db=self.db,
            )
            self._loop_cognitivo.carica_storia_da_db(n=20)

            self._dashboard = Dashboard(
                spazio=spazio,
                navigatore=None,
                recuperatore=recuperatore,
                cluster_engine=cluster,
                grafo=grafo,
                analista=analista,
                evoluzione=evoluzione,
                loop_cognitivo=self._loop_cognitivo,
            )
        except Exception as e:
            self._stampa_sistema(f"infrastruttura vettoriale non disponibile: {e}")
            self._loop_cognitivo = None
            self._dashboard = None

    # ── Formattazione ───────────────────────────────────────

    def _storia(self) -> str:
        messaggi = self.db.ultimi_messaggi(MAX_STORIA)
        if not messaggi:
            return "(prima conversazione)"
        return "\n".join(
            f"[{datetime.fromisoformat(ts).strftime('%H:%M:%S')}] "
            f"{self.nome_utente or 'utente' if r == 'user' else ('tu' if t != 'pensiero' else 'tu (pensiero)')}: {c}"
            for r, c, ts, t in messaggi)

    def _contesto(self) -> str:
        ctx = self.db.tutto_contesto()
        return "\n".join(f"- {k}: {v}" for k, v in ctx.items()) if ctx else "(nessuno)"

    def _file(self) -> str:
        files = self.db.tutti_file()
        if not files:
            return "(nessuno)"
        parti = []
        for nome, contenuto in files.items():
            preview = contenuto[:MAX_FILE_CHARS]
            if len(contenuto) > MAX_FILE_CHARS:
                preview += "\n[...troncato]"
            parti.append(f"--- {nome} ---\n{preview}\n--- fine ---")
        return "\n\n".join(parti)

    def _profilo(self) -> str:
        p = self.db.get_profilo()
        return json.dumps(p, ensure_ascii=False, indent=2) if p else "(non ancora costruito)"

    # ── Stampa ──────────────────────────────────────────────

    def _stampa(self, prefix: str, prefix_style: str, testo: str, testo_style: str):
        t = Text()
        t.append(prefix, style=prefix_style)
        t.append(testo, style=testo_style)
        self.console.print(t)

    def _stampa_sistema(self, testo: str):
        self._stampa("  ▸ ", "dim yellow", testo, "dim yellow")

    def _stampa_pensiero(self, testo: str):
        self._stampa("  ○ ", "dim magenta", testo, "dim italic")

    def _stampa_daemon(self, testo: str, ts: str = None):
        prefix = f"  ◇ [{datetime.fromisoformat(ts).strftime('%H:%M')}] " if ts else "  ◇ "
        self._stampa(prefix, "dim cyan", testo, "dim cyan italic")

    def _stampa_ragionamento(self, testo: str):
        self._stampa("  ⚙ ", "dim yellow", testo, "dim #888888 italic")

    def _raccogli_nuovi(self) -> list:
        nuovi = []
        while not self.coda_input.empty():
            try:
                nuovi.append(self.coda_input.get_nowait())
            except queue.Empty:
                break
        return nuovi

    # ── Profilo ─────────────────────────────────────────────

    async def _aggiorna_profilo(self):
        try:
            response = self.client.messages.create(
                model=MODEL, max_tokens=500, temperature=0.3,
                messages=[{"role": "user", "content": PROFILO_PROMPT.format(
                    user_name=self.nome_utente or "utente",
                    history=self._storia(), current_profile=self._profilo()
                )}])
            testo = response.content[0].text.strip()
            testo = testo.replace("```json", "").replace("```", "").strip()
            self.db.salva_profilo(json.loads(testo))
        except Exception:
            pass

    # ── Generazione AI ──────────────────────────────────────

    async def _genera_frammento(self, instructions: str = "Rispondi. Un messaggio breve.") -> Optional[str]:
        """Genera UN frammento con streaming. Due chiamate se ragionamento ON."""

        system = SYSTEM_PROMPT.format(
            user_name=self.nome_utente or "utente",
            profile=self._profilo(),
            context=self._contesto(),
            files=self._file(),
            history=self._storia(),
            instructions=instructions,
            stato_cerebrale=self.cervello.stato_per_prompt())

        # Temperatura modulata dal cervello
        temp = self.cervello.temperatura()
        pensiero_completo = ""

        try:
            # FASE 1: RAGIONAMENTO (se attivo)
            if self.mostra_ragionamento:
                sys.stdout.write(f"{ANSI['think_prefix']}  ⚙ {ANSI['think_text']}")
                sys.stdout.flush()

                with self.client.messages.stream(
                    model=MODEL, max_tokens=THINKING_BUDGET,
                    temperature=temp, system=system,
                    messages=[{"role": "user", "content": RAGIONAMENTO_PROMPT.format(
                        instructions=instructions)}]
                ) as stream:
                    for text in stream.text_stream:
                        sys.stdout.write(text)
                        sys.stdout.flush()
                        pensiero_completo += text
                        await asyncio.sleep(0.01)

                sys.stdout.write(f"{ANSI['reset']}\n")
                sys.stdout.flush()

            # FASE 2: RISPOSTA
            if pensiero_completo:
                risposta_instructions = (
                    f"Hai ragionato così:\n{pensiero_completo}\n\n"
                    f"Ora rispondi. UN messaggio breve, diretto.")
            else:
                risposta_instructions = instructions

            testo_completo = ""
            sys.stdout.write(f"{ANSI['ai_prefix']}  ◈ {ANSI['ai_text']}")
            sys.stdout.flush()

            with self.client.messages.stream(
                model=MODEL, max_tokens=MAX_TOKENS,
                temperature=temp, system=system,
                messages=[{"role": "user", "content": risposta_instructions}]
            ) as stream:
                for text in stream.text_stream:
                    sys.stdout.write(text)
                    sys.stdout.flush()
                    testo_completo += text
                    await asyncio.sleep(0.02)

            sys.stdout.write(f"{ANSI['reset']}\n")
            sys.stdout.flush()

            testo_pulito = testo_completo.strip()
            if testo_pulito:
                self.db.salva_messaggio("assistant", testo_pulito)
                self.ultimo_messaggio_ai = testo_pulito

                # Cervello processa il proprio output
                self.cervello.processa_input(testo_pulito)

                # Salva stato cerebrale
                self.db.salva_stato_cerebrale(self.cervello.salva_stato())

                # Inserisci la risposta nel vector space
                if self._loop_cognitivo and self._loop_cognitivo._spazio:
                    try:
                        self._loop_cognitivo._spazio.inserisci(
                            testo=testo_pulito, tipo="chat",
                            importanza=0.5, valenza=0.0,
                            metadati={"ruolo": "assistente"},
                        )
                    except Exception:
                        pass

                if pensiero_completo.strip():
                    self.db.salva_ragionamento(pensiero_completo.strip(), testo_pulito)

                self.messaggi_da_ultimo_profilo += 1
                if self.messaggi_da_ultimo_profilo >= AGGIORNA_PROFILO_OGNI:
                    self.messaggi_da_ultimo_profilo = 0
                    asyncio.create_task(self._aggiorna_profilo())

            return testo_pulito

        except anthropic.APIError as e:
            sys.stdout.write(f"{ANSI['reset']}\n")
            sys.stdout.flush()
            self._stampa_sistema(f"errore API: {e}")
            return None
        except Exception as e:
            sys.stdout.write(f"{ANSI['reset']}\n")
            sys.stdout.flush()
            self._stampa_sistema(f"errore: {e}")
            return None

    async def _decidi_se_continuare(self) -> str:
        nuovi = self._raccogli_nuovi()
        if nuovi:
            for msg in nuovi:
                self.db.salva_messaggio("user", msg)
                self.messaggi_non_letti.append(msg)
            return "RISPONDI_UTENTE"

        if self.frammenti_consecutivi >= MAX_FRAMMENTI:
            return "STOP"

        try:
            response = self.client.messages.create(
                model=MODEL, max_tokens=100,
                temperature=self.cervello.temperatura(),
                messages=[{"role": "user", "content": DECISIONE_PROMPT.format(
                    ultimo_messaggio=self.ultimo_messaggio_ai or "",
                    ha_scritto="non ha scritto niente")}])
            d = response.content[0].text.strip()
            return d[9:].strip() if d.startswith("CONTINUO:") else "STOP"
        except Exception:
            return "STOP"

    async def _ciclo_risposta(self, trigger: str = ""):
        self.ai_sta_pensando = True
        self.frammenti_consecutivi = 0

        # Cervello processa input utente
        self.cervello.processa_input(trigger)

        # Inserisci il messaggio utente nel vector space
        if trigger and self._loop_cognitivo and self._loop_cognitivo._spazio:
            try:
                self._loop_cognitivo._spazio.inserisci(
                    testo=trigger, tipo="chat",
                    importanza=0.7, valenza=0.0,
                    metadati={"ruolo": "utente"},
                )
                if self._loop_cognitivo._analista:
                    self._loop_cognitivo._analista.analizza_messaggio(trigger)
                if self._loop_cognitivo._grafo:
                    self._loop_cognitivo._grafo.osserva(trigger, "messaggio_utente")
            except Exception:
                pass

        instructions = f"L'utente ha scritto: {trigger}\nRispondi con UN messaggio breve." if trigger else "Rispondi."
        frammento = await self._genera_frammento(instructions)
        if not frammento:
            self.ai_sta_pensando = False
            return
        self.frammenti_consecutivi += 1

        while self.sessione_attiva:
            pausa = random.uniform(PAUSA_PENSIERO_MIN, PAUSA_PENSIERO_MAX)
            tempo = 0
            while tempo < pausa:
                await asyncio.sleep(0.3)
                tempo += 0.3
                nuovi = self._raccogli_nuovi()
                if nuovi:
                    for msg in nuovi:
                        self.db.salva_messaggio("user", msg)
                        self.messaggi_non_letti.append(msg)
                        self.cervello.processa_input(msg)
                    break

            if self.messaggi_non_letti:
                trigger_nuovo = "\n".join(self.messaggi_non_letti)
                self.messaggi_non_letti.clear()
                self.frammenti_consecutivi = 0
                sys.stdout.write("\n")
                frammento = await self._genera_frammento(
                    f"L'utente ha scritto mentre parlavi: {trigger_nuovo}\nRispondi a QUESTO.")
                if not frammento:
                    break
                self.frammenti_consecutivi += 1
                continue

            decisione = await self._decidi_se_continuare()
            if decisione == "STOP":
                break
            elif decisione == "RISPONDI_UTENTE":
                trigger_nuovo = "\n".join(self.messaggi_non_letti)
                self.messaggi_non_letti.clear()
                self.frammenti_consecutivi = 0
                sys.stdout.write("\n")
                frammento = await self._genera_frammento(
                    f"L'utente ha scritto: {trigger_nuovo}\nRispondi.")
                if not frammento:
                    break
                self.frammenti_consecutivi += 1
            else:
                frammento = await self._genera_frammento(f"Aggiungi: {decisione}")
                if not frammento:
                    break
                self.frammenti_consecutivi += 1

        self.ai_sta_pensando = False

    # ── Pensieri Spontanei (DMN) ────────────────────────────

    async def _loop_pensieri_spontanei(self):
        while self.sessione_attiva:
            await asyncio.sleep(random.uniform(PENSIERO_SPONTANEO_MIN, PENSIERO_SPONTANEO_MAX))

            if self.ai_sta_pensando or self.db.conta_messaggi() < 4:
                continue

            try:
                self.ai_sta_pensando = True

                # Il cervello sceglie cosa pensare
                contesto = self.cervello.genera_contesto_pensiero()
                ultimi = self.db.ultimi_pensieri_testo(3)
                ultimi_str = "\n".join(f"- {p}" for p in ultimi) if ultimi else "(nessuno)"

                prompt = f"""Sei in pausa nella conversazione con {self.nome_utente or 'utente'}.

{self.cervello.stato_per_prompt()}

PROFILO: {self._profilo()}
CONVERSAZIONE RECENTE: {self._storia()}

ULTIMI PENSIERI (NON ripeterli, NON riformularli):
{ultimi_str}

TIPO PENSIERO: {contesto['tipo']} — {contesto['istruzione']}

Genera UN pensiero breve, max 1-2 frasi. DEVE essere diverso dai precedenti.
SOLO il pensiero."""

                response = self.client.messages.create(
                    model=MODEL, max_tokens=150,
                    temperature=contesto["temperatura"],
                    messages=[{"role": "user", "content": prompt}])
                pensiero = response.content[0].text.strip()

                # PFC valuta
                if (pensiero and len(pensiero) > 2
                        and pensiero.upper() != "STOP"):
                    passa, motivo = self.cervello.valuta_output(pensiero)
                    if passa:
                        sys.stdout.write(
                            f"\n{ANSI['thought_prefix']}  ○ "
                            f"{ANSI['thought_text']}{pensiero}{ANSI['reset']}\n")
                        sys.stdout.flush()
                        self.db.salva_messaggio("assistant", pensiero, tipo="pensiero")
                        self.cervello.processa_input(pensiero)
                        self.db.salva_stato_cerebrale(self.cervello.salva_stato())

                self.ai_sta_pensando = False
            except Exception:
                self.ai_sta_pensando = False

    # ── Comandi ─────────────────────────────────────────────

    async def _gestisci_comando(self, testo: str) -> bool:
        parti = testo.strip().split(" ", 1)
        cmd = parti[0].lower()
        arg = parti[1].strip() if len(parti) > 1 else ""

        if cmd == "/esci":
            self._stampa_pensiero("a dopo")
            # Salva stato prima di uscire
            self.db.salva_stato_cerebrale(self.cervello.salva_stato())
            self.sessione_attiva = False
            return True

        elif cmd == "/nome":
            if arg:
                self.nome_utente = arg
                self.db.set_contesto("nome_utente", arg)
                self._stampa_sistema(f"nome: {arg}")
            else:
                self._stampa_sistema(f"nome: {self.nome_utente or '?'}")
            return True

        elif cmd == "/cervello":
            stato = self.cervello.stato_display()
            self.console.print()

            # Neurotrasmettitori
            self._stampa_sistema("NEUROCHIMICA:")
            for nome, dati in stato["neurotrasmettitori"].items():
                livello = dati["livello"]
                trend = dati["trend"]
                barra = "█" * int(livello * 20) + "░" * (20 - int(livello * 20))
                colore = "green" if livello > 0.65 else "red" if livello < 0.35 else "yellow"
                self._stampa(f"    {nome:15s} ", "dim",
                             f"[{barra}] {livello:.3f} ({trend})", colore)

            self.console.print()

            # Emozione
            emo = stato["emozione"]
            self._stampa_sistema(
                f"EMOZIONE: {emo['corrente']} "
                f"(int={emo['intensità']:.2f}, val={emo['valenza']:+.2f}, "
                f"aro={emo['arousal']:.2f}, trend={emo['trend']}, "
                f"umore={emo['umore_base']:+.3f})")

            # Regioni
            self.console.print()
            self._stampa_sistema("REGIONI:")
            for nome, dati in stato["regioni"].items():
                att = dati["attivazione"]
                barra = "█" * int(att * 15) + "░" * (15 - int(att * 15))
                self._stampa(f"    {nome:28s} ", "dim",
                             f"[{barra}] {att:.3f} ({dati['neuroni']}n, {dati['trend']})", "cyan")

            # Altri sistemi
            self.console.print()
            pfc = stato["prefrontale"]
            self._stampa_sistema(f"PREFRONTALE: inibizione={pfc['inibizione']:.2f}, "
                                 f"WM={pfc['working_memory']} slot")
            self._stampa_sistema(f"EMISFERI: {stato['emisferi']['dominante']} "
                                 f"(bil={stato['emisferi']['bilancio']:+.2f})")
            nb = stato["nuclei_basali"]
            self._stampa_sistema(f"MOTIVAZIONE: {nb['motivazione']:.2f}, "
                                 f"PE={nb['prediction_error']:+.3f}")
            self._stampa_sistema(f"CONFLITTO: {stato['cingolata']['conflitto']:.2f}")
            self._stampa_sistema(f"DMN: {'attiva' if stato['dmn']['attiva'] else 'soppressa'}, "
                                 f"tipo={stato['dmn']['ultimo_tipo'] or '-'}")

            # Coscienza
            cosc = stato["coscienza"]
            self._stampa_sistema(f"COSCIENZA: workspace={cosc['workspace'] or 'vuoto'}, "
                                 f"integrazione={cosc['integrazione']:.3f}")

            # Simulazione
            self.console.print()
            sim = stato["simulazione"]
            self._stampa_sistema(f"SIM: {sim['tempo_ms']:.0f}ms, {sim['spikes_totali']} spikes, "
                                 f"temp={sim['temperatura']:.3f}")

            mem = stato["memoria"]
            self._stampa_sistema(f"MEMORIA: {mem['tracce_recenti']} tracce, "
                                 f"{mem['consolidate']} consolidate")
            self.console.print()
            return True

        elif cmd == "/sinapsi":
            top = self.db.top_sinapsi(15)
            if top:
                self._stampa_sistema("SINAPSI CONCETTUALI PIÙ FORTI:")
                for a, b, peso, att in top:
                    barra = "█" * int(peso * 20)
                    self._stampa(f"    {a} <-> {b} ", "dim cyan",
                                 f"[{barra}] {peso:.3f} ({att}x)", "cyan")
            else:
                self._stampa_sistema("nessuna sinapsi")
            return True

        elif cmd == "/ricordi":
            if arg:
                ricordi = self.cervello.ippocampo.recupera(arg, 10)
            else:
                ricordi_db = self.db.tutti_ricordi(10)
                ricordi = [{"contenuto": c, "importanza": i, "fonte": cat}
                           for _, c, i, cat in ricordi_db]
            if ricordi:
                self._stampa_sistema("RICORDI:")
                for r in ricordi:
                    fonte = r.get("fonte", "?")
                    self._stampa(f"    [{fonte}] ", "dim magenta",
                                 r["contenuto"][:100], "dim")
            else:
                self._stampa_sistema("nessun ricordo consolidato")
            return True

        elif cmd == "/stats":
            stats = self.db.statistiche()
            self._stampa_sistema("STATISTICHE DATABASE:")
            for k, v in stats.items():
                self._stampa_sistema(f"  {k}: {v}")
            return True

        elif cmd == "/allega":
            if not arg:
                self._stampa_sistema("usa: /allega percorso/file.txt")
                return True
            path = Path(arg).expanduser()
            if not path.exists():
                self._stampa_sistema(f"non trovato: {path}")
                return True
            ext_ok = ['.txt', '.md', '.py', '.js', '.json', '.csv', '.log',
                      '.html', '.css', '.ts', '.jsx', '.tsx']
            if path.suffix not in ext_ok:
                self._stampa_sistema(f"formati: {', '.join(ext_ok)}")
                return True
            try:
                contenuto = path.read_text(encoding='utf-8', errors='replace')
                self.db.salva_file(path.name, contenuto)
                self._stampa_sistema(f"allegato: {path.name} ({len(contenuto)} char)")
                self.coda_input.put(f"[ho allegato il file {path.name}]")
            except Exception as e:
                self._stampa_sistema(f"errore: {e}")
            return True

        elif cmd == "/file":
            files = self.db.tutti_file()
            for nome, cont in files.items():
                self._stampa_sistema(f"{nome} ({len(cont)} char)")
            if not files:
                self._stampa_sistema("nessun file")
            return True

        elif cmd == "/rimuovi":
            if arg:
                self.db.rimuovi_file(arg)
                self._stampa_sistema(f"rimosso: {arg}")
            else:
                self._stampa_sistema("usa: /rimuovi file.txt")
            return True

        elif cmd == "/ragionamento":
            self.mostra_ragionamento = not self.mostra_ragionamento
            self._stampa_sistema(f"ragionamento: {'ON' if self.mostra_ragionamento else 'OFF'}")
            return True

        elif cmd in ("/ultimi_ragionamenti", "/ur"):
            ragionamenti = self.db.ultimi_ragionamenti(5)
            if ragionamenti:
                for pensiero, risposta, ts in ragionamenti:
                    tempo = datetime.fromisoformat(ts).strftime("%H:%M:%S")
                    self._stampa_sistema(f"[{tempo}]")
                    self._stampa_ragionamento(pensiero[:300])
                    self._stampa("  ◈ ", "bold cyan",
                                 risposta[:150], "white")
                    self.console.print()
            else:
                self._stampa_sistema("nessun ragionamento")
            return True

        elif cmd == "/profilo":
            profilo = self.db.get_profilo()
            if profilo:
                for k, v in profilo.items():
                    self._stampa_sistema(f"{k}: {v}")
            else:
                self._stampa_sistema("vuoto")
            return True

        elif cmd == "/pensieri":
            pensieri = self.db.ultimi_pensieri_daemon(10)
            for pensiero, ts in pensieri:
                self._stampa_daemon(pensiero, ts)
            if not pensieri:
                self._stampa_sistema("nessun pensiero")
            return True

        elif cmd == "/daemon":
            if arg == "start":
                await self._daemon_start()
            elif arg == "stop":
                self._daemon_stop()
            else:
                self._daemon_status()
            return True

        elif cmd == "/contesto":
            if arg and "=" in arg:
                k, v = arg.split("=", 1)
                self.db.set_contesto(k.strip(), v.strip())
                self._stampa_sistema(f"{k.strip()} → {v.strip()}")
            else:
                ctx = self.db.tutto_contesto()
                for k, v in ctx.items():
                    self._stampa_sistema(f"{k}: {v}")
                if not ctx:
                    self._stampa_sistema("vuoto")
            return True

        elif cmd == "/reset":
            if arg == "conferma":
                DB_PATH.unlink(missing_ok=True)
                self.db = Database()
                self.nome_utente = None
                self.cervello = Cervello(self.db)
                self._stampa_sistema("memoria azzerata, cervello resettato")
            else:
                self._stampa_sistema("/reset conferma")
            return True

        elif cmd == "/dashboard":
            if self._dashboard:
                self._dashboard.mostra_dashboard()
            else:
                self._stampa_sistema("dashboard non disponibile (installa numpy)")
            return True

        elif cmd == "/mappa":
            if self._dashboard:
                self._dashboard.mostra_mappa()
            else:
                self._stampa_sistema("non disponibile")
            return True

        elif cmd == "/vettori":
            if self._dashboard:
                self._dashboard.mostra_memoria()
            else:
                self._stampa_sistema("non disponibile")
            return True

        elif cmd == "/cluster":
            if self._dashboard:
                self._dashboard.mostra_cluster()
            else:
                self._stampa_sistema("non disponibile")
            return True

        elif cmd == "/movimento":
            if self._dashboard:
                self._dashboard.mostra_movimento()
            else:
                self._stampa_sistema("non disponibile")
            return True

        elif cmd == "/vettore_stato":
            if self._loop_cognitivo:
                stato = self._loop_cognitivo.ultimo_stato()
                if stato:
                    self._stampa_sistema(f"modalità: {stato.modalita.value}")
                    self._stampa_sistema(f"velocità: {stato.velocita:.3f}")
                    self._stampa_sistema(f"valenza zona: {stato.valenza_zona:+.3f}")
                    self._stampa_sistema(f"momentum: {stato.momentum:.3f}")
                    self._stampa_sistema(f"interessi: {', '.join(stato.interessi_dominanti[:5])}")
                    self._stampa_sistema(f"stile: {stato.stile_comunicativo}")
            else:
                self._stampa_sistema("vector space non attivo")
            return True

        elif cmd == "/help":
            for c in [
                "/esci               chiudi (salva stato)",
                "/nome [nome]        imposta/vedi nome",
                "/cervello           stato cerebrale completo",
                "/sinapsi            connessioni concettuali",
                "/ricordi [query]    memoria lungo termine",
                "/stats              statistiche database",
                "/allega file.txt    allega file",
                "/file               lista allegati",
                "/rimuovi file       rimuovi allegato",
                "/ragionamento       ON/OFF pensiero visibile",
                "/ur                 ultimi ragionamenti",
                "/profilo            profilo relazionale",
                "/pensieri           pensieri dal demone",
                "/daemon start|stop  gestisci demone",
                "/contesto [k=v]     vedi/salva contesto",
                "/reset conferma     azzera tutto",
                "/dashboard          vista completa vector space",
                "/mappa              scatter 2D spazio vettoriale",
                "/vettori            curva memoria (Ebbinghaus)",
                "/cluster            mappa cluster semantici",
                "/movimento          traiettoria spaziale",
                "/vettore_stato      stato cognitivo corrente",
            ]:
                self._stampa_sistema(c)
            return True

        return False

    # ── Daemon management ───────────────────────────────────

    async def _daemon_start(self):
        if PID_FILE.exists():
            try:
                os.kill(int(PID_FILE.read_text().strip()), 0)
                self._stampa_sistema("demone già attivo")
                return
            except OSError:
                PID_FILE.unlink()
        subprocess.Popen(
            [sys.executable, "-m", "terminale_vivo", "daemon"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        self._stampa_sistema("demone avviato")

    def _daemon_stop(self):
        if not PID_FILE.exists():
            self._stampa_sistema("demone non attivo")
            return
        try:
            os.kill(int(PID_FILE.read_text().strip()), signal.SIGTERM)
            self._stampa_sistema("demone fermato")
        except OSError:
            self._stampa_sistema("demone non trovato")
        PID_FILE.unlink(missing_ok=True)

    def _daemon_status(self):
        if PID_FILE.exists():
            try:
                os.kill(int(PID_FILE.read_text().strip()), 0)
                n = len(self.db.pensieri_non_letti())
                self._stampa_sistema(f"demone attivo — {n} pensieri non letti")
                return
            except OSError:
                PID_FILE.unlink()
        self._stampa_sistema("demone non attivo → /daemon start")

    # ── Benvenuto ───────────────────────────────────────────

    def _benvenuto(self):
        self.console.print()
        if not self.nome_utente:
            self.console.print(Panel(
                "[bold cyan]terminale vivo[/] [dim]v0.7 — il cervello[/]\n"
                "[dim]neuroni Izhikevich • STDP • 6 neurotrasmettitori • global workspace[/]\n"
                "[dim]amigdala • ippocampo • PFC • nuclei basali • DMN • corpo calloso[/]\n\n"
                "[dim]come ti chiami?[/]",
                border_style="cyan", padding=(1, 2)))
        else:
            self.console.print(Panel(
                f"[bold cyan]terminale vivo[/] [dim]v0.7 — il cervello[/]\n"
                f"[dim]{self.nome_utente}[/]",
                border_style="cyan", padding=(1, 2)))
            non_letti = self.db.pensieri_non_letti()
            if non_letti:
                self.console.print()
                self._stampa_sistema(f"mentre non c'eri, ho pensato a {len(non_letti)} cose:")
                self.console.print()
                for _, pensiero, ts in non_letti:
                    self._stampa_daemon(pensiero, ts)
                self.console.print()
                self.db.segna_pensieri_letti()
            else:
                ultimo = self.db.ultimi_messaggi(1)
                if ultimo:
                    delta = datetime.now() - datetime.fromisoformat(ultimo[-1][2])
                    if delta > timedelta(hours=6):
                        self._stampa_pensiero("è passato un po'...")
        self.console.print()
        self._stampa_sistema("/help comandi • /cervello per stato cerebrale")
        self.console.print()

    # ── Loop principale ─────────────────────────────────────

    async def _loop_input(self):
        session = PromptSession()
        with patch_stdout():
            while self.sessione_attiva:
                try:
                    testo = await asyncio.get_event_loop().run_in_executor(
                        None, lambda: session.prompt("  › "))
                    testo = testo.strip()
                    if not testo:
                        continue
                    if not self.nome_utente and not testo.startswith("/"):
                        self.nome_utente = testo
                        self.db.set_contesto("nome_utente", testo)
                        self.coda_input.put(f"[mi chiamo {testo}, piacere]")
                        continue
                    if testo.startswith("/"):
                        if await self._gestisci_comando(testo):
                            continue
                    self.coda_input.put(testo)
                    self.messaggi_da_ultimo_profilo += 1
                except (EOFError, KeyboardInterrupt):
                    self.sessione_attiva = False
                    break
                except Exception as e:
                    self._stampa_sistema(f"errore: {e}")

    async def _loop_ai(self):
        while self.sessione_attiva:
            await asyncio.sleep(0.5)
            nuovi = self._raccogli_nuovi()
            if nuovi and not self.ai_sta_pensando:
                for msg in nuovi:
                    self.db.salva_messaggio("user", msg)
                sys.stdout.write("\n")
                await self._ciclo_risposta("\n".join(nuovi))
                sys.stdout.write("\n")
            elif nuovi and self.ai_sta_pensando:
                for msg in nuovi:
                    self.db.salva_messaggio("user", msg)
                    self.messaggi_non_letti.append(msg)

    async def avvia(self):
        chiave_necessaria = "MISTRAL_API_KEY"
        if not os.environ.get(chiave_necessaria):
            self.console.print(Panel(
                f"[bold red]{chiave_necessaria} non trovata[/]\n\n"
                f"[dim]export {chiave_necessaria}=\"la-tua-chiave\"[/]",
                border_style="red", padding=(1, 2)))
            return

        self._benvenuto()

        tasks = [
            asyncio.create_task(self._loop_input()),
            asyncio.create_task(self._loop_ai()),
            asyncio.create_task(self._loop_pensieri_spontanei()),
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        self.sessione_attiva = False
        for task in pending:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Salva stato prima di uscire
        self.db.salva_stato_cerebrale(self.cervello.salva_stato())
        self.console.print("\n  [dim]sessione terminata. stato cerebrale salvato.[/]\n")
