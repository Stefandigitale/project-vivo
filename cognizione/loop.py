"""
COGNIZIONE/LOOP — Il loop cognitivo model-agnostico.

Questo è il cuore del sistema: la pipeline completa che trasforma
ogni input dell'utente in una risposta arricchita dall'infrastruttura.

Pipeline per ogni messaggio:
  1. EMBED   — Trasforma il testo in vettore (locale o API)
  2. POSIZIONA — Aggiorna la posizione nello spazio vettoriale
  3. PROFILO — Analizza il messaggio per il profilo utente
  4. CONTESTO — Assembla il contesto ricco (memoria + profilo + stato)
  5. GENERA  — Chiama il modello con il contesto assemblato
  6. SALVA   — Persiste la risposta nel vector space
  7. AGGIORNA — Aggiorna profilo, navigatore, snapshot evoluzione

Il LoopCognitivo è model-agnostico: qualsiasi Provider può essere
passato come argomento. La pipeline è la stessa per Mistral, Anthropic,
o qualsiasi altro modello futuro.

Modalità di operazione:
  - stream=True:  yield token per token (per interfaccia terminale live)
  - stream=False: restituisce la risposta completa (per uso programmato)

Pensieri spontanei:
  Il loop può anche generare "pensieri" autonomi quando l'utente
  non sta scrivendo — trigger basati su posizione spaziale
  (una zona non visitata da molto) o su pattern del profilo.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Generator, Iterator, List, Optional, Tuple

from terminale_vivo.cognizione.contesto import AssemblatoreContesto, ContestoAssemblato
from terminale_vivo.cognizione.stato import GestoreStatoCognitivo, StatoCognitivo


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

IMPORTANZA_UTENTE_DEFAULT = 0.7      # Importanza vettore per messaggi utente
IMPORTANZA_ASSISTENTE_DEFAULT = 0.5  # Importanza vettore per risposte assistente
VALENZA_NEUTRALE = 0.0
MAX_STORIA_LOOP = 40                 # Messaggi in storia (prima del filtraggio contesto)
INTERVALLO_SNAPSHOT_MESSAGGI = 10    # Scatta snapshot profilo ogni N messaggi
SOGLIA_PENSIERO_SPONTANEO = 120.0    # Secondi di silenzio prima di un pensiero spontaneo


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class RisultatoLoop:
    """Esito di un ciclo del loop cognitivo."""
    testo_risposta: str
    stato_cognitivo: Optional[StatoCognitivo]
    contesto_usato: Optional[ContestoAssemblato]
    id_vettore_utente: Optional[int]
    id_vettore_assistente: Optional[int]
    tempo_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def per_log(self) -> str:
        """Sintesi per logging."""
        tok = f"{len(self.testo_risposta)//4} tok stimati"
        stato_str = self.stato_cognitivo.descrizione_breve() if self.stato_cognitivo else "nessuno stato"
        return f"loop: {self.tempo_ms:.0f}ms | {tok} | {stato_str}"


@dataclass
class PensieroSpontaneo:
    """Un pensiero generato autonomamente dal sistema."""
    testo: str
    trigger: str               # Cosa ha scatenato il pensiero
    importanza: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ══════════════════════════════════════════════════════════════════
# LOOP COGNITIVO
# ══════════════════════════════════════════════════════════════════

class LoopCognitivo:
    """
    Orchestratore della pipeline cognitiva completa.

    Collega tutti i componenti dell'infrastruttura in un unico
    ciclo di elaborazione model-agnostico.

    Uso base:
        loop = LoopCognitivo(
            provider=mistral_provider,
            spazio=spazio,
            recuperatore=recuperatore,
            grafo=grafo,
            analista=analista,
            evoluzione=evoluzione,
            cluster_engine=cluster_engine,
            db=db,
        )

        # Risposta streaming
        for token in loop.processa_stream("come funziona asyncio?"):
            print(token, end="", flush=True)

        # Risposta completa
        risultato = loop.processa("come funziona asyncio?")
        print(risultato.testo_risposta)

    Il LoopCognitivo mantiene la propria storia conversazionale
    e la aggiorna ad ogni ciclo.
    """

    def __init__(
        self,
        provider=None,
        spazio=None,
        engine_embedding=None,
        recuperatore=None,
        grafo=None,
        analista=None,
        evoluzione=None,
        cluster_engine=None,
        db=None,
        system_base: str = "",
        budget_token: int = 6000,
        temperatura: float = 0.7,
        max_token_risposta: int = 2000,
    ):
        self._provider = provider
        self._spazio = spazio
        self._engine = engine_embedding
        self._recuperatore = recuperatore
        self._grafo = grafo
        self._analista = analista
        self._evoluzione = evoluzione
        self._cluster_engine = cluster_engine
        self._db = db

        self._system_base = system_base
        self._temperatura = temperatura
        self._max_token = max_token_risposta

        # Storia conversazionale
        self._storia: List[Dict[str, str]] = []

        # Componenti interni
        self._assemblatore = AssemblatoreContesto(
            spazio=spazio,
            recuperatore=recuperatore,
            grafo_profilo=grafo,
            analista_pattern=analista,
            evoluzione=evoluzione,
            budget_token=budget_token,
        )
        self._gestore_stato = GestoreStatoCognitivo()

        # Contatori
        self._n_messaggi = 0
        self._ultimo_timestamp_risposta: float = time.time()

        # Lock per thread safety
        self._lock = threading.Lock()

    # ── Pipeline principale ───────────────────────────────────

    def processa(
        self,
        messaggio_utente: str,
        system_override: str = None,
    ) -> RisultatoLoop:
        """
        Elabora un messaggio e restituisce la risposta completa.

        Args:
            messaggio_utente: Il testo del messaggio.
            system_override:  System prompt alternativo (opzionale).

        Returns:
            RisultatoLoop con risposta e metadati.
        """
        t0 = time.monotonic()
        tokens_accumulati: List[str] = []

        for token in self.processa_stream(messaggio_utente, system_override):
            tokens_accumulati.append(token)

        risposta = "".join(tokens_accumulati)
        tempo_ms = (time.monotonic() - t0) * 1000

        # L'ultimo stato calcolato durante lo stream
        stato = self._gestore_stato.stato_corrente()

        return RisultatoLoop(
            testo_risposta=risposta,
            stato_cognitivo=stato,
            contesto_usato=None,  # non esposto dallo stream
            id_vettore_utente=None,
            id_vettore_assistente=None,
            tempo_ms=tempo_ms,
        )

    def processa_stream(
        self,
        messaggio_utente: str,
        system_override: str = None,
    ) -> Iterator[str]:
        """
        Elabora un messaggio e yield token per token.

        La pipeline completa:
        1. Analizza il messaggio (profilo, embedding)
        2. Assembla il contesto
        3. Genera la risposta in streaming
        4. Salva e aggiorna lo stato

        Yields:
            Singoli token della risposta.
        """
        with self._lock:
            # ── Step 1: Analisi e profilo ──────────────────
            if self._analista:
                try:
                    self._analista.analizza_messaggio(messaggio_utente)
                except Exception:
                    pass

            if self._grafo:
                try:
                    self._grafo.osserva(messaggio_utente, "messaggio_utente")
                except Exception:
                    pass

            # ── Step 2: Embedding + posizione ─────────────
            id_vettore_utente = None
            if self._spazio and self._engine:
                try:
                    vettore = self._engine.embed(messaggio_utente)
                    id_vettore_utente = self._spazio.inserisci(
                        testo=messaggio_utente,
                        tipo="chat",
                        importanza=IMPORTANZA_UTENTE_DEFAULT,
                        valenza=self._stima_valenza(messaggio_utente),
                        metadati={"ruolo": "utente", "n_msg": self._n_messaggi},
                    )
                except Exception:
                    pass

            # ── Step 3: Aggiorna stato cognitivo ──────────
            stato = self._gestore_stato.aggiorna(
                spazio=self._spazio,
                grafo=self._grafo,
                analista=self._analista,
                evoluzione=self._evoluzione,
                cluster_engine=self._cluster_engine,
            )

            # ── Step 4: Assembla contesto ─────────────────
            system_prompt = system_override or self._system_base

            # Arricchisci con lo stato cognitivo
            istruzioni_stato = stato.per_prompt()
            if istruzioni_stato:
                if system_prompt:
                    system_prompt = system_prompt + "\n\n" + istruzioni_stato
                else:
                    system_prompt = istruzioni_stato

            contesto = self._assemblatore.assembla(
                messaggio_utente=messaggio_utente,
                storia=self._storia.copy(),
                system_base=system_prompt,
            )

            # ── Step 5: Aggiungi il messaggio utente alla storia ──
            self._storia.append({"role": "user", "content": messaggio_utente})
            if len(self._storia) > MAX_STORIA_LOOP:
                self._storia = self._storia[-MAX_STORIA_LOOP:]

        # ── Step 6: Genera risposta (fuori dal lock per non bloccare) ──
        risposta_chunks: List[str] = []
        id_vettore_assistente = None

        if self._provider:
            try:
                for token in self._provider.stream(
                    messaggi=contesto.messaggi,
                    system=contesto.system_prompt,
                    temperature=self._temperatura,
                    max_tokens=self._max_token,
                ):
                    risposta_chunks.append(token)
                    yield token
            except Exception as e:
                errore = f"[errore generazione: {e}]"
                risposta_chunks.append(errore)
                yield errore
        else:
            # Nessun provider: risposta di fallback (utile per testing)
            fallback = "[nessun provider configurato]"
            risposta_chunks.append(fallback)
            yield fallback

        # ── Step 7: Post-elaborazione (aggiorna stato con risposta) ──
        with self._lock:
            risposta_completa = "".join(risposta_chunks)

            # Aggiungi alla storia
            self._storia.append({"role": "assistant", "content": risposta_completa})

            # Salva la risposta nel vector space
            if self._spazio:
                try:
                    id_vettore_assistente = self._spazio.inserisci(
                        testo=risposta_completa,
                        tipo="chat",
                        importanza=IMPORTANZA_ASSISTENTE_DEFAULT,
                        valenza=self._stima_valenza(risposta_completa),
                        metadati={
                            "ruolo": "assistente",
                            "n_msg": self._n_messaggi,
                            "in_risposta_a": id_vettore_utente,
                        },
                    )
                except Exception:
                    pass

            # Aggiorna associazioni tra risposta e messaggio
            if (self._recuperatore and
                    hasattr(self._recuperatore, "_rete") and
                    self._recuperatore._rete and
                    id_vettore_utente and id_vettore_assistente):
                try:
                    self._recuperatore._rete.registra_co_attivazione(
                        [id_vettore_utente, id_vettore_assistente]
                    )
                except Exception:
                    pass

            # Aggiorna profilo con la risposta
            if self._grafo:
                try:
                    self._grafo.osserva(risposta_completa, "risposta_assistente")
                except Exception:
                    pass

            # Aggiorna contatori
            self._n_messaggi += 1
            self._ultimo_timestamp_risposta = time.time()

            # Snapshot evoluzione periodico
            if (self._evoluzione and
                    self._n_messaggi % INTERVALLO_SNAPSHOT_MESSAGGI == 0):
                try:
                    self._evoluzione.snapshot(
                        grafo=self._grafo,
                        analista=self._analista,
                        n_messaggi=self._n_messaggi,
                    )
                except Exception:
                    pass

            # Salva su DB se disponibile
            if self._db:
                try:
                    self._db.salva_messaggio(
                        ruolo="utente",
                        contenuto=messaggio_utente,
                        timestamp=datetime.now().isoformat(),
                    )
                    self._db.salva_messaggio(
                        ruolo="assistente",
                        contenuto=risposta_completa,
                        timestamp=datetime.now().isoformat(),
                    )
                except Exception:
                    pass

    # ── Pensieri spontanei ────────────────────────────────────

    def genera_pensiero_spontaneo(
        self,
        forza: bool = False,
    ) -> Optional[PensieroSpontaneo]:
        """
        Genera un pensiero autonomo se le condizioni lo richiedono.

        Condizioni per la generazione:
        - Abbastanza silenzio dall'ultima risposta
        - Posizione nello spazio vettoriale con zona interessante
        - Provider disponibile

        Args:
            forza: Se True, genera sempre (ignora il timeout).

        Returns:
            PensieroSpontaneo o None se le condizioni non lo richiedono.
        """
        if not self._provider:
            return None

        # Controlla il silenzio
        silenzio = time.time() - self._ultimo_timestamp_risposta
        if not forza and silenzio < SOGLIA_PENSIERO_SPONTANEO:
            return None

        # Trova un trigger dal vector space
        trigger, contesto_pensiero = self._trova_trigger_pensiero()
        if not trigger:
            return None

        # Costruisci il prompt per il pensiero
        system_pensiero = (
            "Sei in modalità di riflessione autonoma. "
            "Stai emergendo da un periodo di silenzio. "
            "Genera un breve pensiero (1-2 frasi) ispirato dal contesto seguente. "
            "Deve essere genuino, non forzato, e rilevante per la conversazione passata."
        )

        if contesto_pensiero:
            system_pensiero += f"\n\nContesto: {contesto_pensiero}"

        try:
            pensiero_testo = ""
            for token in self._provider.stream(
                messaggi=[{"role": "user", "content": trigger}],
                system=system_pensiero,
                temperature=0.9,
                max_tokens=150,
            ):
                pensiero_testo += token

            if not pensiero_testo.strip():
                return None

            pensiero = PensieroSpontaneo(
                testo=pensiero_testo.strip(),
                trigger=trigger,
                importanza=0.4,
            )

            # Salva nel vector space
            if self._spazio:
                try:
                    self._spazio.inserisci(
                        testo=pensiero_testo,
                        tipo="pensiero",
                        importanza=pensiero.importanza,
                        valenza=self._stima_valenza(pensiero_testo),
                        metadati={"trigger": trigger, "spontaneo": True},
                    )
                except Exception:
                    pass

            self._ultimo_timestamp_risposta = time.time()
            return pensiero

        except Exception:
            return None

    def _trova_trigger_pensiero(self) -> Tuple[str, str]:
        """
        Trova un punto di interesse nello spazio per un pensiero spontaneo.

        Returns:
            (trigger_prompt, contesto_stringa)
        """
        if not self._spazio:
            return "", ""

        # Cerca vecchie memorie non visitate recentemente
        try:
            vicini = self._spazio.cerca_vicini_posizione(k=5)
            if vicini:
                # Scegli uno pseudo-casualmente basato sul timestamp
                idx = int(time.time()) % len(vicini)
                ricordo = vicini[idx]
                trigger = f"rifletti su: {ricordo.testo_ref[:100]}"
                return trigger, ricordo.testo_ref
        except Exception:
            pass

        # Fallback: interessi dominanti del profilo
        if self._grafo:
            try:
                flat = self._grafo.a_dict_flat()
                if flat:
                    top = sorted(flat.items(), key=lambda x: x[1], reverse=True)
                    if top:
                        interesse = top[int(time.time()) % len(top[:5])][0]
                        return f"cosa pensi di {interesse}?", ""
            except Exception:
                pass

        return "", ""

    # ── Controllo e configurazione ────────────────────────────

    def imposta_provider(self, provider) -> None:
        """Cambia il provider LLM a runtime."""
        with self._lock:
            self._provider = provider

    def imposta_system_base(self, system: str) -> None:
        """Aggiorna il system prompt base."""
        with self._lock:
            self._system_base = system

    def reset_storia(self) -> None:
        """Azzera la storia conversazionale (nuova sessione)."""
        with self._lock:
            self._storia = []

    def aggiungi_a_storia(
        self,
        ruolo: str,
        contenuto: str,
    ) -> None:
        """Aggiunge un messaggio alla storia (per pre-caricare contesto)."""
        with self._lock:
            self._storia.append({"role": ruolo, "content": contenuto})
            if len(self._storia) > MAX_STORIA_LOOP:
                self._storia = self._storia[-MAX_STORIA_LOOP:]

    def carica_storia_da_db(self, n: int = 20) -> int:
        """
        Carica la storia conversazionale dal DB.

        Returns:
            Numero di messaggi caricati.
        """
        if not self._db:
            return 0
        try:
            messaggi = self._db.carica_messaggi_recenti(n)
            with self._lock:
                self._storia = []
                for ruolo, contenuto, _ in reversed(messaggi):
                    self._storia.append({"role": ruolo, "content": contenuto})
            return len(messaggi)
        except Exception:
            return 0

    # ── Utilità interne ───────────────────────────────────────

    def _stima_valenza(self, testo: str) -> float:
        """
        Stima la valenza emotiva del testo (-1..+1).

        Approssimazione lessicale semplice.
        """
        t = testo.lower()
        positivi = ["grazie", "ottimo", "bello", "perfetto", "fantastico",
                    "felice", "risolto", "funziona", "corretto", "bravo",
                    "interessante", "utile", "capito", "esatto"]
        negativi = ["errore", "problema", "non funziona", "sbagliato", "brutto",
                    "triste", "bloccato", "impossibile", "fallito", "aiuto",
                    "crash", "bug", "lento", "rotto"]

        score = sum(1 for p in positivi if p in t)
        score -= sum(1 for n in negativi if n in t)

        return max(-1.0, min(1.0, score * 0.2))

    def statistiche(self) -> Dict:
        """Statistiche del loop cognitivo."""
        stato = self._gestore_stato.stato_corrente()
        return {
            "n_messaggi": self._n_messaggi,
            "n_storia": len(self._storia),
            "provider": self._provider.nome if self._provider else None,
            "stato_cognitivo": stato.come_dict() if stato else None,
            "assemblatore": self._assemblatore.statistiche(),
            "gestore_stato": self._gestore_stato.statistiche(),
            "silenzio_secondi": round(time.time() - self._ultimo_timestamp_risposta, 1),
        }

    def ultimo_stato(self) -> Optional[StatoCognitivo]:
        """L'ultimo stato cognitivo calcolato."""
        return self._gestore_stato.stato_corrente()
