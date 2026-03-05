"""
PROVIDERS/BASE — Interfaccia astratta per qualsiasi LLM.

Principio: il sistema non dipende da nessun provider specifico.
Ogni provider è intercambiabile purché rispetti questo contratto.

Gerarchia:
  Provider (ABC)
    ├── MistralProvider
    ├── AnthropicProvider
    └── (futuri: GeminiProvider, OllamaProvider, ...)

Il contratto minimo è: chat() e stream().
L'embedding è opzionale (CapacitaProvider.embedding = False).
Se un provider non supporta embedding, il sistema usa il fallback locale.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Generator, Iterator, List, Optional, Any


# ══════════════════════════════════════════════════════════════════
# ECCEZIONI
# ══════════════════════════════════════════════════════════════════

class ProviderError(Exception):
    """Errore generico del provider."""
    pass


class ProviderNonDisponibile(ProviderError):
    """API key mancante o provider non raggiungibile."""

    def __init__(self, nome_provider: str, dettaglio: str = ""):
        self.nome_provider = nome_provider
        msg = f"Provider '{nome_provider}' non disponibile."
        if dettaglio:
            msg += f" {dettaglio}"
        super().__init__(msg)


class EmbeddingNonSupportato(ProviderError):
    """Il provider non supporta la generazione di embedding."""

    def __init__(self, nome_provider: str):
        super().__init__(
            f"Il provider '{nome_provider}' non supporta embedding. "
            f"Il sistema userà il fallback locale (n-grammi)."
        )


class LimiteSuperato(ProviderError):
    """Rate limit o quota superata."""
    pass


class TimeoutProvider(ProviderError):
    """La richiesta al provider ha superato il timeout."""
    pass


# ══════════════════════════════════════════════════════════════════
# STRUTTURE DATI
# ══════════════════════════════════════════════════════════════════

@dataclass
class Messaggio:
    """
    Un singolo messaggio nella conversazione.

    Il ruolo può essere:
    - "user"      → messaggio dell'utente
    - "assistant" → risposta del modello
    - "system"    → istruzioni di sistema (non tutti i provider lo supportano come messaggio)
    """
    ruolo: str
    contenuto: str

    def to_dict(self) -> Dict[str, str]:
        """Formato universale dizionario."""
        return {"role": self.ruolo, "content": self.contenuto}

    @classmethod
    def utente(cls, testo: str) -> "Messaggio":
        return cls(ruolo="user", contenuto=testo)

    @classmethod
    def assistente(cls, testo: str) -> "Messaggio":
        return cls(ruolo="assistant", contenuto=testo)

    def __repr__(self) -> str:
        preview = self.contenuto[:60].replace("\n", " ")
        return f"Messaggio({self.ruolo!r}, {preview!r}...)"


@dataclass
class RispostaChat:
    """
    Risposta completa di una chiamata chat (non-streaming).

    Attributi:
        testo:        Il testo generato dal modello.
        modello:      L'ID del modello che ha risposto.
        token_input:  Token consumati dall'input (0 se non disponibile).
        token_output: Token generati nell'output (0 se non disponibile).
        latenza_ms:   Tempo di risposta in millisecondi.
        metadati:     Dati extra provider-specifici (finish_reason, etc.).
    """
    testo: str
    modello: str
    token_input: int = 0
    token_output: int = 0
    latenza_ms: float = 0.0
    metadati: Dict[str, Any] = field(default_factory=dict)

    @property
    def costo_stimato(self) -> str:
        """Stima visiva del costo (non precisa, solo indicativa)."""
        totale = self.token_input + self.token_output
        if totale < 1000:
            return "~€0.000"
        elif totale < 10000:
            return "~€0.001"
        else:
            return f"~€{totale * 0.0000002:.4f}"

    def __repr__(self) -> str:
        preview = self.testo[:80].replace("\n", " ")
        return (f"RispostaChat(modello={self.modello!r}, "
                f"token={self.token_input}+{self.token_output}, "
                f"testo={preview!r}...)")


@dataclass
class CapacitaProvider:
    """
    Dichiara cosa sa fare un provider.

    Usato dal sistema per decidere quali feature abilitare
    senza dover istanziare il provider o fare chiamate API.
    """
    streaming: bool = True
    embedding: bool = False
    thinking_esteso: bool = False       # extended thinking (solo Anthropic)
    multi_modale: bool = False          # accetta immagini
    function_calling: bool = False      # tool use
    max_tokens_input: int = 32768
    max_tokens_output: int = 4096
    dimensione_embedding: int = 0       # 0 se embedding non supportato
    modelli_disponibili: List[str] = field(default_factory=list)
    lingue_ottimizzate: List[str] = field(default_factory=lambda: ["en"])


# ══════════════════════════════════════════════════════════════════
# PROVIDER ASTRATTO
# ══════════════════════════════════════════════════════════════════

class Provider(ABC):
    """
    Interfaccia astratta per tutti i provider LLM.

    Ogni provider concreto deve implementare:
      - nome (property)
      - modello (property)
      - capacita (property)
      - chat()
      - stream()

    L'embedding è opzionale. Se non supportato, solleva
    EmbeddingNonSupportato e il sistema usa il fallback locale.

    Il sistema di retry con backoff esponenziale è implementato
    qui nella classe base per tutti i provider.
    """

    # ── Proprietà obbligatorie ───────────────────────────────

    @property
    @abstractmethod
    def nome(self) -> str:
        """Nome leggibile del provider, es. 'Mistral', 'Anthropic'."""
        ...

    @property
    @abstractmethod
    def modello(self) -> str:
        """ID del modello corrente, es. 'mistral-small-latest'."""
        ...

    @property
    @abstractmethod
    def capacita(self) -> CapacitaProvider:
        """Capacità dichiarate del provider."""
        ...

    # ── Metodi obbligatori ───────────────────────────────────

    @abstractmethod
    def chat(
        self,
        messaggi: List[Messaggio],
        system: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
    ) -> RispostaChat:
        """
        Chiamata chat non-streaming.

        Args:
            messaggi:    Lista di messaggi nella conversazione.
            system:      System prompt (stringa, non Messaggio).
            temperature: Creatività (0.0 = deterministico, 2.0 = massima variabilità).
            max_tokens:  Limite di token generati.

        Returns:
            RispostaChat con testo completo e metadati.

        Raises:
            ProviderError:          errore generico
            ProviderNonDisponibile: API key mancante
            LimiteSuperato:         rate limit
            TimeoutProvider:        timeout
        """
        ...

    @abstractmethod
    def stream(
        self,
        messaggi: List[Messaggio],
        system: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
    ) -> Generator[str, None, None]:
        """
        Chiamata chat con streaming token-by-token.

        Args: (stessi di chat)

        Yields:
            Chunk di testo man mano che vengono generati.

        Raises: (stessi di chat)
        """
        ...

    # ── Metodi opzionali ─────────────────────────────────────

    def embed(self, testi: List[str]) -> List[List[float]]:
        """
        Genera embedding vettoriali per una lista di testi.

        Default: solleva EmbeddingNonSupportato.
        I provider che lo supportano (es. Mistral) override-ano questo metodo.

        Args:
            testi: Lista di stringhe da embeddare.

        Returns:
            Lista di vettori float (uno per testo).
            Tutti i vettori hanno la stessa dimensione (capacita.dimensione_embedding).

        Raises:
            EmbeddingNonSupportato: se il provider non ha questa capacità.
        """
        raise EmbeddingNonSupportato(self.nome)

    # ── Retry con backoff esponenziale ───────────────────────

    def _con_retry(
        self,
        funzione,
        max_tentativi: int = 3,
        backoff_base: float = 1.0,
        backoff_max: float = 30.0,
    ):
        """
        Esegue una funzione con retry automatico su errori transitori.

        Strategia: backoff esponenziale con jitter.
        Errori che fanno retry: timeout, rate limit, errori 5xx.
        Errori che non fanno retry: autenticazione, input invalido.

        Args:
            funzione:       Callable da eseguire.
            max_tentativi:  Numero massimo di tentativi (incluso il primo).
            backoff_base:   Secondi base per il backoff.
            backoff_max:    Massimo secondi di attesa tra tentativi.

        Returns:
            Risultato della funzione.

        Raises:
            L'ultimo errore se tutti i tentativi falliscono.
        """
        import random

        ultimo_errore = None
        for tentativo in range(max_tentativi):
            try:
                return funzione()
            except LimiteSuperato as e:
                ultimo_errore = e
                if tentativo < max_tentativi - 1:
                    attesa = min(backoff_base * (2 ** tentativo) + random.uniform(0, 1), backoff_max)
                    time.sleep(attesa)
            except TimeoutProvider as e:
                ultimo_errore = e
                if tentativo < max_tentativi - 1:
                    attesa = min(backoff_base * (2 ** tentativo), backoff_max)
                    time.sleep(attesa)
            except ProviderNonDisponibile:
                raise  # Non fare retry su errori di autenticazione
            except ProviderError as e:
                ultimo_errore = e
                if tentativo < max_tentativi - 1:
                    time.sleep(backoff_base)

        raise ultimo_errore

    # ── Utilità ──────────────────────────────────────────────

    def _messaggi_a_dict(self, messaggi: List[Messaggio]) -> List[Dict[str, str]]:
        """Converte lista di Messaggio in lista di dict per le API."""
        return [m.to_dict() for m in messaggi]

    def disponibile(self) -> bool:
        """
        Controlla se il provider è disponibile (API key presente).
        Non fa chiamate API — verifica solo l'ambiente locale.
        """
        import os
        chiave = self._chiave_env()
        return bool(os.environ.get(chiave))

    @abstractmethod
    def _chiave_env(self) -> str:
        """Nome della variabile d'ambiente per la API key."""
        ...

    def __repr__(self) -> str:
        stato = "disponibile" if self.disponibile() else "NON disponibile (key mancante)"
        return f"{self.__class__.__name__}(modello={self.modello!r}, stato={stato})"
