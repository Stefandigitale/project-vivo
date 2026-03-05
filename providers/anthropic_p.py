"""
PROVIDERS/ANTHROPIC — Provider Anthropic Claude.

Implementa: chat, stream.
Embedding: Anthropic non ha API embedding propria.
  → deleghiamo a Mistral se disponibile, altrimenti fallback locale.

Modelli supportati:
  - claude-haiku-4-5-20251001    → veloce, economico (default)
  - claude-sonnet-4-6            → bilanciato, ottimo reasoning
  - claude-opus-4-6              → il più capace

Extended Thinking:
  claude-sonnet e claude-opus supportano "extended thinking"
  (ragionamento interno visibile). Disponibile via parametro.

Setup:
  export ANTHROPIC_API_KEY="sk-ant-..."
"""

from __future__ import annotations

import os
import time
from typing import Dict, Generator, List, Optional

from terminale_vivo.providers.base import (
    Provider,
    Messaggio,
    RispostaChat,
    CapacitaProvider,
    ProviderError,
    ProviderNonDisponibile,
    EmbeddingNonSupportato,
    LimiteSuperato,
    TimeoutProvider,
)


# ══════════════════════════════════════════════════════════════════
# COSTANTI
# ══════════════════════════════════════════════════════════════════

MODELLI_ANTHROPIC = {
    "claude-haiku-4-5-20251001": {
        "descrizione": "Haiku 4.5 — velocissimo, ottimo per interazioni rapide e pensieri spontanei.",
        "max_tokens": 8096,
        "thinking": False,
        "costo_input_mk": 0.8,
        "costo_output_mk": 4.0,
    },
    "claude-sonnet-4-6": {
        "descrizione": "Sonnet 4.6 — il bilanciamento perfetto. Reasoning profondo, velocità accettabile.",
        "max_tokens": 16000,
        "thinking": True,
        "costo_input_mk": 3.0,
        "costo_output_mk": 15.0,
    },
    "claude-opus-4-6": {
        "descrizione": "Opus 4.6 — il massimo. Per compiti che richiedono vera profondità.",
        "max_tokens": 32000,
        "thinking": True,
        "costo_input_mk": 15.0,
        "costo_output_mk": 75.0,
    },
}

# Modello default quando si usa Anthropic
MODELLO_DEFAULT_ANTHROPIC = "claude-haiku-4-5-20251001"


# ══════════════════════════════════════════════════════════════════
# PROVIDER
# ══════════════════════════════════════════════════════════════════

class AnthropicProvider(Provider):
    """
    Provider per Anthropic Claude.

    Note sull'embedding:
    Anthropic non offre API embedding. Quando embed() viene chiamato,
    il provider tenta di delegare a MistralProvider (se la key è presente).
    Se anche Mistral non è disponibile, solleva EmbeddingNonSupportato
    e il sistema userà il fallback locale (n-grammi di caratteri).

    Note sull'Extended Thinking:
    Sonnet e Opus supportano un blocco di ragionamento interno
    prima della risposta finale. Attivabile con thinking=True.
    Su Haiku questo parametro viene ignorato silenziosamente.
    """

    def __init__(self, modello: str = None, thinking: bool = False):
        """
        Args:
            modello:  ID modello Claude. Default: claude-haiku-4-5-20251001
            thinking: Abilita extended thinking (solo Sonnet/Opus).
        """
        self._modello = modello or MODELLO_DEFAULT_ANTHROPIC
        self._thinking = thinking
        self._client = None  # lazy init

    def _chiave_env(self) -> str:
        return "ANTHROPIC_API_KEY"

    @property
    def nome(self) -> str:
        return "Anthropic"

    @property
    def modello(self) -> str:
        return self._modello

    @property
    def capacita(self) -> CapacitaProvider:
        info = MODELLI_ANTHROPIC.get(self._modello, {})
        return CapacitaProvider(
            streaming=True,
            embedding=False,          # Anthropic non ha embedding API
            thinking_esteso=info.get("thinking", False),
            multi_modale=True,        # tutti i modelli Claude vedono immagini
            function_calling=True,
            max_tokens_input=200000,  # context window enorme
            max_tokens_output=info.get("max_tokens", 8096),
            dimensione_embedding=0,   # non supportato natively
            modelli_disponibili=list(MODELLI_ANTHROPIC.keys()),
            lingue_ottimizzate=["en", "it", "fr", "de", "es", "pt", "ja", "zh"],
        )

    # ── Client lazy ─────────────────────────────────────────

    def _get_client(self):
        """Inizializza il client Anthropic alla prima chiamata."""
        if self._client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not api_key:
                raise ProviderNonDisponibile(
                    self.nome,
                    "Imposta ANTHROPIC_API_KEY nell'ambiente. "
                    "Ottieni la chiave su console.anthropic.com"
                )
            try:
                import anthropic
                self._client = anthropic.Anthropic(api_key=api_key)
            except ImportError:
                raise ProviderError(
                    "anthropic SDK non installato. "
                    "Esegui: pip install anthropic --break-system-packages"
                )
        return self._client

    # ── Chat ────────────────────────────────────────────────

    def chat(
        self,
        messaggi: List[Messaggio],
        system: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
    ) -> RispostaChat:
        """
        Chiamata chat non-streaming verso Claude.

        Anthropic usa un'API leggermente diversa da OpenAI:
        - Il system prompt è un parametro separato (non un messaggio)
        - I messaggi devono alternare user/assistant
        - La risposta include i blocchi di testo separati
        """
        def _chiamata():
            client = self._get_client()
            msgs = self._prepara_messaggi(messaggi)
            kwargs = self._kwargs_base(temperature, max_tokens)

            t0 = time.monotonic()
            try:
                risposta = client.messages.create(
                    model=self._modello,
                    system=system.strip() if system else "",
                    messages=msgs,
                    **kwargs,
                )
            except Exception as e:
                self._gestisci_errore(e)

            latenza = (time.monotonic() - t0) * 1000

            # Estrai testo dai blocchi di contenuto
            testo = self._estrai_testo(risposta.content)
            uso = risposta.usage

            return RispostaChat(
                testo=testo,
                modello=risposta.model,
                token_input=uso.input_tokens if uso else 0,
                token_output=uso.output_tokens if uso else 0,
                latenza_ms=latenza,
                metadati={
                    "stop_reason": risposta.stop_reason,
                    "id": risposta.id,
                    "thinking_attivo": self._thinking,
                },
            )

        return self._con_retry(_chiamata)

    def stream(
        self,
        messaggi: List[Messaggio],
        system: str = "",
        temperature: float = 0.8,
        max_tokens: int = 512,
    ) -> Generator[str, None, None]:
        """
        Stream token-by-token con Claude.

        Con extended thinking attivo, i blocchi di thinking non
        vengono streamati — solo la risposta finale.
        Se vuoi vedere il thinking, usa chat() e accedi ai blocchi.
        """
        client = self._get_client()
        msgs = self._prepara_messaggi(messaggi)
        kwargs = self._kwargs_base(temperature, max_tokens)

        try:
            with client.messages.stream(
                model=self._modello,
                system=system.strip() if system else "",
                messages=msgs,
                **kwargs,
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            self._gestisci_errore(e)

    def chat_con_thinking(
        self,
        messaggi: List[Messaggio],
        system: str = "",
        temperature: float = 1.0,
        max_tokens: int = 8000,
        budget_thinking: int = 3000,
    ) -> tuple[str, str]:
        """
        Chiamata con extended thinking esplicito.

        Disponibile solo su Sonnet e Opus.
        Restituisce (ragionamento, risposta_finale).

        Args:
            budget_thinking: Token massimi per il blocco di thinking.
                             Deve essere < max_tokens.

        Returns:
            Tupla (testo_thinking, testo_risposta).
            Se thinking non disponibile per questo modello,
            thinking sarà stringa vuota.
        """
        info = MODELLI_ANTHROPIC.get(self._modello, {})
        if not info.get("thinking", False):
            # Haiku non supporta thinking — chiamata normale
            risposta = self.chat(messaggi, system, temperature, max_tokens)
            return "", risposta.testo

        client = self._get_client()
        msgs = self._prepara_messaggi(messaggi)

        try:
            risposta = client.messages.create(
                model=self._modello,
                system=system.strip() if system else "",
                messages=msgs,
                max_tokens=max_tokens,
                temperature=1.0,  # thinking richiede temperature=1.0
                thinking={
                    "type": "enabled",
                    "budget_tokens": budget_thinking,
                },
            )
        except Exception as e:
            self._gestisci_errore(e)

        thinking_text = ""
        risposta_text = ""
        for blocco in risposta.content:
            if blocco.type == "thinking":
                thinking_text = blocco.thinking
            elif blocco.type == "text":
                risposta_text = blocco.text

        return thinking_text, risposta_text

    # ── Embedding (delegato) ─────────────────────────────────

    def embed(self, testi: List[str]) -> List[List[float]]:
        """
        Anthropic non ha API embedding propria.

        Strategia di fallback:
        1. Se MISTRAL_API_KEY è presente → delega a MistralProvider
        2. Altrimenti → solleva EmbeddingNonSupportato (il sistema
           userà l'embedding locale basato su n-grammi)
        """
        if os.environ.get("MISTRAL_API_KEY"):
            try:
                from terminale_vivo.providers.mistral import MistralProvider
                mistral = MistralProvider()
                return mistral.embed(testi)
            except Exception:
                pass

        raise EmbeddingNonSupportato(self.nome)

    # ── Utilità interne ──────────────────────────────────────

    def _prepara_messaggi(self, messaggi: List[Messaggio]) -> List[Dict]:
        """
        Prepara messaggi per l'API Anthropic.

        Anthropic richiede che i messaggi alternino user/assistant.
        Se ci sono due messaggi consecutivi dello stesso ruolo,
        li uniamo con una newline.
        """
        msgs = []
        for m in messaggi:
            if msgs and msgs[-1]["role"] == m.ruolo:
                # Unisci messaggi consecutivi dello stesso ruolo
                msgs[-1]["content"] += "\n" + m.contenuto
            else:
                msgs.append({"role": m.ruolo, "content": m.contenuto})

        # Anthropic vuole che il primo messaggio sia "user"
        # Se per qualche ragione inizia con "assistant", aggiungiamo un placeholder
        if msgs and msgs[0]["role"] == "assistant":
            msgs.insert(0, {"role": "user", "content": "..."})

        return msgs

    def _kwargs_base(self, temperature: float, max_tokens: int) -> Dict:
        """Parametri base per le chiamate API."""
        kwargs = {
            "max_tokens": max_tokens,
            "temperature": min(float(temperature), 1.0),  # Claude: max 1.0
        }
        # Extended thinking richiede temperature=1.0 e parametro dedicato
        if self._thinking:
            info = MODELLI_ANTHROPIC.get(self._modello, {})
            if info.get("thinking", False):
                kwargs["temperature"] = 1.0
                kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": min(max_tokens // 2, 5000),
                }
        return kwargs

    def _estrai_testo(self, content_blocks) -> str:
        """Estrae il testo dai blocchi di contenuto Anthropic."""
        parti = []
        for blocco in content_blocks:
            if hasattr(blocco, "type") and blocco.type == "text":
                parti.append(blocco.text)
        return "\n".join(parti)

    def _gestisci_errore(self, errore: Exception):
        """Traduce errori Anthropic SDK in eccezioni del provider."""
        nome_classe = type(errore).__name__
        messaggio = str(errore)

        if "AuthenticationError" in nome_classe or "401" in messaggio:
            raise ProviderNonDisponibile(
                self.nome,
                "API key Anthropic non valida. Verifica ANTHROPIC_API_KEY."
            )
        if "RateLimitError" in nome_classe or "429" in messaggio:
            raise LimiteSuperato(f"Anthropic rate limit: {messaggio}")
        if "APITimeoutError" in nome_classe or "timeout" in messaggio.lower():
            raise TimeoutProvider(f"Anthropic timeout: {messaggio}")
        if "OverloadedError" in nome_classe or "529" in messaggio:
            raise LimiteSuperato(f"Anthropic sovraccarico: {messaggio}")

        raise ProviderError(f"Anthropic errore: {nome_classe}: {messaggio}")

    # ── Info ─────────────────────────────────────────────────

    def info_modello(self, nome_modello: str = None) -> Dict:
        m = nome_modello or self._modello
        return MODELLI_ANTHROPIC.get(m, {"descrizione": "modello sconosciuto"})
