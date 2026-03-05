"""
PROVIDERS/MISTRAL — Provider Mistral AI completo.

Implementa: chat, stream, embed.
L'embedding usa 'mistral-embed' (1024 dimensioni).

Modelli supportati:
  - mistral-small-latest    → veloce, economico (default)
  - mistral-medium-latest   → bilanciato
  - mistral-large-latest    → più capace
  - codestral-latest        → specializzato codice
  - mistral-embed           → solo embedding (non generativo)

Setup:
  export MISTRAL_API_KEY="la-tua-chiave"

Note tecniche:
  L'API Mistral è compatibile con OpenAI, quindi usiamo l'SDK
  openai con base_url="https://api.mistral.ai/v1".
  Questo ci permette di usare lo stesso codice per provider
  compatibili OpenAI senza dipendenze extra.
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

MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
MISTRAL_EMBED_MODEL = "mistral-embed"
MISTRAL_EMBED_DIM = 1024

# Modelli disponibili con caratteristiche
MODELLI_MISTRAL = {
    "mistral-small-latest": {
        "descrizione": "Veloce ed economico. Ottimo per chat e reasoning semplice.",
        "max_tokens": 32768,
        "costo_input_mk": 0.2,    # $ per milione di token input
        "costo_output_mk": 0.6,
    },
    "mistral-medium-latest": {
        "descrizione": "Bilanciato. Buono per reasoning complesso e analisi.",
        "max_tokens": 32768,
        "costo_input_mk": 2.7,
        "costo_output_mk": 8.1,
    },
    "mistral-large-latest": {
        "descrizione": "Il più capace. Per ragionamento profondo e compiti difficili.",
        "max_tokens": 32768,
        "costo_input_mk": 8.0,
        "costo_output_mk": 24.0,
    },
    "codestral-latest": {
        "descrizione": "Specializzato nel codice. Ottimo per generazione e analisi.",
        "max_tokens": 32768,
        "costo_input_mk": 1.0,
        "costo_output_mk": 3.0,
    },
}

# Codici errore HTTP che indicano rate limit
RATE_LIMIT_STATUS = {429, 529}

# Codici errore HTTP che indicano server error (retry)
SERVER_ERROR_STATUS = {500, 502, 503, 504}


# ══════════════════════════════════════════════════════════════════
# PROVIDER
# ══════════════════════════════════════════════════════════════════

class MistralProvider(Provider):
    """
    Provider per Mistral AI.

    Supporta generazione testo (chat + stream) ed embedding.
    L'embedding è la feature chiave: permette al vector space
    di avere vettori di alta qualità (1024 dim) senza ML locale.

    Uso:
        p = MistralProvider()
        risposta = p.chat([Messaggio.utente("ciao")])
        for chunk in p.stream([Messaggio.utente("ciao")]):
            print(chunk, end="", flush=True)
        vettori = p.embed(["primo testo", "secondo testo"])
    """

    def __init__(self, modello: str = None):
        """
        Inizializza il provider Mistral.

        Args:
            modello: Override del modello. Se None usa quello in config.py.

        Raises:
            ProviderNonDisponibile: se MISTRAL_API_KEY non è nell'ambiente.
        """
        from terminale_vivo.config import MODEL

        self._modello = modello or MODEL
        self._client = None  # lazy init — non connettiamo finché non serve
        self._client_embed = None

    def _chiave_env(self) -> str:
        return "MISTRAL_API_KEY"

    @property
    def nome(self) -> str:
        return "Mistral"

    @property
    def modello(self) -> str:
        return self._modello

    @property
    def capacita(self) -> CapacitaProvider:
        info = MODELLI_MISTRAL.get(self._modello, {})
        return CapacitaProvider(
            streaming=True,
            embedding=True,
            thinking_esteso=False,
            multi_modale=False,
            function_calling=True,
            max_tokens_input=info.get("max_tokens", 32768),
            max_tokens_output=min(info.get("max_tokens", 32768), 4096),
            dimensione_embedding=MISTRAL_EMBED_DIM,
            modelli_disponibili=list(MODELLI_MISTRAL.keys()),
            lingue_ottimizzate=["en", "fr", "de", "es", "it"],
        )

    # ── Client lazy ─────────────────────────────────────────

    def _get_client(self):
        """Inizializza il client OpenAI (compatibile Mistral) alla prima chiamata."""
        if self._client is None:
            api_key = os.environ.get("MISTRAL_API_KEY", "")
            if not api_key:
                raise ProviderNonDisponibile(
                    self.nome,
                    "Imposta MISTRAL_API_KEY nell'ambiente. "
                    "Ottieni la chiave su console.mistral.ai"
                )
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=api_key, base_url=MISTRAL_BASE_URL)
            except ImportError:
                raise ProviderError(
                    "openai SDK non installato. "
                    "Esegui: pip install openai --break-system-packages"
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
        Chiamata chat completa (attende risposta intera).

        Mistral supporta system prompt come primo messaggio di ruolo
        "system" nella lista. Lo inseriamo automaticamente se fornito.
        """
        def _chiamata():
            client = self._get_client()
            msgs = self._prepara_messaggi(messaggi, system)
            t0 = time.monotonic()

            try:
                risposta = client.chat.completions.create(
                    model=self._modello,
                    messages=msgs,
                    max_tokens=max_tokens,
                    temperature=min(float(temperature), 1.5),
                    stream=False,
                )
            except Exception as e:
                self._gestisci_errore(e)

            latenza = (time.monotonic() - t0) * 1000
            testo = risposta.choices[0].message.content or ""
            uso = risposta.usage

            return RispostaChat(
                testo=testo,
                modello=risposta.model,
                token_input=uso.prompt_tokens if uso else 0,
                token_output=uso.completion_tokens if uso else 0,
                latenza_ms=latenza,
                metadati={
                    "finish_reason": risposta.choices[0].finish_reason,
                    "id": risposta.id,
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
        Stream token-by-token.

        Yields chunk di testo man mano che arrivano.
        Gestisce automaticamente la chiusura della connessione.
        """
        client = self._get_client()
        msgs = self._prepara_messaggi(messaggi, system)

        try:
            with client.chat.completions.create(
                model=self._modello,
                messages=msgs,
                max_tokens=max_tokens,
                temperature=min(float(temperature), 1.5),
                stream=True,
            ) as risposta_stream:
                for chunk in risposta_stream:
                    if chunk.choices and chunk.choices[0].delta:
                        contenuto = chunk.choices[0].delta.content
                        if contenuto:
                            yield contenuto
        except Exception as e:
            self._gestisci_errore(e)

    # ── Embedding ────────────────────────────────────────────

    def embed(self, testi: List[str]) -> List[List[float]]:
        """
        Genera embedding con mistral-embed (1024 dimensioni).

        Caratteristiche:
        - 1024 dimensioni, normalizzati L2
        - Ottimi per similarità semantica italiana e inglese
        - Batch size max: 2048 input per chiamata
        - Costo: molto basso (solo input token)

        Args:
            testi: Lista di stringhe. Max ~8192 token per stringa.

        Returns:
            Lista di vettori float di lunghezza 1024.

        Note:
            Fa il batch automaticamente se ci sono molti testi.
            Non fa retry sulla singola stringa — se una fallisce,
            tutto il batch fallisce (comportamento OpenAI standard).
        """
        if not testi:
            return []

        client = self._get_client()

        # Mistral ha un limite di batch. Spezziamo se necessario.
        BATCH_MAX = 512
        tutti_vettori = []

        for i in range(0, len(testi), BATCH_MAX):
            batch = testi[i:i + BATCH_MAX]
            batch_pulito = [t.replace("\n", " ").strip() or " " for t in batch]

            def _chiamata_embed(b=batch_pulito):
                try:
                    risposta = client.embeddings.create(
                        model=MISTRAL_EMBED_MODEL,
                        inputs=b,  # Mistral usa 'inputs', non 'input'
                    )
                    return [item.embedding for item in risposta.data]
                except TypeError:
                    # Fallback: alcuni SDK usano 'input' standard
                    risposta = client.embeddings.create(
                        model=MISTRAL_EMBED_MODEL,
                        input=b,
                    )
                    return [item.embedding for item in risposta.data]
                except Exception as e:
                    self._gestisci_errore(e)

            vettori_batch = self._con_retry(_chiamata_embed)
            tutti_vettori.extend(vettori_batch)

        return tutti_vettori

    # ── Utilità interne ──────────────────────────────────────

    def _prepara_messaggi(
        self,
        messaggi: List[Messaggio],
        system: str,
    ) -> List[Dict[str, str]]:
        """
        Prepara la lista messaggi per l'API Mistral.

        Se system è fornito, lo inserisce come primo messaggio
        con ruolo "system". Mistral supporta questo natively.
        """
        msgs = []
        if system and system.strip():
            msgs.append({"role": "system", "content": system.strip()})
        for m in messaggi:
            msgs.append(m.to_dict())
        return msgs

    def _gestisci_errore(self, errore: Exception):
        """
        Traduce gli errori dell'SDK OpenAI in eccezioni del provider.

        Questo ci permette di avere un'interfaccia uniforme
        indipendente dall'SDK sottostante.
        """
        nome_classe = type(errore).__name__
        messaggio = str(errore)

        # Rate limit
        if "429" in messaggio or "rate" in messaggio.lower() or "RateLimitError" in nome_classe:
            raise LimiteSuperato(f"Mistral rate limit: {messaggio}")

        # Autenticazione
        if "401" in messaggio or "authentication" in messaggio.lower() or "AuthenticationError" in nome_classe:
            raise ProviderNonDisponibile(
                self.nome,
                "API key non valida. Verifica MISTRAL_API_KEY."
            )

        # Timeout
        if "timeout" in messaggio.lower() or "Timeout" in nome_classe:
            raise TimeoutProvider(f"Mistral timeout: {messaggio}")

        # Server error
        if any(str(code) in messaggio for code in SERVER_ERROR_STATUS):
            raise ProviderError(f"Mistral server error: {messaggio}")

        # Errore generico
        raise ProviderError(f"Mistral errore: {nome_classe}: {messaggio}")

    # ── Informazioni ─────────────────────────────────────────

    def info_modello(self, nome_modello: str = None) -> Dict:
        """Restituisce le informazioni su un modello specifico."""
        m = nome_modello or self._modello
        return MODELLI_MISTRAL.get(m, {"descrizione": "modello sconosciuto"})

    def lista_modelli(self) -> List[str]:
        """Lista dei modelli Mistral supportati."""
        return list(MODELLI_MISTRAL.keys())
