"""
PROVIDERS — Astrazione LLM per Terminale Vivo.

Ogni provider implementa la stessa interfaccia (Provider).
Il resto del sistema non sa né vuole sapere quale modello sta usando.
Swappare da Mistral ad Anthropic è cambiare una riga in config.py.

Provider disponibili:
  - MistralProvider   → mistral-small/medium/large + mistral-embed
  - AnthropicProvider → claude-haiku/sonnet/opus (quando la key torna)

Uso:
  from terminale_vivo.providers import get_provider
  p = get_provider()          # usa quello configurato in config.py
  risposta = p.chat([...])
  stream = p.stream([...])
  vettori = p.embed(["testo1", "testo2"])
"""

from terminale_vivo.providers.base import (
    Provider,
    Messaggio,
    RispostaChat,
    CapacitaProvider,
    ProviderError,
    ProviderNonDisponibile,
    EmbeddingNonSupportato,
)


def get_provider(nome: str = None) -> Provider:
    """
    Restituisce il provider configurato o quello specificato.

    Args:
        nome: "mistral" | "anthropic" | None (usa config.py)

    Returns:
        Istanza del provider pronta all'uso.

    Raises:
        ProviderNonDisponibile: se la API key non è presente.
        ValueError: se il nome provider non è riconosciuto.
    """
    from terminale_vivo.config import MODEL

    if nome is None:
        # Inferisce dal modello configurato
        if "mistral" in MODEL.lower() or "codestral" in MODEL.lower():
            nome = "mistral"
        elif "claude" in MODEL.lower():
            nome = "anthropic"
        elif "gemini" in MODEL.lower():
            nome = "gemini"
        else:
            nome = "mistral"  # default

    if nome == "mistral":
        from terminale_vivo.providers.mistral import MistralProvider
        return MistralProvider()
    elif nome == "anthropic":
        from terminale_vivo.providers.anthropic_p import AnthropicProvider
        return AnthropicProvider()
    else:
        raise ValueError(f"Provider sconosciuto: '{nome}'. Scegli tra: mistral, anthropic")


__all__ = [
    "Provider",
    "Messaggio",
    "RispostaChat",
    "CapacitaProvider",
    "ProviderError",
    "ProviderNonDisponibile",
    "EmbeddingNonSupportato",
    "get_provider",
]
