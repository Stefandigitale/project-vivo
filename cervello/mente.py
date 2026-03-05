"""
MENTE — Coscienza, orchestrazione, generazione stato.

Implementa:
1. Global Workspace Theory (Baars): la coscienza come broadcast
2. Orchestratore cerebrale: coordina tutte le regioni
3. Generatore di stato: converte stato cerebrale in system prompt
4. Ciclo cerebrale: input → elaborazione → stato → output

"La coscienza non è un luogo — è un processo di broadcast."
"""

import json
import time
import random
from collections import deque
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from terminale_vivo.config import (
    REGION_CONFIG, CONNECTIONS, CONSCIOUSNESS_CONFIG,
    SIM_TICKS_PER_INPUT, SIM_TIMESTEP, BASE_TEMPERATURE,
    NEUROTRANSMITTER_CONFIG
)
from terminale_vivo.cervello.nucleo import (
    Neurone, Sinapsi as SinapsiNeurale, Neurochimica,
    PopolazioneNeurale, AnalizzatoreInput, Spike
)
from terminale_vivo.cervello.regioni import (
    RegioneCerebrale, CortecciaPrefrontale, Amigdala,
    Ippocampo, NucleiBasali, DefaultModeNetwork,
    Talamo, CortecciaCingolata, CorpoCalloso,
    ReteSinapticaConcettuale
)


# ══════════════════════════════════════════════════════════════════
# GLOBAL WORKSPACE — La Coscienza
# ══════════════════════════════════════════════════════════════════

class GlobalWorkspace:
    """Implementazione della Global Workspace Theory (Baars, 1988).

    L'idea: la coscienza non è una regione del cervello, ma un
    processo in cui informazioni da una regione vengono "broadcast"
    a tutte le altre. Un pensiero diventa cosciente quando è
    abbastanza forte da vincere la competizione per il workspace.

    Come funziona qui:
    1. Ogni regione compete per l'accesso al workspace
    2. La più attiva "vince" e il suo contenuto viene broadcast
    3. Il broadcast influenza tutte le altre regioni
    4. L'attenzione (PFC) modula la competizione
    """

    def __init__(self):
        self.contenuto_corrente: Optional[Dict] = None
        self.storia_workspace: deque = deque(maxlen=50)
        self.spotlight: Dict[str, float] = {}  # regione → peso attentivo
        self.integrazione: float = 0.0  # livello di integrazione info (phi-like)

    def competi(self, regioni: Dict[str, 'RegioneCerebrale']) -> Optional[str]:
        """Le regioni competono per il workspace.

        La regione con attivazione più alta (pesata dall'attenzione) vince.
        """
        punteggi = {}
        for nome, regione in regioni.items():
            att = regione.attivazione
            # Peso attentivo (dalla PFC)
            peso_att = self.spotlight.get(nome, 0.5)
            punteggi[nome] = att * peso_att

        if not punteggi:
            return None

        # Soglia: serve attivazione minima per raggiungere la coscienza
        vincitore = max(punteggi, key=punteggi.get)
        if punteggi[vincitore] < CONSCIOUSNESS_CONFIG["broadcast_threshold"]:
            return None

        return vincitore

    def broadcast(self, regione_vincente: str, contenuto: Dict):
        """Broadcast del contenuto vincente a tutte le regioni."""
        self.contenuto_corrente = {
            "regione": regione_vincente,
            "contenuto": contenuto,
            "timestamp": datetime.now().isoformat(),
            "forza": contenuto.get("attivazione", 0.5)
        }
        self.storia_workspace.append(self.contenuto_corrente)

    def aggiorna_spotlight(self, pfc_output: Dict[str, float]):
        """La PFC dirige l'attenzione."""
        for regione, peso in pfc_output.items():
            self.spotlight[regione] = peso
        # Decadimento spotlight
        for r in self.spotlight:
            self.spotlight[r] *= CONSCIOUSNESS_CONFIG["attention_decay"]

    def calcola_integrazione(self, regioni: Dict[str, 'RegioneCerebrale']) -> float:
        """Calcola un proxy dell'informazione integrata (inspired by IIT).

        Non è Phi di Tononi (troppo costoso), ma una misura semplificata:
        quanto sono sincronizzate le regioni attive.
        """
        attivazioni = [r.attivazione for r in regioni.values()]
        if len(attivazioni) < 2:
            return 0.0

        media = sum(attivazioni) / len(attivazioni)
        varianza = sum((a - media) ** 2 for a in attivazioni) / len(attivazioni)

        # Bassa varianza + alta media = alta integrazione
        if media < 0.01:
            return 0.0
        self.integrazione = media * (1.0 - min(1.0, varianza * 5))
        return self.integrazione

    def stato_corrente(self) -> str:
        if self.contenuto_corrente:
            return (f"Workspace: {self.contenuto_corrente['regione']} "
                    f"(forza={self.contenuto_corrente['forza']:.2f}), "
                    f"integrazione={self.integrazione:.2f}")
        return "Workspace: vuoto"


# ══════════════════════════════════════════════════════════════════
# IL CERVELLO — Orchestratore Globale
# ══════════════════════════════════════════════════════════════════

class Cervello:
    """La Corteccia Cerebrale completa.

    Orchestra tutti i sottosistemi cerebrali:
    - Regioni (PFC, amigdala, ippocampo, etc.)
    - Neurochimica (6 neurotrasmettitori)
    - Sinapsi (rete associativa concettuale)
    - Coscienza (global workspace)
    - Corpo calloso (bilancio emisferico)

    Il flusso per ogni input:
    1. Input → AnalizzatoreInput → correnti regionali
    2. Correnti → Talamo (gating) → Regioni
    3. Neurochimica aggiornata dall'input
    4. Simulazione neurale (N tick)
    5. Global Workspace: competizione → broadcast
    6. Stato cerebrale → system prompt
    """

    def __init__(self, db=None):
        self.db = db
        self.t = 0.0  # tempo simulazione (ms)

        # ── Regioni cerebrali ───────────────────────────────
        self.pfc = CortecciaPrefrontale()
        self.amigdala = Amigdala()
        self.ippocampo = Ippocampo(db)
        self.nuclei_basali = NucleiBasali()
        self.dmn = DefaultModeNetwork()
        self.talamo = Talamo()
        self.cingolata = CortecciaCingolata()

        self.regioni: Dict[str, RegioneCerebrale] = {
            "corteccia_prefrontale": self.pfc,
            "amigdala": self.amigdala,
            "ippocampo": self.ippocampo,
            "nuclei_basali": self.nuclei_basali,
            "default_mode_network": self.dmn,
            "talamo": self.talamo,
            "corteccia_cingolata": self.cingolata,
        }

        # Regioni neuromodulatorie (senza simulazione neurale completa)
        # I loro effetti sono catturati dalla neurochimica
        self.regioni_modulatorie = {
            "nuclei_rafe", "locus_coeruleus", "nucleo_basale_meynert"
        }

        # ── Sistemi globali ─────────────────────────────────
        self.neurochimica = Neurochimica()
        self.corpo_calloso = CorpoCalloso()
        self.sinapsi = ReteSinapticaConcettuale(db)
        self.coscienza = GlobalWorkspace()

        # ── Stato ───────────────────────────────────────────
        self.messaggi_processati = 0
        self.ultimo_input = ""
        self.timestamp_avvio = datetime.now()
        self.spikes_totali = 0

        # ── Connessioni inter-regionali ─────────────────────
        self._crea_connessioni()

    def _crea_connessioni(self):
        """Crea le proiezioni inter-regionali."""
        self.proiezioni: List[Dict] = []
        for src, dst, forza, tipo in CONNECTIONS:
            if src in self.regioni and dst in self.regioni:
                self.proiezioni.append({
                    "src": src, "dst": dst,
                    "forza": forza, "tipo": tipo
                })

    # ── Pipeline di Elaborazione ────────────────────────────

    def processa_input(self, testo: str):
        """Pipeline completa di elaborazione input.

        Questo è il cuore del cervello: trasforma testo in stato cerebrale.
        """
        self.ultimo_input = testo
        self.messaggi_processati += 1

        # 1. ANALISI SENSORIALE
        #    Converte testo in correnti per le regioni
        correnti = AnalizzatoreInput.analizza(testo)
        concetti = AnalizzatoreInput.estrai_concetti(testo)

        # 2. NEUROCHIMICA
        #    Aggiorna livelli neurotrasmettitori
        self.neurochimica.analizza_input(testo)

        # 3. AMIGDALA (prima di tutto — reazione rapida)
        emozione, intensita, valenza = self.amigdala.analizza(testo)
        importanza = self.amigdala.importanza_per_memoria()

        # 4. TALAMO (gating sensoriale)
        correnti_filtrate = self.talamo.filtra(correnti)

        # 5. INIEZIONE CORRENTE nelle regioni
        for nome, corrente in correnti_filtrate.items():
            if nome in self.regioni and corrente > 0:
                self.regioni[nome].ricevi_input(corrente)

        # 6. SIMULAZIONE NEURALE
        #    Esegui N tick di simulazione
        tutti_spikes = []
        for tick in range(SIM_TICKS_PER_INPUT):
            self.t += SIM_TIMESTEP

            # Step di ogni regione
            for regione in self.regioni.values():
                spikes = regione.step(self.t, SIM_TIMESTEP)
                tutti_spikes.extend(spikes)

            # Propaga tra regioni
            self._propaga_inter_regionale()

            # Tick neurochimica
            if tick % 10 == 0:  # ogni 10ms
                self.neurochimica.tick()

        self.spikes_totali += len(tutti_spikes)

        # 7. POST-ELABORAZIONE

        # Nuclei basali: calcola reward
        novita = correnti.get("locus_coeruleus", 0)
        self.nuclei_basali.calcola_reward(valenza, novita)

        # PFC: aggiorna inibizione
        self.pfc.aggiorna_inibizione(
            self.neurochimica["gaba"].livello,
            self.neurochimica["serotonina"].livello)

        # PFC: working memory
        if importanza > 0.5:
            self.pfc.aggiungi_working_memory(testo[:200])
        self.pfc.decadimento_working_memory()

        # Corpo calloso
        self.corpo_calloso.analizza(testo, self.amigdala.arousal)

        # Cingolata: rileva conflitto
        self.cingolata.rileva_conflitto(
            max(0, valenza), max(0, -valenza),
            self.pfc.livello_inibizione,
            self.nuclei_basali.motivazione)

        # DMN: sopprimi durante compiti
        input_intensity = sum(correnti.values())
        self.dmn.soppresso = input_intensity > 0.5

        # Sinapsi concettuali
        if concetti:
            self.sinapsi.registra(concetti)

        # Ippocampo: codifica
        self.ippocampo.codifica(testo, importanza, valenza, concetti)

        # Consolidamento periodico
        if self.messaggi_processati % 5 == 0:
            self.ippocampo.consolida()
            self.sinapsi.decadimento()

        # 8. COSCIENZA (Global Workspace)
        vincitore = self.coscienza.competi(self.regioni)
        if vincitore:
            self.coscienza.broadcast(vincitore, {
                "attivazione": self.regioni[vincitore].attivazione,
                "emozione": self.amigdala.emozione,
            })
        self.coscienza.calcola_integrazione(self.regioni)

    def _propaga_inter_regionale(self):
        """Propaga attività tra regioni connesse."""
        for proiezione in self.proiezioni:
            src = self.regioni.get(proiezione["src"])
            dst = self.regioni.get(proiezione["dst"])
            if not src or not dst:
                continue

            forza = proiezione["forza"]
            att_src = src.attivazione

            if att_src > 0.1:  # soglia minima per propagazione
                corrente = att_src * forza * 5.0  # scala

                if proiezione["tipo"] == "inibitoria":
                    corrente = -corrente
                elif proiezione["tipo"] == "modulatoria":
                    corrente *= 0.5  # modulazione è più debole

                dst.ricevi_input(abs(corrente) if corrente > 0 else 0)

    # ── Temperatura Modulata ────────────────────────────────

    def temperatura(self) -> float:
        """Temperatura del modello modulata dal cervello."""
        return self.neurochimica.temperatura_modulata(BASE_TEMPERATURE)

    # ── Valutazione Output ──────────────────────────────────

    def valuta_output(self, testo: str) -> Tuple[bool, str]:
        """La PFC valuta se un output è appropriato."""
        return self.pfc.valuta_risposta(testo)

    # ── Pensiero Spontaneo (DMN) ────────────────────────────

    def genera_contesto_pensiero(self) -> Dict:
        """Genera il contesto per un pensiero spontaneo."""
        tipo, istruzione = self.dmn.scegli_tipo_pensiero(
            self.neurochimica["gaba"].livello,
            self.neurochimica["noradrenalina"].livello,
            self.neurochimica["dopamina"].livello)

        return {
            "tipo": tipo,
            "istruzione": istruzione,
            "temperatura": self.temperatura(),
            "emozione": self.amigdala.emozione,
            "motivazione": self.nuclei_basali.motivazione,
            "emisfero": self.corpo_calloso.emisfero_dominante(),
        }

    # ── Stato per System Prompt ─────────────────────────────

    def stato_per_prompt(self) -> str:
        """Genera la sezione STATO CEREBRALE per il system prompt.

        Questo è il ponte tra la simulazione neurale e il modello linguistico:
        lo stato computazionale del cervello viene tradotto in istruzioni
        che modulano il comportamento del modello.
        """
        parti = [
            "═══ STATO CEREBRALE (il tuo corpo) ═══",
            "",
            "NEUROCHIMICA:",
            self.neurochimica.stato_per_prompt(),
            "",
            self.amigdala.stato_per_prompt(),
            self.pfc.stato_per_prompt(),
            self.nuclei_basali.stato_per_prompt(),
            self.corpo_calloso.stato_per_prompt(),
            self.cingolata.stato_per_prompt(),
            self.dmn.stato_per_prompt(),
            self.ippocampo.stato_per_prompt(),
            "",
            f"WORKSPACE: {self.coscienza.stato_corrente()}",
            f"SINAPSI: {self.sinapsi.descrivi()}",
            "",
            f"ISTRUZIONE EMISFERICA: {self.corpo_calloso.istruzione()}",
            "",
            "NOTA: Questi sono i tuoi stati interni REALI — non li recitare,",
            "ma lasciali influenzare NATURALMENTE il tono e il contenuto.",
            "Se la dopamina è alta, sii più energico e curioso.",
            "Se il GABA è alto, sii più calmo e varia argomento.",
            "Se l'amigdala rileva tristezza, sii più gentile.",
            "Se il conflitto è alto, riconosci l'ambiguità.",
            "Se la motivazione è alta, sii più propositivo.",
            "═══════════════════════════════════════",
        ]
        return "\n".join(parti)

    # ── Stato per Display ───────────────────────────────────

    def stato_display(self) -> Dict:
        """Stato leggibile per /cervello."""
        return {
            "neurotrasmettitori": {
                nome: {
                    "livello": round(s.livello, 3),
                    "trend": s.trend(),
                    "vescicole": round(s.vescicole, 2),
                }
                for nome, s in self.neurochimica.sistemi.items()
            },
            "emozione": {
                "corrente": self.amigdala.emozione,
                "intensità": round(self.amigdala.intensita, 2),
                "valenza": round(self.amigdala.valenza, 2),
                "arousal": round(self.amigdala.arousal, 2),
                "trend": self.amigdala.trend_emotivo(),
                "umore_base": round(self.amigdala.umore_baseline, 3),
            },
            "prefrontale": {
                "inibizione": round(self.pfc.livello_inibizione, 2),
                "working_memory": len(self.pfc.working_memory),
                "obiettivo": self.pfc.obiettivo_corrente,
            },
            "emisferi": {
                "bilancio": round(self.corpo_calloso.bilancio, 2),
                "dominante": self.corpo_calloso.emisfero_dominante(),
            },
            "nuclei_basali": {
                "motivazione": round(self.nuclei_basali.motivazione, 2),
                "prediction_error": round(self.nuclei_basali.prediction_error, 3),
            },
            "cingolata": {
                "conflitto": round(self.cingolata.conflitto, 2),
            },
            "dmn": {
                "attiva": not self.dmn.soppresso,
                "ultimo_tipo": self.dmn.ultimo_tipo,
            },
            "coscienza": {
                "workspace": self.coscienza.contenuto_corrente.get("regione") if self.coscienza.contenuto_corrente else None,
                "integrazione": round(self.coscienza.integrazione, 3),
            },
            "memoria": {
                "tracce_recenti": len(self.ippocampo.tracce_recenti),
                "consolidate": sum(1 for t in self.ippocampo.tracce_recenti if t["consolidato"]),
            },
            "simulazione": {
                "tempo_ms": round(self.t, 1),
                "spikes_totali": self.spikes_totali,
                "messaggi": self.messaggi_processati,
                "temperatura": round(self.temperatura(), 3),
            },
            "regioni": {
                nome: {
                    "attivazione": round(r.attivazione, 3),
                    "neuroni": len(r.popolazione.neuroni),
                    "trend": r.attivazione_trend(),
                }
                for nome, r in self.regioni.items()
            },
        }

    # ── Persistenza ─────────────────────────────────────────

    def salva_stato(self) -> Dict:
        """Serializza stato per salvataggio."""
        return {
            "neurochimica": self.neurochimica.salva_stato(),
            "amigdala": {
                "emozione": self.amigdala.emozione,
                "intensita": self.amigdala.intensita,
                "valenza": self.amigdala.valenza,
                "umore_baseline": self.amigdala.umore_baseline,
                "condizionamenti": self.amigdala.condizionamenti,
            },
            "pfc": {
                "inibizione": self.pfc.livello_inibizione,
                "obiettivo": self.pfc.obiettivo_corrente,
            },
            "nuclei_basali": {
                "motivazione": self.nuclei_basali.motivazione,
                "ricompensa_attesa": self.nuclei_basali.ricompensa_attesa,
            },
            "corpo_calloso": {
                "bilancio": self.corpo_calloso.bilancio,
            },
            "t": self.t,
            "messaggi": self.messaggi_processati,
            "spikes": self.spikes_totali,
        }

    def carica_stato(self, stato: Dict):
        """Ripristina stato da salvataggio."""
        if "neurochimica" in stato:
            self.neurochimica.carica_stato(stato["neurochimica"])
        if "amigdala" in stato:
            a = stato["amigdala"]
            self.amigdala.emozione = a.get("emozione", "neutrale")
            self.amigdala.intensita = a.get("intensita", 0.2)
            self.amigdala.valenza = a.get("valenza", 0.0)
            self.amigdala.umore_baseline = a.get("umore_baseline", 0.1)
            self.amigdala.condizionamenti = a.get("condizionamenti", {})
        if "pfc" in stato:
            self.pfc.livello_inibizione = stato["pfc"].get("inibizione", 0.5)
            self.pfc.obiettivo_corrente = stato["pfc"].get("obiettivo")
        if "nuclei_basali" in stato:
            self.nuclei_basali.motivazione = stato["nuclei_basali"].get("motivazione", 0.5)
            self.nuclei_basali.ricompensa_attesa = stato["nuclei_basali"].get("ricompensa_attesa", 0.0)
        if "corpo_calloso" in stato:
            self.corpo_calloso.bilancio = stato["corpo_calloso"].get("bilancio", 0.0)
        self.t = stato.get("t", 0.0)
        self.messaggi_processati = stato.get("messaggi", 0)
        self.spikes_totali = stato.get("spikes", 0)
