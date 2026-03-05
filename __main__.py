"""Entry point per il Terminale Vivo v0.7"""
import sys
import os
import json
import asyncio
import signal
from pathlib import Path
from datetime import datetime

parent = str(Path(__file__).resolve().parent.parent)
if parent not in sys.path:
    sys.path.insert(0, parent)

from terminale_vivo.config import PID_FILE
from terminale_vivo.database import Database
from terminale_vivo.terminale import TerminaleVivo, Demone


def main():
    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == "daemon":
            if len(sys.argv) > 2 and sys.argv[2].lower() == "stop":
                if PID_FILE.exists():
                    try:
                        os.kill(int(PID_FILE.read_text().strip()), signal.SIGTERM)
                        print("  > demone fermato")
                    except OSError:
                        print("  > demone non trovato")
                    PID_FILE.unlink(missing_ok=True)
                else:
                    print("  > demone non attivo")
            else:
                if not os.environ.get("MISTRAL_API_KEY"):
                    print("MISTRAL_API_KEY non trovata")
                    exit(1)
                print("  > demone avviato (PID %d)" % os.getpid())
                Demone().run()
        elif cmd == "pensieri":
            db = Database()
            for pensiero, ts in db.ultimi_pensieri_daemon(20):
                t = datetime.fromisoformat(ts).strftime("%d/%m %H:%M")
                print("  [%s] %s" % (t, pensiero))
        elif cmd == "profilo":
            db = Database()
            p = db.get_profilo()
            print(json.dumps(p, ensure_ascii=False, indent=2) if p else "  > vuoto")
        elif cmd == "ragionamenti":
            db = Database()
            for pensiero, risposta, ts in db.ultimi_ragionamenti(10):
                t = datetime.fromisoformat(ts).strftime("%H:%M:%S")
                print("\n  [%s]\n  pensiero: %s\n  risposta: %s" % (t, pensiero[:400], risposta[:200]))
        elif cmd == "cervello":
            db = Database()
            from terminale_vivo.cervello import Cervello
            c = Cervello(db)
            stato = db.carica_stato_cerebrale()
            if stato:
                c.carica_stato(stato)
            print(json.dumps(c.stato_display(), ensure_ascii=False, indent=2))
        elif cmd == "stats":
            db = Database()
            for k, v in db.statistiche().items():
                print("  %s: %s" % (k, v))
        else:
            print("  uso: python3 -m terminale_vivo [daemon|pensieri|profilo|ragionamenti|cervello|stats]")
    else:
        try:
            asyncio.run(TerminaleVivo().avvia())
        except KeyboardInterrupt:
            print("\n  a dopo.\n")

if __name__ == "__main__":
    main()
