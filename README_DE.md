# 🚀 Chinese-LLM-LoRA-Finetuning

[简体中文](README.md) | [English](README_EN.md) | Deutsch

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Ein Python-Experimentierframework für LoRA-Fine-Tuning mit Schwerpunkt auf chinesischen LLMs: Datenaufbereitung, PEFT-Low-Rank-Adaption, generative Evaluation, Kommandozeileninferenz und lokale Gradio-Demo. Es dient dem Lernen und der Reproduktion des Fine-Tuning-Ablaufs, nicht als validierte Produktivlösung oder modellübergreifender Benchmark.

## ✨ Funktionen

- YAML-gesteuertes LoRA-Training mit Beispielkonfigurationen für DistilGPT2, Qwen und ChatGLM3.
- Konfigurierbarer 4-Bit-Trainingspfad mit bitsandbytes; Kompatibilität hängt von Modell, Hardware, Plattform und Abhängigkeiten ab.
- Laden von JSON/JSONL/CSV-Instruktionsdaten, Feldnormalisierung und Tokenisierung.
- BLEU/ROUGE-Evaluation, Kommandozeileninferenz und interaktive Gradio-Demo.
- Konfigurierbare W&B-/TensorBoard-Protokollierung; ein Dockerfile ist vorhanden, das aktuelle Image und Deployment wurden nicht validiert.

## 🏗️ Architektur

| Pfad | Zweck |
|---|---|
| [src/train.py](src/train.py) | Konfigurationsgesteuertes PEFT-Training |
| [src/data_preprocessing.py](src/data_preprocessing.py) | Laden, Bereinigen, Formatieren und Tokenisieren von Instruktionsdaten |
| [src/evaluate.py](src/evaluate.py) | Generierung und Metriken mit Testdaten |
| [src/inference.py](src/inference.py) | Kommandozeileninferenz |
| [configs/](configs/) | Beispielkonfigurationen für Modelle und Training |
| [demo/gradio_demo.py](demo/gradio_demo.py) | Lokale Web-Demo |
| [scripts/download_data.py](scripts/download_data.py) | Datensatzoptionen, Downloads und Prüfungen |
| [data/](data/) und [results/](results/) | Daten und Artefakte, teilweise lokal vorzubereiten bzw. zu erzeugen |
| [ultimate_qwen_training.py](ultimate_qwen_training.py) | Separater historischer Qwen-Kurztest |

## 🚀 Erste Schritte

### 1. Neue Umgebung erstellen

```bash
git clone https://github.com/roclee2692/Chinese-LLM-LoRA-Finetuning.git
cd Chinese-LLM-LoRA-Finetuning
python -m venv .venv-lora
# Linux/macOS:
source .venv-lora/bin/activate
# Windows PowerShell: .venv-lora\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python verify_installation.py
```

Nicht das versionierte Verzeichnis `llm-lora/` verwenden: Es enthält 624 eingecheckte Dateien einer virtuellen Windows-Umgebung und ist nicht portabel. Einige ältere Batch-Skripte verweisen ebenfalls dorthin. Einen neuen, unbenutzten Umgebungspfad verwenden und erzeugte Umgebungsdateien nicht einchecken.

[requirements.txt](requirements.txt) nennt Mindestversionen, keine gesperrten Versionen. PyTorch/CUDA, Quantisierungsbibliotheken, älterer Modellcode und Transformers-Versionen müssen zusammenpassen. Die Installationsprüfung gibt Diagnosen aus, führt aber kein Training aus und garantiert bei Fehlern keinen von null verschiedenen Exitcode. Der generische Trainer lädt nichtquantisierte Modelle standardmäßig in BF16 und aktiviert BF16-Training; CPU-/macOS-Ausführung ist nicht garantiert. `trust_remote_code` nur für überprüfte, vertrauenswürdige Modellrevisionen verwenden.

### 2. Daten vorbereiten

[quick_test.yaml](configs/quick_test.yaml) erwartet eigene UTF-8-JSONL-Dateien: `data/processed/train.jsonl` und `data/processed/val.jsonl`. Verzeichnis erstellen, Trainings- und unabhängige Validierungsbeispiele trennen und pro Zeile ein Objekt speichern:

```json
{"instruction":"将英文翻译成中文。","input":"Good morning.","output":"早上好。"}
```

Die Validierung soll andere Beispiele enthalten, keine Kopien der Trainingsdaten. Nur zulässige Daten verwenden; dieses Beispiel zeigt das Format, es ist kein Trainingsdatensatz.

- `python scripts/download_data.py --list` listet Datensatzoptionen auf; ohne Argumente erscheint nur die Hilfe. Download und Aufteilung/Konvertierung sind getrennte Schritte.
- Keine ausschließlich tokenisierten Zeilen aus `fix_data_format.py` als Eingabe des generischen Trainers verwenden: Er formatiert und tokenisiert Rohfelder erneut, sodass fehlende Instruktionen und Antworten leer werden. Die Ausweichdatei liegt ebenfalls nicht an den zwei konfigurierten Pfaden.
- Historische Datenhinweise stehen in [data/README.md](data/README.md); deren Statistiken wurden hier nicht unabhängig validiert.

### 3. Konfiguration und Training

```bash
python src/train.py --config configs/quick_test.yaml
```

Zunächst Modelldownload, Zielmodule, Datenpfade, Speicher- und Präzisionskompatibilität prüfen. Der Schnelltest nutzt DistilGPT2, LoRA-Rang 8, eine Epoche, Batchgröße 1, Gradientenakkumulation 8 und maximale Sequenzlänge 256. `save_steps: 50` und `eval_steps: 50` sind Intervalle, keine 50-Schritte-Grenze; der generische Trainer übergibt `max_steps` nicht an Trainer.

| Beispielkonfiguration | Tatsächliches Modell und Umfang |
|---|---|
| [quick_test.yaml](configs/quick_test.yaml) | DistilGPT2; rohe Instruktions-JSONL; kein chinesischsprachiger Benchmark |
| [production_training.yaml](configs/production_training.yaml) | Qwen/Qwen-1_8B-Chat, 4-Bit-Quantisierung, eigene train.json-/val.json-Pfade; der Dateiname bescheinigt keine Produktionsreife |
| [chatglm3_lora.yaml](configs/chatglm3_lora.yaml) | THUDM/chatglm3-6b; BELLE-Datenkonfiguration; bei diesem Audit nicht erneut trainiert |

Für weitere Modelle und Systeme Laden, Zielmodule, Daten und Training separat überprüfen. Eine Konfiguration allein beweist keinen erfolgreichen Test.

### 4. Inferenz, Evaluation und Gradio

Nach tatsächlicher Erzeugung eines Adapters das passende Basismodell verwenden. Die folgenden Pfade entsprechen der Schnelltest-Ausgabekonfiguration; trainierte Gewichte sind nicht enthalten.

```bash
python src/inference.py --model_path results/models/distilgpt2-lora-test --base_model_path distilgpt2 --interactive
python src/inference.py --model_path results/models/distilgpt2-lora-test --base_model_path distilgpt2 --instruction "Explain LoRA"
python src/evaluate.py --model_path results/models/distilgpt2-lora-test --base_model_path distilgpt2 --test_data data/processed/test.jsonl --output_file results/evaluation/test.json
python demo/gradio_demo.py
```

`--test_data` akzeptiert JSON/JSONL; einen separaten Testdatensatz vorbereiten. Die Inferenz akzeptiert optional `--input`, nicht `--input_file`. http://127.0.0.1:7860 öffnen und ein Modell auswählen/laden; das Starten der Oberfläche bestätigt noch kein erfolgreiches Modellladen. Standardmäßig nur lokale Zugriffe, keine öffentliche Freigabe.

BLEU verwendet jieba-Segmentierung; ROUGE nutzt direkt den englischorientierten Standard-Tokenizer von rouge-score. Chinesische Tokenisierung und Referenzverarbeitung vor der Interpretation prüfen. Die Evaluationsschleife überspringt fehlgeschlagene Beispiele; Anzahl und Fehler prüfen. Textüberlappungsmetriken allein belegen keine Instruktionsfolgetreue.

## 📈 Historisches Experiment und Evidenzgrenzen

[TRAINING_SUCCESS_PROOF.md](TRAINING_SUCCESS_PROOF.md) dokumentiert einen Qwen-1.8B-Chat-LoRA-Lauf am 21. September 2025 unter Windows 11 auf einer NVIDIA RTX 4060 Laptop GPU (8 GB). Abgleich des [passenden Skripts](ultimate_qwen_training.py) mit dem historischen Bericht:

| Punkt | Historischer Bericht und Quellcode |
|---|---|
| LoRA | Rang 8; Batchgröße 1 und Akkumulation 1 |
| Daten | 200 gespeicherte Zeilen, erzeugt durch 40-fache Wiederholung von fünf englischen Sätzen, nicht 200 eigenständige chinesische Dialoge |
| Schritte | Konfiguriertes max_steps=10, kein vollständiger Durchlauf des Datensatzes |
| Zeit | Gemeldet: 4,536 Sekunden; Beginn nach Modell-/Dateneinrichtung, einschließlich Trainer.train() und explizitem Speichern von Modell und Tokenizer |
| Export | Historischer Bericht nennt einen Adapter von 6,3 MB; passende Gewichte, Checkpoints und Trainer-State-Dateien fehlen im geprüften Git-Baum, daher keine unabhängige Artefaktprüfung |

Dies dokumentiert einen historischen Kurztest von Training und Adapterexport, nicht chinesischsprachige Instruktionsqualität, Leistung auf unabhängigen Testdaten, Quantisierungsbeschleunigung oder Produktionsreife. Die alten 44,09 samples/s ergeben sich aus 200 gespeicherten Zeilen geteilt durch 4,536 Sekunden und messen nicht den tatsächlichen Beispieldurchsatz. Das Skript speichert Datensatzlänge und konfigurierte Schrittgrenze, keine tatsächlich kumulativ verarbeiteten Zeilen. [Visualisierungsskript](visualize_training_results.py) und historische Grafiken bleiben erhalten, sind aber kein unabhängiger Benchmark.

Dieses README-Audit prüfte Quellcode, Konfiguration, Repository-Baum und Konsistenz historischer Angaben; GPU-Training, Inferenz, Docker-Build und Web-Tests wurden nicht erneut ausgeführt. Kein CI-Workflow gefunden. `tests/` enthält Platzhalter und eine leere Initialisierungsdatei; separate Diagnoseskripte im Hauptverzeichnis wurden nicht ausgeführt.

## 🛠️ Werkzeuge und Fehlerbehebung

- [Installationsdiagnostik](verify_installation.py): importierte Versionen und CUDA-Verfügbarkeit prüfen.
- Datenfehler: Dateipfade, UTF-8-JSONL-Objekte pro Zeile, rohe Instruktionen/Antworten prüfen; doppelte Tokenisierung vermeiden.
- Speicherfehler: Batchgröße oder Sequenzlänge reduzieren; gerätespezifische Quantisierung/Präzision prüfen, statt einen festen VRAM-Wert als Garantie anzusehen.
- Das [Dockerfile](Dockerfile) kopiert den vollständigen Build-Kontext einschließlich der versionierten alten Umgebung, ohne .dockerignore. Kontext und Abhängigkeiten prüfen; kein schlankes oder validiertes Deployment.
- [Datenanalyse-Notebook](notebooks/data_analysis.ipynb) und [Berichtsgenerator](scripts/generate_report.py) sind Hilfsressourcen. Historische Skripte, Notizen, Grafiken und Batch-Dateien bleiben erhalten; Pfade und Argumente vor Nutzung prüfen.

## 🤝 Mitwirken und Lizenz

Korrekturen, überprüfte Ergebnisse und Dokumentationsverbesserungen sind willkommen; siehe [CONTRIBUTING.md](CONTRIBUTING.md). Der Projektcode steht unter MIT, siehe [LICENSE](LICENSE). Eigenständige Lizenzen von Modellen, Datensätzen und Bibliotheken gelten weiterhin.

Danksagung: [Hugging Face Transformers](https://github.com/huggingface/transformers), [Microsoft LoRA](https://github.com/microsoft/LoRA), [PEFT](https://github.com/huggingface/peft), [Gradio](https://github.com/gradio-app/gradio), [ChatGLM](https://github.com/THUDM/ChatGLM-6B), [Qwen](https://github.com/QwenLM/Qwen).

Kontakt: [@roclee2692](https://github.com/roclee2692) oder GitHub Issues.
