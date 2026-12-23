# Stikla pudeļu iepakojuma defektu noteikšanas prototips

Bakalaura darba "Datorredzē balstītas stikla pudeļu defektu noteikšanas sistēmas izstrāde
simulētos ražošanas apstākļos" programmatūra. Autors: Mikus Ozols, Vidzemes Augstskola.

Prototips katrai pudelei saņem divus attēlus (sānskatu un augšskatu) un nosaka, vai tā ir
DERĪGA vai BRĀĶIS, norādot vienu vai vairākus iemeslus: trūkstošs kroņkorķis, anomāls
kroņkorķis, trūkstoša etiķete, anomāla etiķete, šķība etiķete, nepietiekams pildījums,
pārpildījums, pildījuma līmenis nav nosakāms.

> **Svarīgi.** Pievienotie modeļi un sliekšņi iegūti ar sintētiskiem attēliem, kas veidoti no
> astoņiem fotoattēliem. Pildījuma un slīpuma pielaides failā `config.yaml` ir pieņemtas.
> Pirms lietošanas ar īstām pudelēm modeļi jāapmāca un sliekšņi jānosaka no jauna.

## Uzstādīšana

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   vai   source .venv/bin/activate   (Linux)
pip install -r requirements.txt               (tikai pārbaudei)
pip install -r requirements-dev.txt           (arī apmācībai un testiem)
```

Vajadzīgs Python 3.11 vai jaunāks. Grafiskais procesors nav obligāts.

## Lietošana

```
python -m inspector run samples                    15 paraugu pudeles ar līnijas takti 3,89 pud./s
python -m inspector run samples --rate 0           tas pats bez gaidīšanas
python -m inspector single samples/side/TE0001.jpg samples/top/TE0001.jpg
python -m inspector calibrate attels1.jpg attels2.jpg              mērogs pēc kroņkorķa platuma
python -m inspector calibrate saha_galdins.jpg --chessboard 9x6 --square 5
```

Rezultāti nonāk mapē `output`: `zurnals.csv`, `izbrakesanas_signali.jsonl` un attēli ar
iezīmētiem taisnstūriem. Visus iestatījumus maina failā `config.yaml`.

## Kā atkārtot eksperimentus

```
python tools/generate_dataset.py --photos photos --out data
python tools/train_detector.py   --data data --weights yolo26n.pt --epochs 12
python tools/train_anomaly.py    --data data
python tools/tune_thresholds.py  --data data/threshold --write
python tools/evaluate.py         --data data/test  --out results/test.json
python tools/evaluate.py         --data data/multi --out results/multi.json --no-map
python tools/benchmark.py        --data data/test  --threads 1 2 --stream 600 --out results/speed/run_1.json
python tools/robustness.py       --data data/test
python tools/check_originals.py
python tools/train_detector.py   --data data --weights yolo11n.pt --name yolo11n --out runs/onnx11
python tools/compare_detectors.py yolo26n=models/detector.onnx yolo11n=runs/onnx11/yolo11n.onnx
python -m pytest tests
```

Ātruma mērījums darbā atkārtots piecas reizes (`results/speed/run_1.json` līdz `run_5.json`), jo virtuālās
mašīnas ātrums mainās. Uz cita datora rezultāti būs citi, tādēļ mērījumu vēlams atkārtot.

Apmācība ar `--device 0` izmanto grafisko procesoru un ir daudz ātrāka.

## Kā izmantot savus fotoattēlus

1. Katrai pudelei uzņem divus attēlus ar vienādu datnes nosaukumu mapēs `side` un `top`.
2. Izveido mapes `data/train`, `data/val` (tikai labas pudeles), `data/threshold` un `data/test`
   (labas un bojātas pudeles, katra pudele tikai vienā mapē).
3. Katrā mapē ievieto `annotations.json` tādā pašā formātā, kādu veido `generate_dataset.py`:
   taisnstūri `[x0, y0, x1, y1]` pikseļos, `reasons` ar defektu kodiem un, ja zināms, `fill_mm`.
4. Izmēra kroņkorķa platumu ar bīdmēru, ieraksta to `calibration.reference_mm` un palaiž `calibrate`.
5. Atkārto komandas no iepriekšējās sadaļas, sākot ar `train_detector.py`.

## Uzbūve

| Mape | Saturs |
|---|---|
| `inspector/` | pārbaudes ķēde: ievade, objektu noteikšana, ģeometrija, izgriešana, izskata pārbaude, lēmums, izvade |
| `tools/` | datu kopas ģenerators, apmācība, sliekšņi, mērījumi |
| `tests/` | automātiskie testi, katrs saistīts ar prasību FP vai NFP |
| `models/` | trīs ONNX modeļi |
| `photos/` | astoņi oriģinālie fotoattēli |
| `samples/` | 15 pudeles testiem un demonstrācijai |
| `results/` | eksperimentu rezultāti JSON formātā |

## Licence

Pirmkods pieejams ar AGPL-3.0 licenci (skat. `LICENSE`), jo objektu noteikšanas modelis apmācīts
ar Ultralytics YOLO26, kam ir šī licence. Komerciālai izmantošanai bez pirmkoda publicēšanas
vajadzīga Ultralytics maksas licence.
