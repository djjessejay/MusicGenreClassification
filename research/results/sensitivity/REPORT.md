# Sensitivitätsanalyse: Genre-Klassifikation auf GTZAN-Features (JAX)

Dies ist eine Abweichung vom vorregistrierten Primärsetup (erweitertes Gitter, mehr Schritte). Der Primärbefund steht in results/REPORT.md und bleibt maßgeblich. Die Analyse prüft, ob die Urteile unter einem erweiterten Setup (Gitter mit lr 3e-2 und doppeltes Schrittbudget) bestehen. Gitter und Schrittbudget ändern sich gemeinsam, ein Unterschied lässt sich daher nicht dem Gitter allein zuordnen.

Erzeugt: 2026-12-09 03:42:10 UTC  
Befehl: `python experiment.py --sensitivity`  
Setup: 5 x 10-fold stratifizierte CV, 1200 Adam-Schritte, Batch 64, z-Standardisierung je Fold.  
Hyperparameter: innere 3-fold CV je Outer-Fold über 8 Gitterpunkte (lr x l2), 600 Schritte innen.  
Umgebung: Python 3.13.18, JAX 0.12.0.1, Linux-6.18.44-fc-v1401-x86_64-with-glibc2.39

## Modelle (Accuracy, Mittel +- Std über alle Folds)

| Konfiguration | Features | Hidden | Accuracy | häufigste Wahl (lr, l2) |
|---|---|---|---|---|
| softmax_all | 26 | - | 0.6178 +- 0.0465 | lr=0.03, l2=0.0001 (17x) |
| mlp_all | 26 | [128, 64] | 0.6756 +- 0.0428 | lr=0.003, l2=0.001 (23x) |
| softmax_mfcc | 20 | - | 0.5545 +- 0.0462 | lr=0.01, l2=0.001 (25x) |
| mlp_mfcc | 20 | [128, 64] | 0.6057 +- 0.0486 | lr=0.001, l2=0.001 (13x) |

Gewählte Hyperparameter je Konfiguration (Anzahl Outer-Folds):

| Konfiguration | lr=0.001, l2=0.0001 | lr=0.001, l2=0.001 | lr=0.003, l2=0.0001 | lr=0.003, l2=0.001 | lr=0.01, l2=0.0001 | lr=0.01, l2=0.001 | lr=0.03, l2=0.0001 | lr=0.03, l2=0.001 |
|---|---|---|---|---|---|---|---|---|
| softmax_all | 0 | 0 | 0 | 0 | 10 | 15 | 17 | 8 |
| mlp_all | 1 | 0 | 7 | 23 | 13 | 6 | 0 | 0 |
| softmax_mfcc | 0 | 0 | 0 | 0 | 11 | 25 | 5 | 9 |
| mlp_mfcc | 2 | 13 | 6 | 13 | 8 | 6 | 0 | 2 |

Zufallsniveau bei 10 annähernd balancierten Klassen: ca. 0.10

### Datenbereinigung

Clips nach Deduplizierung: 985 von 1000.  
Entfernte exakte Kopien (13): disco.00098.au, hiphop.00039.au, hiphop.00076.au, metal.00034.au, metal.00040.au, metal.00041.au, metal.00043.au, metal.00063.au, metal.00065.au, metal.00066.au, pop.00060.au, pop.00071.au, reggae.00081.au  
Entfernt wegen Label-Konflikt bei identischen Features (2): metal.00058.au, rock.00016.au

## Hypothesen

Entscheidungsregel (vorregistriert, symmetrisch): BELEGT, wenn das Holm-adjustierte korrigierte p (Nadeau-Bengio, Familie von 3 Hypothesen) < 0.05 und das korrigierte 95%-CI der Differenz vollständig > 0 liegt. WIDERLEGT bei p_Holm < 0.05 und CI < 0. Sonst NICHT BELEGT. Das unkorrigierte Bootstrap-CI ist nur zur Information angegeben.

### H1: Nichtlineare Entscheidungsgrenzen schlagen das lineare Modell auf den 26 Features

Behauptung: accuracy(mlp_all) > accuracy(softmax_all)  
Mittlere Differenz: +0.0578 (Std 0.0498, 50 gepaarte Folds)  
95%-CI korrigiert (Nadeau-Bengio): [+0.0216, +0.0940]  
95%-CI Bootstrap unkorrigiert (nur Info): [+0.0442, +0.0715]  
t-Test naiv: t=8.20, p=9.50e-11  
t-Test korrigiert (Nadeau-Bengio): t=3.21, p=2.34e-03  
p Holm-adjustiert: 2.34e-03  
McNemar (OOF, Wiederholung 0): nur A richtig=144, nur B richtig=72, p=1.09e-06  
**Urteil: BELEGT**

### H2: Die 6 spektralen Zusatzfeatures bringen einen Gewinn über MFCC-only hinaus (MLP)

Behauptung: accuracy(mlp_all) > accuracy(mlp_mfcc)  
Mittlere Differenz: +0.0699 (Std 0.0456, 50 gepaarte Folds)  
95%-CI korrigiert (Nadeau-Bengio): [+0.0368, +0.1030]  
95%-CI Bootstrap unkorrigiert (nur Info): [+0.0574, +0.0823]  
t-Test naiv: t=10.84, p=1.28e-14  
t-Test korrigiert (Nadeau-Bengio): t=4.25, p=9.69e-05  
p Holm-adjustiert: 2.91e-04  
McNemar (OOF, Wiederholung 0): nur A richtig=135, nur B richtig=56, p=1.04e-08  
**Urteil: BELEGT**

### H3: Die 6 spektralen Zusatzfeatures bringen einen Gewinn über MFCC-only hinaus (Softmax)

Behauptung: accuracy(softmax_all) > accuracy(softmax_mfcc)  
Mittlere Differenz: +0.0634 (Std 0.0419, 50 gepaarte Folds)  
95%-CI korrigiert (Nadeau-Bengio): [+0.0330, +0.0938]  
95%-CI Bootstrap unkorrigiert (nur Info): [+0.0521, +0.0747]  
t-Test naiv: t=10.70, p=2.04e-14  
t-Test korrigiert (Nadeau-Bengio): t=4.19, p=1.16e-04  
p Holm-adjustiert: 2.91e-04  
McNemar (OOF, Wiederholung 0): nur A richtig=109, nur B richtig=50, p=3.31e-06  
**Urteil: BELEGT**

## Fehleranalyse bestes Modell (mlp_all, Out-of-Fold, Wiederholung 0)

| Genre | Recall |
|---|---|
| rock | 0.52 |
| reggae | 0.56 |
| disco | 0.60 |
| country | 0.61 |
| hiphop | 0.67 |
| blues | 0.74 |
| jazz | 0.74 |
| metal | 0.77 |
| pop | 0.79 |
| classical | 0.91 |

Konfusionsmatrix (Zeile = wahr, Spalte = vorhergesagt):

| | blues | classical | country | disco | hiphop | jazz | metal | pop | reggae | rock |
|---|---|---|---|---|---|---|---|---|---|---|
| blues | 74 | 0 | 5 | 3 | 1 | 5 | 6 | 0 | 0 | 6 |
| classical | 1 | 91 | 0 | 1 | 0 | 5 | 0 | 0 | 1 | 1 |
| country | 8 | 2 | 61 | 3 | 3 | 7 | 0 | 4 | 5 | 7 |
| disco | 4 | 2 | 0 | 59 | 7 | 1 | 3 | 5 | 9 | 9 |
| hiphop | 0 | 1 | 3 | 4 | 66 | 0 | 4 | 3 | 14 | 3 |
| jazz | 2 | 6 | 6 | 3 | 0 | 74 | 0 | 0 | 3 | 6 |
| metal | 8 | 0 | 1 | 2 | 5 | 1 | 71 | 0 | 1 | 3 |
| pop | 0 | 1 | 5 | 4 | 3 | 1 | 0 | 77 | 4 | 3 |
| reggae | 2 | 1 | 7 | 6 | 13 | 3 | 0 | 7 | 55 | 5 |
| rock | 6 | 0 | 6 | 13 | 3 | 7 | 3 | 0 | 10 | 51 |

## Vergleich mit dem Primärlauf

Primär: Gitter lr {1e-3, 3e-3, 1e-2} x l2 {1e-4, 1e-3}, 600 Schritte. Sensitivität: Gitter lr {1e-3, 3e-3, 1e-2, 3e-2} x l2 {1e-4, 1e-3}, 1200 Schritte. Beide Läufe nutzen dieselbe Entscheidungsregel und dieselben Hypothesen.

| Hypothese | Primär: Differenz | Primär: CI korr. | Primär: p_Holm | Primär: Urteil | Sensitivität: Differenz | Sensitivität: CI korr. | Sensitivität: p_Holm | Sensitivität: Urteil |
|---|---|---|---|---|---|---|---|---|
| H1 | +0.0570 | [+0.0204, +0.0936] | 2.93e-03 | BELEGT | +0.0578 | [+0.0216, +0.0940] | 2.34e-03 | BELEGT |
| H2 | +0.0642 | [+0.0333, +0.0950] | 2.43e-04 | BELEGT | +0.0699 | [+0.0368, +0.1030] | 2.91e-04 | BELEGT |
| H3 | +0.0664 | [+0.0370, +0.0958] | 1.12e-04 | BELEGT | +0.0634 | [+0.0330, +0.0938] | 2.91e-04 | BELEGT |

Anteil der Outer-Folds mit lr=0.03 (oberer Gitterrand) je Konfiguration:

| Konfiguration | Anteil lr=0.03 | Anteil lr=1e-2 |
|---|---|---|
| softmax_all | 25/50 | 25/50 |
| mlp_all | 0/50 | 19/50 |
| softmax_mfcc | 14/50 | 36/50 |
| mlp_mfcc | 2/50 | 14/50 |

## Einschränkungen

- GTZAN enthält bekannte Duplikate, Fehllabels und Artefakte (Sturm 2013). Exakte Feature-Duplikate sind oben entfernt; nahezu identische Clips und Fehllabels bleiben. Absolute Werte sind nicht auf andere Datensätze übertragbar, die Paarvergleiche innerhalb des Datensatzes bleiben gültig.
- Features sind Clip-Mittelwerte (30 s); zeitliche Struktur ist nicht modelliert.
- Hyperparameter werden je Outer-Fold per innerer CV aus einem festen Gitter gewählt (bei --no-tune fix). Architektur (Hidden-Grössen) und Schrittzahl bleiben fix.

## Reproduktion

```bash
cd research && pip install -r requirements.txt && python experiment.py --sensitivity
```
