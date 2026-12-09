# Kontrolllauf: erweitertes Gitter bei unverändertem Schrittbudget (JAX)

Dies ist eine Abweichung vom vorregistrierten Primärsetup (nur das Gitter ist um lr 3e-2 erweitert, das Schrittbudget bleibt bei 600). Der Primärbefund steht in results/REPORT.md und bleibt maßgeblich. Der Lauf trennt den Gitter-Effekt vom Budget-Effekt der Sensitivitätsanalyse.

Erzeugt: 2026-12-09 11:21:38 UTC  
Befehl: `python experiment.py --control`  
Setup: 5 x 10-fold stratifizierte CV, 600 Adam-Schritte, Batch 64, z-Standardisierung je Fold.  
Hyperparameter: innere 3-fold CV je Outer-Fold über 8 Gitterpunkte (lr x l2), 300 Schritte innen.  
Umgebung: Python 3.13.18, JAX 0.12.0.1, Linux-6.18.44-fc-v1422-x86_64-with-glibc2.39

## Modelle (Accuracy, Mittel +- Std über alle Folds)

| Konfiguration | Features | Hidden | Accuracy | häufigste Wahl (lr, l2) |
|---|---|---|---|---|
| softmax_all | 26 | - | 0.6104 +- 0.0425 | lr=0.03, l2=0.0001 (24x) |
| mlp_all | 26 | [128, 64] | 0.6750 +- 0.0380 | lr=0.01, l2=0.0001 (16x) |
| softmax_mfcc | 20 | - | 0.5464 +- 0.0462 | lr=0.03, l2=0.001 (22x) |
| mlp_mfcc | 20 | [128, 64] | 0.6109 +- 0.0438 | lr=0.01, l2=0.001 (16x) |

Gewählte Hyperparameter je Konfiguration (Anzahl Outer-Folds):

| Konfiguration | lr=0.001, l2=0.0001 | lr=0.001, l2=0.001 | lr=0.003, l2=0.0001 | lr=0.003, l2=0.001 | lr=0.01, l2=0.0001 | lr=0.01, l2=0.001 | lr=0.03, l2=0.0001 | lr=0.03, l2=0.001 |
|---|---|---|---|---|---|---|---|---|
| softmax_all | 0 | 0 | 0 | 0 | 2 | 3 | 24 | 21 |
| mlp_all | 0 | 0 | 6 | 15 | 16 | 13 | 0 | 0 |
| softmax_mfcc | 0 | 0 | 0 | 0 | 8 | 11 | 9 | 22 |
| mlp_mfcc | 2 | 2 | 4 | 14 | 12 | 16 | 0 | 0 |

Zufallsniveau bei 10 annähernd balancierten Klassen: ca. 0.10

### Datenbereinigung

Clips nach Deduplizierung: 985 von 1000.  
Entfernte exakte Kopien (13): disco.00098.au, hiphop.00039.au, hiphop.00076.au, metal.00034.au, metal.00040.au, metal.00041.au, metal.00043.au, metal.00063.au, metal.00065.au, metal.00066.au, pop.00060.au, pop.00071.au, reggae.00081.au  
Entfernt wegen Label-Konflikt bei identischen Features (2): metal.00058.au, rock.00016.au

## Hypothesen

Entscheidungsregel (vorregistriert, symmetrisch): BELEGT, wenn das Holm-adjustierte korrigierte p (Nadeau-Bengio, Familie von 3 Hypothesen) < 0.05 und das korrigierte 95%-CI der Differenz vollständig > 0 liegt. WIDERLEGT bei p_Holm < 0.05 und CI < 0. Sonst NICHT BELEGT. Das unkorrigierte Bootstrap-CI ist nur zur Information angegeben.

### H1: Nichtlineare Entscheidungsgrenzen schlagen das lineare Modell auf den 26 Features

Behauptung: accuracy(mlp_all) > accuracy(softmax_all)  
Mittlere Differenz: +0.0646 (Std 0.0480, 50 gepaarte Folds)  
95%-CI korrigiert (Nadeau-Bengio): [+0.0298, +0.0995]  
95%-CI Bootstrap unkorrigiert (nur Info): [+0.0518, +0.0781]  
t-Test naiv: t=9.52, p=1.00e-12  
t-Test korrigiert (Nadeau-Bengio): t=3.73, p=5.01e-04  
p Holm-adjustiert: 5.01e-04  
McNemar (OOF, Wiederholung 0): nur A richtig=138, nur B richtig=70, p=2.79e-06  
**Urteil: BELEGT**

### H2: Die 6 spektralen Zusatzfeatures bringen einen Gewinn über MFCC-only hinaus (MLP)

Behauptung: accuracy(mlp_all) > accuracy(mlp_mfcc)  
Mittlere Differenz: +0.0642 (Std 0.0425, 50 gepaarte Folds)  
95%-CI korrigiert (Nadeau-Bengio): [+0.0333, +0.0950]  
95%-CI Bootstrap unkorrigiert (nur Info): [+0.0528, +0.0759]  
t-Test naiv: t=10.66, p=2.28e-14  
t-Test korrigiert (Nadeau-Bengio): t=4.18, p=1.22e-04  
p Holm-adjustiert: 2.44e-04  
McNemar (OOF, Wiederholung 0): nur A richtig=142, nur B richtig=55, p=4.69e-10  
**Urteil: BELEGT**

### H3: Die 6 spektralen Zusatzfeatures bringen einen Gewinn über MFCC-only hinaus (Softmax)

Behauptung: accuracy(softmax_all) > accuracy(softmax_mfcc)  
Mittlere Differenz: +0.0640 (Std 0.0412, 50 gepaarte Folds)  
95%-CI korrigiert (Nadeau-Bengio): [+0.0341, +0.0940]  
95%-CI Bootstrap unkorrigiert (nur Info): [+0.0529, +0.0752]  
t-Test naiv: t=10.98, p=8.23e-15  
t-Test korrigiert (Nadeau-Bengio): t=4.30, p=8.13e-05  
p Holm-adjustiert: 2.44e-04  
McNemar (OOF, Wiederholung 0): nur A richtig=117, nur B richtig=50, p=2.28e-07  
**Urteil: BELEGT**

## Fehleranalyse bestes Modell (mlp_all, Out-of-Fold, Wiederholung 0)

| Genre | Recall |
|---|---|
| disco | 0.54 |
| reggae | 0.55 |
| rock | 0.55 |
| country | 0.61 |
| hiphop | 0.66 |
| blues | 0.71 |
| jazz | 0.72 |
| pop | 0.77 |
| metal | 0.79 |
| classical | 0.92 |

Konfusionsmatrix (Zeile = wahr, Spalte = vorhergesagt):

| | blues | classical | country | disco | hiphop | jazz | metal | pop | reggae | rock |
|---|---|---|---|---|---|---|---|---|---|---|
| blues | 71 | 0 | 8 | 3 | 1 | 6 | 4 | 0 | 0 | 7 |
| classical | 1 | 92 | 1 | 0 | 1 | 3 | 0 | 0 | 1 | 1 |
| country | 8 | 2 | 61 | 4 | 3 | 6 | 0 | 2 | 7 | 7 |
| disco | 4 | 2 | 2 | 53 | 7 | 3 | 4 | 4 | 9 | 11 |
| hiphop | 1 | 2 | 4 | 6 | 65 | 0 | 5 | 2 | 11 | 2 |
| jazz | 2 | 7 | 7 | 2 | 0 | 72 | 0 | 0 | 5 | 5 |
| metal | 8 | 1 | 1 | 1 | 6 | 1 | 73 | 0 | 0 | 1 |
| pop | 0 | 1 | 3 | 9 | 3 | 2 | 0 | 75 | 2 | 3 |
| reggae | 2 | 0 | 8 | 4 | 16 | 6 | 0 | 4 | 54 | 5 |
| rock | 3 | 0 | 6 | 12 | 3 | 7 | 2 | 1 | 11 | 54 |

## Vergleich mit dem Primärlauf

Primär: Gitter lr {1e-3, 3e-3, 1e-2} x l2 {1e-4, 1e-3}, 600 Schritte. Kontrolle: Gitter lr {1e-3, 3e-3, 1e-2, 3e-2} x l2 {1e-4, 1e-3}, 600 Schritte. Beide Läufe nutzen dieselbe Entscheidungsregel und dieselben Hypothesen.

| Hypothese | Primär: Differenz | Primär: CI korr. | Primär: p_Holm | Primär: Urteil | Kontrolle: Differenz | Kontrolle: CI korr. | Kontrolle: p_Holm | Kontrolle: Urteil |
|---|---|---|---|---|---|---|---|---|
| H1 | +0.0570 | [+0.0204, +0.0936] | 2.93e-03 | BELEGT | +0.0646 | [+0.0298, +0.0995] | 5.01e-04 | BELEGT |
| H2 | +0.0642 | [+0.0333, +0.0950] | 2.43e-04 | BELEGT | +0.0642 | [+0.0333, +0.0950] | 2.44e-04 | BELEGT |
| H3 | +0.0664 | [+0.0370, +0.0958] | 1.12e-04 | BELEGT | +0.0640 | [+0.0341, +0.0940] | 2.44e-04 | BELEGT |

Anteil der Outer-Folds mit lr=0.03 (oberer Gitterrand) je Konfiguration:

| Konfiguration | Anteil lr=0.03 | Anteil lr=1e-2 |
|---|---|---|
| softmax_all | 45/50 | 5/50 |
| mlp_all | 0/50 | 29/50 |
| softmax_mfcc | 31/50 | 19/50 |
| mlp_mfcc | 0/50 | 28/50 |

## Einschränkungen

- GTZAN enthält bekannte Duplikate, Fehllabels und Artefakte (Sturm 2013). Exakte Feature-Duplikate sind oben entfernt; nahezu identische Clips und Fehllabels bleiben. Absolute Werte sind nicht auf andere Datensätze übertragbar, die Paarvergleiche innerhalb des Datensatzes bleiben gültig.
- Features sind Clip-Mittelwerte (30 s); zeitliche Struktur ist nicht modelliert.
- Hyperparameter werden je Outer-Fold per innerer CV aus einem festen Gitter gewählt (bei --no-tune fix). Architektur (Hidden-Grössen) und Schrittzahl bleiben fix.

## Reproduktion

```bash
cd research && pip install -r requirements.txt && python experiment.py --control
```
