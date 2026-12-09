# H1: Nichtlineare Entscheidungsgrenzen schlagen das lineare Modell

Status: BELEGT (Lauf 2026-11-15 auf 985 deduplizierten Clips, 5 x 10-fold mit innerer 3-fold CV für lr/l2, Differenz +0.057, p_Holm 2.9e-3, korrigiertes CI [+0.020, +0.094]). Details: results/REPORT.md

## Frage
Reichen die 26 Clip-Mittelwert-Features (6 spektrale + 20 MFCC) für lineare Trennbarkeit der 10 GTZAN-Genres,
oder braucht es nichtlineare Entscheidungsgrenzen?

## Hypothese
H1: accuracy(mlp_all) > accuracy(softmax_all)
H0: kein Unterschied oder Softmax besser.

## Begründung
Genres wie metal/rock oder disco/pop überlappen in Mittelwert-Features. Ein zweischichtiges MLP (128-64, ReLU)
kann Wechselwirkungen zwischen MFCC-Koeffizienten und spektralem Schwerpunkt abbilden, Softmax-Regression nicht.

## Metrik und Entscheidungsregel
- Accuracy, 5 x 10-fold stratifizierte CV, identische Folds für beide Modelle (gepaart).
- BELEGT, wenn p_korrigiert (Nadeau-Bengio) < 0.05 und 95%-Bootstrap-CI der Differenz > 0.
- Zusätzlich McNemar auf Out-of-Fold-Vorhersagen als fold-unabhängige Kontrolle.

## Konfiguration
softmax_all: Softmax-Regression. mlp_all: hidden [128, 64]. lr und l2 je Outer-Fold per innerer 3-fold CV aus GRID (lr 1e-3/3e-3/1e-2 x l2 1e-4/1e-3). 600 Adam-Schritte, Batch 64.

## Mögliche Fehlerquellen
- Softmax unterfitted bei zu wenigen Schritten: Sanity-Check über Trainingsverlust in tests/.
- MLP overfittet bei 900 Trainingsclips: L2 und frühes Stoppen via feste Schrittzahl.

## Sensitivitätsanalyse (vorregistriert am 2026-12-07; Interpretationsregeln präzisiert am 2026-12-09, vor Sichtung der Ergebnisse)
Anlass: Softmax hat im Primärlauf in allen Outer-Folds lr=1e-2 gewählt, den oberen Rand des Gitters. Ob H1 davon abhängt,
wird mit einem erweiterten Gitter geprüft. Der Primärbefund oben bleibt maßgeblich, bis eine neue Vorregistrierung ihn ändert.

Festlegung (Code: SENSITIVITY_GRID, SENSITIVITY_STEPS in experiment.py, Aufruf `python experiment.py --sensitivity`):
- Gitter: lr {1e-3, 3e-3, 1e-2, 3e-2} x l2 {1e-4, 1e-3}. Der Primärlauf verwendet weiterhin das Gitter ohne lr 3e-2.
- Schritte: 1200 äußere Adam-Schritte, innere CV 600 Schritte (max(Schritte // 2, 20)). Batch 64.
- Folds, Repeats und Seed-Schema sind identisch zum Primärlauf (5 x 10-fold). Alle Hypothesen und die Entscheidungsregel bleiben unverändert, Holm über dieselbe Familie.
- Ausgabe nach results/sensitivity/. Der Bericht enthält einen Vergleichsabschnitt mit dem Primärlauf.
- Keine weitere Gitter-Erweiterung in dieser Analyse, auch dann nicht, wenn Softmax erneut am neuen Rand liegt.

Interpretation (vorab festgelegt):
Präzisierung vom 2026-12-09, nach einem Review-Hinweis und vor Sichtung der Ergebnisse: Der Sensitivitätslauf ändert das Gitter und
zugleich das Schrittbudget (äußere 600 auf 1200, innere 300 auf 600). Ein geändertes Urteil lässt sich daher dem kombinierten Setup
zuschreiben, nicht dem Gitter allein. Eine Zuordnung zum Gitter bräuchte eine Kontrolle mit erweitertem Gitter und unverändertem Budget.
- H1 bleibt BELEGT mit korrigiertem CI > 0: Richtung und Befund sind robust gegenüber dem erweiterten Setup (Gitter mit lr 3e-2 und doppeltes Schrittbudget). Die Größe der Differenz wird im Vergleich berichtet.
- H1 wird NICHT BELEGT oder WIDERLEGT: Der Befund hängt vom kombinierten Setup ab (Gitter und Schrittbudget, nicht trennbar). Das Primärurteil bleibt berichtet, im Status wird der Vorbehalt vermerkt. Eine Änderung des Primärurteils braucht eine neue Vorregistrierung.
- Softmax wählt überwiegend weiterhin lr=3e-2: Der Rand ist nicht überwunden, die Gittersensitivität bleibt ungeklärt und wird als Einschränkung berichtet. Daraus folgt keine Schranke für den Vorteil des MLP: Die innere CV maximiert die Validierungs-Accuracy, die berichtete Differenz stammt aus getrennt trainierten Outer-Fold-Modellen, und ein weiter ausgedehntes Gitter könnte die Differenz unverändert lassen, verkleinern oder vergrößern.

### Ergebnis der Sensitivitätsanalyse (Lauf 2026-12-09)
H1 bleibt BELEGT: Differenz +0.0578, korrigiertes CI [+0.0216, +0.0940], p_Holm 2.34e-3 (Primärlauf: +0.0570, [+0.0204, +0.0936], 2.93e-3). H2 und H3 bleiben ebenfalls BELEGT. Nach der vorab festgelegten Regel ist der Befund damit robust gegenüber dem erweiterten Setup (Gitter mit lr 3e-2 und doppeltes Schrittbudget).
Einschränkung: Softmax wählt in 25 von 50 Outer-Folds lr=3e-2 und in 25 von 50 lr=1e-2. Der neue Gitterrand wird also in der Hälfte der Folds gewählt, die Gittersensitivität bleibt ungeklärt. Gitter und Schrittbudget sind in diesem Lauf nicht getrennt; die Trennung liefert der Kontrolllauf unten. Details: results/sensitivity/REPORT.md.

## Kontrolllauf (vorregistriert am 2026-12-09, vor dem Lauf)
Zweck: Die Sensitivitätsanalyse ändert Gitter und Schrittbudget gemeinsam. Der Kontrolllauf ändert nur das Gitter und trennt so beide Effekte.

Festlegung (Code: Flag `--control` in experiment.py, Aufruf `python experiment.py --control`):
- Gitter: wie in der Sensitivitätsanalyse, lr {1e-3, 3e-3, 1e-2, 3e-2} x l2 {1e-4, 1e-3}.
- Schritte: wie im Primärlauf, 600 äußere und 300 innere Adam-Schritte. Batch 64.
- Folds, Repeats, Seed-Schema, Hypothesen, Entscheidungsregel und Holm-Familie sind identisch zum Primärlauf.
- Ausgabe nach results/control/. Der Bericht vergleicht mit dem Primärlauf.

Interpretation (vorab festgelegt):
- Vergleichspaare: Primärlauf gegen Kontrolle zeigt den reinen Gitter-Effekt, Kontrolle gegen Sensitivitätslauf den reinen Budget-Effekt.
- H1 bleibt BELEGT: Der Befund besteht unter dem erweiterten Gitter bei unverändertem Budget.
- H1 wird NICHT BELEGT oder WIDERLEGT: Der Befund hängt vom Gitter ab. Das Primärurteil bleibt berichtet, im Status wird der Vorbehalt vermerkt. Eine Änderung braucht eine neue Vorregistrierung.
- Unterschiede der H1-Differenz zwischen zwei Läufen, die kleiner sind als die halbe Breite des korrigierten CI, gelten als nicht unterscheidbar und werden nicht als Effekt gedeutet.
- Der Anteil der Folds, in denen softmax_all lr=3e-2 wählt, wird berichtet. Eine weitere Gitter-Erweiterung folgt daraus nicht.

### Ergebnis des Kontrolllaufs (Lauf 2026-12-09)
H1 bleibt BELEGT: Differenz +0.0646, korrigiertes CI [+0.0298, +0.0995], p_Holm 5.01e-4. H2 und H3 bleiben ebenfalls BELEGT. Nach der vorab festgelegten Regel besteht der Befund damit unter dem erweiterten Gitter bei unverändertem Budget von 600 Schritten.

| Lauf | Gitter | Schritte | H1-Differenz | halbe CI-Breite | p_Holm | softmax_all | mlp_all |
|---|---|---|---|---|---|---|---|
| Primär | 6 Punkte | 600 | +0.0570 | 0.0366 | 2.93e-3 | 0.6180 | 0.6750 |
| Kontrolle | 8 Punkte (lr bis 3e-2) | 600 | +0.0646 | 0.0348 | 5.01e-4 | 0.6104 | 0.6750 |
| Sensitivität | 8 Punkte (lr bis 3e-2) | 1200 | +0.0578 | 0.0362 | 2.34e-3 | 0.6178 | 0.6756 |

Nach der vorab festgelegten Regel gelten Unterschiede der H1-Differenz zwischen zwei Läufen, die kleiner sind als die halbe CI-Breite, als nicht unterscheidbar. Das trifft auf alle drei Paarungen zu (größter Unterschied 0.0076 gegen eine halbe Breite von ca. 0.035). Gitter-Effekt und Budget-Effekt auf die H1-Differenz sind damit nicht nachweisbar.

Beobachtungen ohne Deutungsanspruch: Bei 600 Schritten wählt softmax_all in 45 von 50 Outer-Folds den neuen Rand lr=3e-2, bei 1200 Schritten in 25 von 50. Die Accuracy von softmax_all ist mit dem erweiterten Gitter bei 600 Schritten nicht höher als im Primärlauf (0.6104 gegen 0.6180, im Rahmen der Streuung). Die Wahl des höheren Rands durch die innere CV ging also nicht mit einer besseren Outer-Fold-Accuracy einher. Details: results/control/REPORT.md.
