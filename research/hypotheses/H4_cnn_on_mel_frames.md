# H4: Ein 1D-CNN auf Mel-Frames schlägt das MLP auf Clip-Mittelwert-Features

Status: vorregistriert am 2026-12-09, noch nicht gelaufen. Blockiert, bis GTZAN-Audiodateien (`data/genres/<genre>/<genre>.<nnnnn>.au`) oder eine vorberechnete Frame-Tabelle vorliegen. Ohne Daten wird kein Lauf gestartet. Die Registrierung unten gilt unverändert für den ersten Lauf. Änderungen nach dem ersten Blick auf Testergebnisse brauchen eine neue Vorregistrierung.

## Frage
Enthält die zeitliche Struktur der Mel-Spektrogramme Information über das Genre, die die 26 Clip-Mittelwert-Features (6 spektrale + 20 MFCC) verwerfen?

## Hypothese
H4: accuracy(cnn_mel) > accuracy(mlp_all), jeweils auf Track-Ebene.
H0: kein Unterschied oder das MLP ist besser.

## Begründung
Die Clip-Mittelwerte mitteln jede Zeitstruktur weg: Rhythmus, Einsatzmuster und Veränderungen des Timbres über die Zeit. Ein 1D-Faltungsnetz über die Zeitachse mit den Mel-Bändern als Kanälen kann lokale zeitliche Muster lernen, die in Mittelwerten nicht stecken. Dem steht entgegen, dass GTZAN nur 985 Tracks nach der Deduplizierung enthält. Das CNN hat deutlich mehr Parameter und kann bei dieser Datenmenge auch schlechter abschneiden als das MLP. H4 ist deshalb eine echte Wette und kein Selbstläufer.

## Metrik und Entscheidungsregel
- Metrik: Accuracy je Test-Fold auf Track-Ebene.
- Schema: 5 x 10-fold stratifizierte CV, identische Folds wie im Primärlauf (`stratified_folds(y, 10, seed=1000 + r)` auf den 985 deduplizierten Tracks). Alle Fenster eines Tracks liegen immer im selben Fold. Ein Track darf nie mit einem Teil seiner Fenster im Training und mit einem anderen Teil im Test stehen.
- Vorhersage je Track: Mittel der Softmax-Wahrscheinlichkeiten über alle Fenster des Tracks, danach Argmax.
- Test: Nadeau-Bengio-korrigierter gepaarter t-Test auf den Fold-Differenzen (cnn_mel minus mlp_all), korrigiertes 95%-CI.
- BELEGT, wenn p_Holm < 0.05 und das korrigierte CI vollständig > 0 liegt. WIDERLEGT, wenn p_Holm < 0.05 und das CI vollständig < 0 liegt. Sonst NICHT BELEGT. Dasselbe symmetrische Schema wie H1 bis H3.
- Holm-Familie: In dem Lauf, der H4 enthält, umfasst die Familie H1 bis H4 (4 Hypothesen). Die Urteile zu H1 bis H3 bleiben die des Primärlaufs mit 3 Hypothesen. Die Werte aus dem 4er-Lauf werden nur zusätzlich berichtet.
- Zusätzlich McNemar auf den Out-of-Fold-Vorhersagen (Wiederholung 0) als fold-unabhängige Kontrolle.

## Konfiguration
Daten und Vorverarbeitung (festgelegt vor dem ersten Lauf):
- Dieselben 985 Tracks wie im Primärlauf. Die 13 exakten Duplikate und die 2 Label-Konflikt-Tracks aus `results/REPORT.md` werden auch hier entfernt. Zuordnung über den Dateinamen aus `MGC.csv`.
- Audio: 30 s je Clip, Abtastrate 22050 Hz (librosa-Standard), nicht nur die ersten 5 s wie im Notebook, damit CNN und MLP denselben Audio-Umfang sehen.
- Mel-Spektrogramm: `n_fft=2048`, `hop_length=512`, `n_mels=128`, Leistung in dB mit `ref=np.max` je Track. Das entspricht den Parametern des Notebooks `MusicGenreClassification_melspectrogram.ipynb`, ergänzt um `n_mels=128`.
- Fenster: nicht überlappend, je 3 s (rund 129 Frames), also rund 10 Fenster je Track.
- Standardisierung: je Mel-Band, Mittelwert und Standardabweichung ausschließlich aus den Trainings-Tracks des jeweiligen Folds.
- Keine Datenaugmentierung.

Modell `cnn_mel` (Architektur fix, nicht getunt):
- Eingabe: (Zeit, 128), die Mel-Bänder sind die Kanäle.
- Conv1D(128 auf 64, Kernel 5) mit ReLU, MaxPool 2, Conv1D(64 auf 64, Kernel 5) mit ReLU, globales Mittel über die Zeit, Dense(64 auf 10).
- Implementierung in reinem JAX mit He-Initialisierung und handgeschriebenem Adam, wie die bestehenden Modelle.
- Training: 600 Adam-Schritte, Batch 64 Fenster, wie das Primärbudget. lr und l2 je Outer-Fold per innerer 3-fold CV (auf Track-Ebene getrennt) aus demselben Gitter `GRID` wie im Primärlauf, 300 Schritte innen.

Vergleichsmodell `mlp_all` bleibt unverändert aus `CONFIGS`.

Geplante Sensitivität (einmal, nach dem Primärlauf von H4): 1200 Schritte für das CNN. Sie wird als Sensitivität berichtet und ersetzt das Urteil des Primärlaufs nicht. Der Grund: Das CNN trainiert bei 600 Schritten und Batch 64 nur etwa vier Epochen über rund 9000 Fenster und könnte unterfittet sein. Dabei ändert sich nur das Schrittbudget, das Gitter bleibt unverändert.

## Mögliche Fehlerquellen
- Leakage über Fenster: Fenster desselben Tracks in Train und Test. Wird durch Folds auf Track-Ebene ausgeschlossen. Ein Test in `tests/` muss das für jede Zerlegung prüfen.
- Nahezu identische Tracks und gleiche Interpreten über Folds hinweg (Sturm 2013). Exakte Duplikate sind entfernt, nahe Kopien nicht. Sie können ein CNN, das Klangdetails lernt, stärker begünstigen als Mittelwert-Features. Das Ergebnis ist deshalb nur innerhalb von GTZAN aussagekräftig.
- Unterfitting bei 600 Schritten: durch die geplante Sensitivität abgedeckt.
- Overfitting bei rund 9000 stark korrelierten Fenstern aus 900 Trainings-Tracks: kein frühes Stoppen, feste Schrittzahl, L2 aus der inneren CV.
- Skalierung: dB-Spektrogramm mit `ref=np.max` je Track normiert die Lautstärke weg. Das ist gewollt und gilt für alle Tracks gleich.
- Mehrfachtests: Holm über H1 bis H4 im Lauf mit H4, Urteile zu H1 bis H3 bleiben die des Primärlaufs.
- Rechenzeit: Das CNN ist auf CPU deutlich teurer als die MLPs. Ein Vollauf mit innerer CV kann viele Stunden dauern. Vor dem Vollauf wird ein Rauchtest mit 1 x 3-fold und 60 Schritten gefahren, wie bei den anderen Läufen.
