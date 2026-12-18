# Aircraft Sensor Drift & Fault Classification

Manutenzione predittiva per motori aeronautici: un classificatore supervisionato che, a partire dalle letture dei sensori di un motore turbofan, stima se l'unità è **sana**, **in degradazione** o **prossima al guasto**.

Progetto del corso di Data Mining, sviluppato seguendo la metodologia **CRISP-DM**.

## Il problema

Il dataset contiene, per ogni motore, la serie temporale di 3 impostazioni operative e 21 sensori (pressioni, temperature, regimi di rotazione), dal primo ciclo fino al guasto. La struttura è la stessa del noto benchmark NASA C-MAPSS.

Per ogni riga calcolo la **Remaining Useful Life** (RUL = cicli al guasto − ciclo corrente) e la trasformo in tre classi:

| RUL | Classe | Significato operativo |
|---|---|---|
| ≥ 70 | 0 – Sano | Operatività normale |
| 20 – 69 | 1 – Degradazione | Allerta manutenzione |
| < 20 | 2 – Guasto | Stop immediato |

La classe che conta di più è la **1**: è quella che permette di intervenire *prima* del guasto. Per questo la metrica principale è l'**F2-score sulla classe 1**, che pesa la recall il doppio della precision (un allarme mancato costa molto più di un falso allarme).

## Approccio

1. **Esplorazione**: andamento dei sensori nel tempo, distribuzione delle condizioni operative e della vita utile dei motori.
2. **Pre-processing**: rimozione dei 7 segnali a varianza quasi nulla, normalizzazione Min-Max stimata solo sul training set.
3. **Split senza data leakage**: train e test sono divisi **per ID motore** e la cross-validation usa `GroupKFold`, così il modello viene valutato su motori mai visti, come in un caso reale.
4. **Modelli confrontati**: Random Forest, SVM (lineare e RBF), k-NN e AdaBoost, ognuno con 3 configurazioni scelte in cross-validation sull'F2 della classe 1, con pesi di classe bilanciati.
5. **Tuning della soglia decisionale** del modello migliore per aumentare la sensibilità sulla classe 1.

## Risultati

Cross-validation (F2 medio sulla classe 1):

| Modello | Configurazione | F2 classe 1 | Dev. std |
|---|---|---|---|
| **Random Forest** | max_depth 10, 100 alberi | **0.724** | 0.041 |
| SVM | kernel RBF, C = 1 | 0.719 | 0.030 |
| k-NN | k = 10, pesi per distanza | 0.636 | 0.050 |
| AdaBoost | migliore configurazione | 0.625 | 0.043 |

Sul test set (motori esclusi dall'addestramento) la Random Forest ottiene **accuracy 0.87** e **F2 sulla classe 1 di 0.77**, con una **recall del 90%** sulle unità in degradazione. L'analisi della feature importance indica quali sensori anticipano meglio il degrado.

## Struttura

```
notebooks/
└── progetto_dm_aircraft.ipynb   # analisi completa, commentata passo per passo
data/                            # non versionata: vedi sotto
```

## Come eseguirlo

1. Scarica il dataset e salva il file come `data/data.txt` (colonne separate da spazi: id, ciclo, 3 impostazioni, 21 sensori).
2. Crea l'ambiente e installa le dipendenze:
   ```bash
   python -m venv .venv
   source .venv/bin/activate      # su Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Avvia `jupyter notebook notebooks/progetto_dm_aircraft.ipynb` ed esegui tutte le celle.

## Tecnologie

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter
