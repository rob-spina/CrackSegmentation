# Crack & Detachment Segmentation -- finestra unica con l'immagine incorporata

Questa consegna sostituisce le due finestre separate (OpenCV + pannello
Tkinter) di una versione precedente con **una sola finestra vera**: la
foto vive dentro un canvas incorporato nella stessa finestra del menu e
della barra strumenti, come un normale programma desktop. Non è un
riavvio da zero: la logica di segmentazione (`handle_keyboard`,
`mouse_callback`, `render_scene`, l'A*, SIFT/omografia, l'export
LabelMe...) è rimasta **esattamente quella di sempre**, invariata riga
per riga. È cambiato solo *dove* il fotogramma finale viene mostrato e
*da dove* arrivano mouse e tastiera.

## File inclusi

```
smart_segmentation.py        <- modificato (6 hook aggiunti, vedi sotto)
config.py                    <- modificato (cartella dati sorgente/app pacchettizzata)
compare_and_filter_cracks.py <- INVARIATO
crack_segmentation_gui.py    <- la finestra unica (riscritta in questa consegna)
requirements.txt             <- dipendenze, incluso Pillow (nuovo) e PyInstaller
test_gui_shell_parity.py     <- 71 test sugli hook/process_keypress/run()
test_gui_panel_wiring.py     <- 70 test su menu, mouse, tastiera, canvas scorrevole, striscia di stato
test_resolve_script_dir.py   <- 8 test sulla cartella dati (sorgente vs app pacchettizzata)
tests_support/fake_tkinter.py<- stub minimale usato solo dai test (niente display qui)
packaging/
  crack_segmentation_gui.spec       <- spec PyInstaller (funziona su entrambi gli OS)
  build_mac.sh                       <- genera CrackSegmentation.app + .dmg
  build_windows.bat                  <- genera .exe + Setup.exe (se Inno Setup è installato)
  build_linux.sh                     <- genera l'eseguibile + pacchetto .deb
  crack_segmentation_installer.iss   <- script Inno Setup per il Setup.exe
```

**149 test in totale**, tutti verdi.

## Novità 2.12.0: Salva con nome

Nel menu **File** la nuova voce **Save as (copy in another folder)** elenca i file della foto sul video: originale, binario,
segmentato, uncertain, ignore. Apre la finestra di salvataggio del sistema e scrive una copia con il nome e nella cartella
scelti; il file del programma resta al suo posto. La copia mantiene il formato del file (l'estensione si aggiunge se manca). Se
la foto ha modifiche non salvate, il programma avverte che la copia sarà quella dell'ultimo salvataggio e chiede se continuare.
Le cartelle dati (`Images`, `Binary files`, `JSON files`) sono rifiutate: lì una copia verrebbe presa per un'altra foto o maschera.

## Novità 2.11.0: aprire un file della foto nella canvas

Nel pannello **Info** (J), accanto a **⇄ Path**, il pulsante **▶ Open** mostra quel file (originale, binario, segmentato,
uncertain, ignore) al posto della foto annotata; una barra sopra la canvas dice quale file è. È solo una vista: gli strumenti
non reagiscono al mouse e le annotazioni non cambiano. Funzionano zoom (`+` / `-` / `0`), frecce, rotella e schermo intero, e
la zona inquadrata resta la stessa, così si confronta lo stesso punto in ogni file. **✕ Back to the photo** o `Esc` torna alla
foto (con un file aperto `Esc` non chiude il programma); ogni altro comando fa lo stesso e poi viene eseguito.

## Novità 2.10.0: percorso dei file nel pannello Info

Nel pannello **Info** (J) i file della foto compaiono con il percorso relativo alla cartella dati
(`Binary files/<foto>-crack_mask.png`). Accanto al quadratino il nuovo pulsante **⇄ Path** mostra il percorso assoluto di quel
file; premuto di nuovo, torna a quello relativo. Il quadratino ❐ copia il percorso così come si vede, relativo o assoluto.
I percorsi lunghi vanno a capo, così i pulsanti restano nella finestra.

Corretto: il testo scritto nella casella **Problem** del filtro di **Issues** valeva anche come comando (una `s` salvava la foto, una
`x` ne cancellava le fessure, Esc chiudeva il programma). Ora i tasti scritti lì restano nella casella; Invio o Esc la lasciano.

## Novità 2.9.0: i file della foto nel pannello Info

Il pannello **Info** (J) si apre ora con i nomi dei file della foto sul video: **Original file** (prima era *File*),
**Binary file** (`-crack_mask.png`), **Segmented file** (l'overlay `-seg`) e, solo se la foto li ha, **Uncertain file**
(`-crack_uncertain_mask.png`) e **Ignore file** (`-ignore_mask.png`). Il quadratino accanto a ognuno ne copia il nome.
Un file non ancora scritto da un salvataggio compare come *not saved yet*. La posizione nella coda (`3/10`), prima nella
riga *File*, ha ora una riga sua, **Photo**.

## Novità 2.8.0: nascondere la griglia delle regioni ignore

Nella barra sinistra, sezione **View** (e nel menu **View**), il nuovo pulsante **▨ Hide ignore grid** nasconde il velo grigio
e il tratteggio disegnati sopra le regioni ignore, così si vede la foto che c'è sotto. Il contorno magenta resta, per sapere
dove sono le regioni (un clic dentro, con lo strumento Ignore region, le cancella ancora). Un altro clic rimostra la griglia.
Vale solo a schermo: regioni, JSON e `<foto>-ignore_mask.png` non cambiano, e lo strumento in uso resta attivo.

## Novità 2.7.0: Go to image con il nome della foto

Nella finestra di **⌖ Go to image**, sotto l'elenco a 10 alla volta, c'è una casella dove si scrive o si incolla il nome di
una foto (anche un percorso intero, con o senza estensione, maiuscole e minuscole indifferenti) e accanto un menu a tendina:
**Not segmented** (la foto non ha ancora il JSON) oppure **Already segmented** (ha un JSON in `JSON files`; il menu parte
da questa voce se sei in Mode 2). **Go** (o Invio) apre la foto, in Mode 1 o in Mode 2 secondo il menu, con in coda le foto
dello stesso edificio, come **Open photo** della tabella Issues; se la foto sul video ha modifiche non salvate chiede cosa
fare. Se la casella è vuota vale ancora la scelta dall'elenco, First e Last. Se la foto non è in `Images` (spostata in un
set, cancellata, nome diverso), se non è del tipo indicato dal menu (per non aprire in Mode 1 una foto che ha già un JSON)
o se il nome corrisponde a più foto, la finestra spiega il perché e resta aperta. Da terminale, scrivere il nome al posto
del numero; segue la domanda se è già segmentata. Anche il nome di un file scritto dal programma in `Binary files`
(`<foto>-seg.jpg`, l'overlay, o `<foto>-crack_mask.png`, la maschera) apre la foto da cui deriva.

Nel pannello **Info** (J) un piccolo quadrato ❐ accanto a ogni campo (File, Tool, Zoom, ...) copia il valore negli
appunti e per un attimo diventa ✓. Per *File* si copia solo il nome della foto (`23/23 (a__BLDG014.jpg)` diventa
`a__BLDG014.jpg`).

## Novità 2.6.0: filtro nella tabella Issues

Nella tabella **Issues** c'è un nuovo pulsante **▾ Filter** (barra sotto il titolo): apre una barra per vedere solo alcune
righe, per **categoria**, **gruppo** (il tag `__BLDGnnn` della foto; le foto senza tag stanno sotto *(nessun gruppo)*),
**problema** (un pezzo di testo, cercato nel problema in inglese e in italiano), **modalità**, **destinazione** e **stato**.
I filtri si sommano; ogni casella offre *All* (Tutti) e i valori presenti nell'elenco. Il pulsante mostra quanti filtri sono
attivi (**▾ Filter (2)**) anche a barra chiusa, la riga sotto la tabella dice quante righe si vedono e **Clear filter**
(Azzera filtro) mostra di nuovo tutto. Funziona insieme a Hide done, ai segni (Done, In progress, To do), a Delete rows e a
Open photo, e con la bandiera italiana. I conteggi in alto restano quelli di tutto l'elenco e il file
`segmentation_issues.csv` non cambia.

Con il **tasto destro** sulla tabella c'è anche **Copia problema**: copia il testo completo del problema (non quello
andato a capo) delle righe selezionate, nella lingua mostrata, una per riga.

Nello strumento **Ignore region** (tasto **I**) un clic sul **contorno** di una regione già salvata, lontano da un angolo,
aggiunge un punto lì e lo si trascina subito: così qualsiasi regione può prendere la forma e l'estensione volute. Su un
rettangolo o un quadrato, i cui lati si spostano già con un clic normale, il punto si aggiunge con **Maiuscolo + clic**.
**U** annulla insieme l'aggiunta del punto e lo spostamento; un clic dentro la regione, lontano dal contorno, la cancella ancora.

## Novità 2.5.1: correzione

Nella tabella Issues il pulsante Open photo era tagliato. Ora l'intestazione contiene solo titolo, bandierine e Close;
il conteggio sta su una riga sottile e tutte le azioni sono pulsanti piccoli nella barra sotto, con **▶ Open photo** per
primo e nomi più corti (✓ Done, ◐ In progress, ↺ To do, Hide done, 🗑 Delete rows).

Con la bandiera italiana anche le note sono in italiano: nella finestra al salvataggio c'è una seconda casella,
facoltativa, **Nota in italiano** (nuova colonna `problem_it` del file); senza, si traduce la parte standard e la nota
resta come è stata scritta. Con il **tasto destro** sulla tabella si copiano le righe selezionate (separate da
tabulazioni, da incollare con Ctrl/Cmd+V in una mail, un documento o un foglio di calcolo, anche con i nomi delle
colonne) o i nomi delle immagini; Ctrl/Cmd+C copia le righe selezionate. I problemi lunghi non si tagliano più: vanno su due o tre righe dentro la
loro riga della tabella, la colonna problema prende tutto lo spazio libero, la tabella scorre anche di lato e il testo completo della riga selezionata
compare su più righe nel riquadro sotto la tabella.

## Novità 2.5.0: righe completate, in corso e Open photo

Nella tabella **Issues** le righe già corrette si possono segnare: selezionale e premi **✓ Done** (o fai doppio
clic su una riga). Diventano verdi con un ✓ nella nuova colonna `status` del file (`done`); **◐ In progress** (o
Maiuscolo + doppio clic) la colora di arancione (`in progress`) mentre stai correggendo quella foto; **↺ To do**
toglie qualsiasi segno e **Hide done** mostra solo ciò che resta da fare. In alto il conteggio indica quanti problemi sono fatti. Il
segno resta anche se la foto viene risalvata con la stessa categoria.

Il pulsante **▶ Open photo**, primo pulsante della barra sotto il titolo, la chiude e apre subito la foto della riga selezionata, con in
coda le altre foto dello stesso edificio (ognuna nella modalità che le serve, come Filter by building > All).

## Novità 2.4.0: Issue log

Nuovo pulsante **Issue log** nella barra sinistra (sezione Dataset). Quando è attivo (pulsante premuto), ogni
salvataggio in Mode 1 o Mode 2 apre una finestra con le criticità della segmentazione da spuntare (testi in inglese): A
masonry joints traced as cracks (fughe), B edges, corners, cornices, roads or streaks traced (bordi, cornici, strade),
C rubble or collapse (macerie, crollo), D crazing (cavillatura), E real cracks not traced, F cracks traced badly, X
other (testo libero), più una nota (zona, cosa
è stato fatto). Le righe vanno in `segmentation_issues.csv` nella cartella dei dati, una per foto e categoria, con i
campi `N, image, category, problem, mode, destination, status, problem_it`. Nella stessa finestra si sceglie il set di
destinazione (Training, Validation, Test set o *Not decided yet* = `none`): viene solo annotato, la foto non viene
spostata; è proposto il set già scelto per la foto, altrimenti quello che contiene già foto dello stesso edificio. Risalvando la foto le sue categorie sono già spuntate e le sue
righe vengono sostituite; senza spunte la foto esce dall'elenco; *Skip* lascia l'elenco com'è.

Il pulsante **Issues** nella barra in alto, accanto a Manual (o il menu **Issues > Show segmentation issues**), mostra la
tabella al posto dell'immagine, tra le due sidebar;
le righe selezionate si possono cancellare.

Anche il **manuale** (pulsante Manual) ora compare al posto della foto, tra le due sidebar, invece di coprire tutta la finestra.
Il pulsante **Info** (J) mostra i dati della foto (file, strumento, zoom, lunghezza fessure, area distacchi, edificio,
elementi e la tabella con affidabilità, confidenza e viste di ogni fessura, le incerte in rosso) su un pannello bianco
**Photo info** nello stesso spazio, invece del riquadro scuro trasparente sopra la foto. Il Crack report resta sulla foto.

In cima al manuale e alla tabella Issues ci sono due bandierine (inglese e italiana): cliccandole entrambi passano alla
lingua scelta (l'inglese resta il predefinito: chiudendoli in italiano, si riaprono in inglese). Il manuale esiste ora anche in italiano (`Crack_Segmentation_User_Manual_IT.pdf`); nella tabella in italiano
cambiano i nomi delle colonne, i testi standard dei problemi e `none` (nessuna), mentre il file resta in inglese.

## Novità 2.3.1: correzione

La finestra "This photo has changes not saved yet" non compare più per una foto appena salvata: l'app confronta fessure,
distacchi e ignore region sullo schermo con l'ultimo salvataggio (prima guardava solo la cronologia di Undo, che il
salvataggio non svuota). Vale per Filter by building e per Test / Validation / Training set. Filter by building ha ora
una domanda sua ("Save them before loading another building?"): il filtro non sposta mai la foto.

## Novità 2.3.0: Filter by building

Nuovo pulsante **Filter by building** nella barra sinistra (sezione Dataset) e nel menu Tools: carica solo le foto di un
gruppo di edificio (il tag `__BLDGnnn` nel nome della foto). Si apre una finestra con un menu a tendina dei gruppi
presenti in `Images`, ciascuno con il numero di foto annotate e da annotare, e tre opzioni:

1. **Foto già annotate**: si aprono come in Mode 2, con il loro JSON;
2. **Foto da annotare**: Mode 1;
3. **Tutte** (predefinita): ogni foto si apre nella modalità che le serve (Mode 2 se ha già un JSON, Mode 1
   altrimenti) e una foto annotata in Mode 1 resta nella coda, così si può scorrere tutto l'edificio avanti e indietro.

Finché il filtro è attivo la barra di stato mostra `BUILDING BLDGnnn`; Switch Mode, Validation e gli altri comandi che
ricostruiscono la coda lo disattivano. Le foto senza tag, o già spostate in Training / Validation / Test set, non
compaiono.

## Novità 2.2.0: Active learning e Leonardo accesi

I due pulsanti erano già nel codice della 2.1.0 ma spenti; dalla 2.2.0 compaiono nella barra sinistra (sezione Dataset) e nel menu Tools. Group similar photos e Auto ignore restano spenti (`CRACKSEG_ALL_FEATURES=1` li accende).


- **🔁 Active learning (next round)** (barra sinistra, sezione Dataset, e menu Tools; codice 153): a ogni
  giro il modello più recente sceglie le foto da etichettare.
  1. Prende il `best_lora.pth` più recente in `SAM model/rounds/round_NN/` e lo imposta come modello
     SAM (senza round usa il modello attuale, SAM + CrackSeg9K + Facade390 = round 0).
  2. Per ogni foto di `Images` non ancora etichettata usa la mappa di crepa di quel modello, calcolata su
     Leonardo; se mancano chiede se calcolarle qui (lento: 1,5-4 min per foto 4K), se ordinare solo le
     foto che ce l'hanno, o se fermarsi.
  3. Ordina le foto per incertezza (quota di pixel con 0,3 <= p <= 0,7) e carica le
     `ACTIVE_LEARNING_BATCH` (50) più incerte in Modo 1 con **SAM click to accept** già attivo.
     La classifica è in `SAM model/rounds/ranking_<tag>.csv`.
  4. Se il Test set ha etichette e mappe, calcola IoU e F1 del modello, li aggiunge a
     `SAM model/rounds/history.csv` e li confronta con il round precedente.
- **Su Leonardo**, dopo aver etichettato e fatto Auto split, un round è un solo comando:
  `ROUND=1 PREV=<best_lora.pth precedente> sbatch docs/sam_model/active_learning_round_leonardo.sbatch`.
  Esporta Training + Validation set (`active_learning_prep.py`), riaddestra partendo da `PREV`, mette
  il nuovo `best_lora.pth` in `SAM model/rounds/round_NN/` e calcola le mappe delle foto da etichettare
  e del Test set. Poi si riportano sul Mac le cartelle `rounds/round_NN` e `probability maps` (rsync)
  e si preme il pulsante. Le **crepe incerte** vengono esportate come banda grigia (128) nella
  maschera e `train.py --ignore-uncertain` le esclude dalla loss e dall'IoU: un dubbio non viene
  insegnato né come crepa né come sfondo (anche il punteggio sul Test set le ignora). Servono i
  `train.py`, `dataset.py`, `losses.py` aggiornati di cracksam_lora (che ora leggono anche le foto
  ruotate dall'EXIF come le disegna il programma).
- **🖥 Leonardo (train the next round)** (barra sinistra, sezione Dataset, e menu Tools; codice 154):
  fa tutto questo dal programma. Una finestra mostra i campi (username, e-mail per `step ssh login`,
  host di login e di copia, cartella dati locale di origine e remota di destinazione, cartelle
  remote di CrackSegmentation e cracksam_lora, round, pesi di partenza `PREV`, epoche) e quattro
  pulsanti: **Connect** (se il certificato SSH manca o è scaduto lancia `step ssh login` e si apre il
  browser per il login CINECA a due fattori; vale 12 ore), **Send data + start round** (rsync delle
  cartelle del dataset, ripreso se il nodo di login interrompe la copia; `git pull` e `sbatch` dello
  script del round; il numero del job viene ricordato), **Job status**, **Fetch results** (riporta
  `rounds` e `probability maps`; poi Active learning). Con la casella spuntata i campi restano in
  `~/.crack_segmentation/leonardo.json` sul computer, fuori dalla cartella dei dati; nessuna password
  viene chiesta o salvata. Servono `step` (`brew install step`), `ssh` e `rsync`.

## Novità 2.1.0: Delete image

- **🗑 Delete image** (barra sinistra, sezione Dataset, e menu File; codice 149): toglie dal dataset una
  foto non adatta (sfocata, senza edificio, doppia...). Dopo la conferma la foto, il suo JSON e le sue
  maschere/overlay vengono **spostati** in `Deleted images` (stesse sottocartelle), mai cancellati: per
  recuperarla basta rimetterli al loro posto. Il segno To be reviewed viene tolto e si apre la foto
  successiva.

## Novità 2.1.0: To be reviewed

- **🚩 To be reviewed** (barra sinistra, sezione Dataset, e menu Tools; codice 140): segna la foto
  sullo schermo come dubbia (una crepa tracciata in modo incerto, un dubbio sull'intera foto), con una
  nota facoltativa; premuto di nuovo toglie il segno. Finché la foto è segnata la barra di stato mostra
  `TO BE REVIEWED` e il pulsante resta premuto.
- La foto **non viene rinominata** (JSON, maschere binarie, tag `__BLDGxxx` e cache delle mappe SAM la
  trovano per nome): i segni stanno in `to_be_reviewed.json` nella cartella dei dati e nei `"flags"` del
  JSON LabelMe della foto (`"to_be_reviewed": true`, `"review_note"`), così viaggiano con il dataset.
  Una foto segnata solo nel JSON (copiata da un altro computer) viene aggiunta all'indice.
- **Modo 2** (all'avvio e con **Switch Mode**): se alcune foto segmentate sono segnate e altre no, una
  finestra chiede se caricare solo quelle da revisionare, solo le altre, o tutte. La scelta vale anche per
  i ricaricamenti della stessa sessione (per esempio dopo Validation). Con solo le foto da revisionare
  (o se tutte le foto segmentate sono segnate, e allora non chiede nulla) il Modo 2 parte dalla
  **prima** di esse, non dall'ultima salvata.
- **Validation** e **Auto split** non spostano mai una foto segnata: resta in `Images` finché il segno
  non viene tolto (Auto split la mette poi nel set del suo gruppo di edificio, senza dividere il gruppo);
  i riepiloghi dicono quante foto segnate sono rimaste. **Training / Test / Validation set** chiedono
  conferma prima di spostare una foto segnata (che resta segnata).

## Novità 2.0.0: SAM auto-segment

- **SAM auto-segment** (barra destra, nuova sezione **AI**; anche nel menu Tools, codice 136):
  il modello SAM fine-tunato (non-promptable) segmenta la foto a schermo, a tile sovrapposti come
  in `cv_domain_adapt.py`, e la sua maschera diventa **cricche vere dell'app**: ogni blob viene
  ridotto alla linea centrale (prima la linea principale, poi i rami) e la forma esatta di SAM
  resta come larghezza della cricca (tratto `width_segments` con `fill`), quindi la maschera
  binaria esportata è quella del modello, non una linea dilatata. Subito dopo vengono scritti il
  **JSON** (`JSON files`) e le **maschere binarie** (`Binary files`), come con [S].
  - Nel JSON le cricche hanno `"source": "sam"` e `sam_mean_prob`; restano modificabili (Cut,
    Join, Link, Eraser, Edit extremes, Cmd+C / Cmd+U ...).
  - Probabilità media sotto `SAM_UNCERTAIN_MEAN_PROB` (0.6) = cricca **incerta** (rossa).
  - Le cricche dell'operatore e le ignore region non vengono toccate: SAM non aggiunge cricche
    dove ce n'è già una (margine `SAM_EXISTING_MARGIN_PX`).
  - Premuto di nuovo sostituisce le cricche SAM precedenti (con conferma); un solo [U] annulla
    l'intera esecuzione; [Esc] durante l'esecuzione la annulla (un secondo [Esc] chiude l'app).
- **👆 SAM click to accept** (barra destra, sezione AI, e menu Tools; codice 138;
  `sam_accept.py`): SAM semi-automatico, foto dopo foto. **Si salva solo ciò che clicchi.**
  All'apertura (dalla 2.1.0) tutte le crepe che il modello vede sono colorate secondo quanto il
  modello è sicuro (probabilità media della regione):
  - **arancione**: sicuro (>= `SAM_ACCEPT_AUTO_MIN_MEAN`, 0,65);
  - **giallo scuro**: >= `SAM_ACCEPT_DARK_MIN_MEAN` (0,45);
  - **giallo chiaro**: sotto, il modello è poco sicuro.

  La crepa sotto il mouse ha un **contorno azzurro**: è esattamente ciò che un clic prende. Un clic la
  accetta (`"source": "sam_click"`, mai incerta). Premendo e trascinando si apre una **finestra
  azzurra** (da 10×10 a 12000×12000 px): al rilascio vengono accettate solo le parti delle crepe colorate
  dentro la finestra, dei colori visibili (un [U] le toglie). Con la modalità attiva queste lettere della
  tastiera diventano comandi della modalità (anche nel menu Tools; i pulsanti della barra con la
  stessa lettera mantengono il loro significato):
  - **H** nasconde / rimostra tutti i colori; **G** solo i gialli; **A** solo gli arancioni;
  - **L** scarta in un colpo tutte le crepe giallo chiaro, **D** tutte quelle giallo scuro: escono
    dallo schermo e non vengono più proposte su questa foto (non c'è nulla da cancellare nel JSON,
    perché non erano salvate). Spegnere e riaccendere la modalità le rimostra;
  - **accetta tutto** (pulsanti sotto SAM click to accept, bloccati con la modalità spenta): **1**
    (o **Ctrl/Cmd+clic** sul pulsante) tutte le arancioni, **2** tutte le giallo scuro, **3** tutte le
    giallo chiaro, **4** tutte insieme (un [U] le toglie);
  - **🎛 Threshold dial** (**[** / **]**): una ruota come quella dei colori per la soglia della mappa
    (`SAM_ACCEPT_LOW_THRESHOLD`, 0,25; da 0,02 a 0,90 a passi di 0,02). Girandola in senso antiorario
    la soglia scende: compaiono più crepe e più lunghe (meno falsi negativi; i falsi positivi basta
    non cliccarli); in senso orario sale (meno falsi positivi). La mappa viene ritagliata subito e la
    finestra mostra quante crepe arancioni / giallo scuro / giallo chiaro ci sono e quanta parte della
    foto è colorata. Le crepe già accettate non cambiano mai, quelle scartate restano scartate; la
    soglia resta quella scelta anche sulle foto successive. Anche la rotella del mouse e i pulsanti −/+.
    Nella stessa finestra **Max crack width** (`SAM_ACCEPT_MAX_WIDTH_PX`, 40 px della foto; −/+ a passi
    di 5, 0 = nessun limite): le parti della mappa più larghe (mancanza di intonaco, spazi tra le
    pietre, una lesione aperta) vengono mostrate come la loro **linea centrale arancione larga 5 px**
    (`SAM_WIDE_CENTERLINE_PX`), solo per vederla: un clic o una finestra su di essa accettano **tutta la
    zona sotto, con la sua larghezza reale** (il PNG per l'addestramento deve mostrare la lesione com'è;
    `SAM_WIDE_ACCEPT_FULL = False` salva invece solo la linea); con
    il pulsante "Wider parts" si possono invece nascondere. **limit ON/OFF** (o **0** nella modalità)
    toglie e rimette il limite senza perderne il valore. Nella stessa finestra le soglie di
    **arancione** e **giallo scuro** (−/+ a passi di 0,05). Una crepa sottile che tocca una parte larga
    conserva la sua parte sottile.
  - **🔄 Recompute crack map here**: ricalcola la mappa della foto sullo schermo con il modello su questo
    computer (1,5-4 min per una foto 4K) e sostituisce quella salvata, per esempio una mappa di
    Leonardo che non convince; SAM click to accept si riapre sulla nuova mappa.
  - **✂ Exclude crack** (**X**): finché è attivo, un clic su una crepa (anche già accettata) la toglie e
    riscrive subito JSON e maschere PNG; un clic su una crepa colorata non accettata la scarta.
    Premendo e trascinando si apre invece una **finestra rossa** (da 10×10 a 12000×12000 px sullo schermo,
    `SAM_WINDOW_MIN_BOX_PX` / `SAM_WINDOW_MAX_BOX_PX`): al rilascio tutto ciò che c'è dentro sparisce,
    per ogni colore. Le crepe accettate vengono tagliate come con la gomma (i pezzi fuori restano;
    JSON e PNG riscritti subito; [U] le rimette), le crepe colorate vengono cancellate dentro la finestra. Il
    contorno sotto il mouse diventa rosso; X o il pulsante tornano ad accettare.

  Con i numeri visibili ([Spazio]) un clic sul numero di una crepa la cancella. Le crepe accettate o
  cancellate si salvano con la foto (Invio / S), quando si spegne la modalità o si passa a un'altra
  foto (`SAM_ACCEPT_SAVE_EACH_CHANGE = True` per salvare dopo ogni clic); [U] annulla; le cricche dell'operatore e
  le ignore region non vengono toccate; una regione oltre il 5% della foto viene rifiutata. Una foto
  che ha ancora crepe aggiunte in automatico dalla 2.0.0 (`"source": "sam"`, mai cliccate) chiede
  una volta se toglierle da JSON e maschere. La modalità resta attiva da una foto all'altra (Invio /
  Q / Go to image; `SAM_ACCEPT_STAY_ON`) finché non si ripreme il pulsante; un altro strumento la
  mette in pausa su questa foto. Le crepe già tracciate non vengono ricolorate.
- **Cache delle mappe**: le mappe di probabilità sono salvate in
  `SAM model/probability maps/<modello>/<foto>.png` (cartella per hash dei pesi LoRA, quindi
  le stesse sul Mac e sul Leonardo) e riusate da entrambi i pulsanti. `sam_batch.py
  --prob-only` calcola solo le mappe per una cartella e ordina le foto per incertezza del
  modello (active learning: annotare prima le più incerte).
- **Download automatico del modello**: al primo clic, dopo una conferma, l'app scarica in
  `SAM model` (cartella dati) i pesi SAM ViT-H di Meta (circa 2,4 GB) e i pesi delle crepe
  `cracksam_vit_h_lora_r4.pth` (circa 19 MB, dalle Release del repository GitHub), con
  avanzamento nella barra di stato; [Esc] interrompe e il clic successivo riprende da dove si era
  fermato (HTTP Range). Dimensione e SHA-256 vengono verificati; un file corrotto viene rimosso.
  Il codice del modello (`model.py`, `sam_lora.py`, `tiling.py`) è incluso in `cracksam/`. Senza
  Python proprio (app installata) l'app chiede una sola volta il Python con PyTorch.
  `sam_weights.py`, nessuna libreria esterna (solo `certifi` per i certificati nell'app macOS).
  Scheda del modello: `docs/sam_model/MODEL_CARD.md`.
- **SAM model settings** (Ctrl/Cmd+clic sul pulsante, o menu Tools, codice 137): per il modello
  SAM + LoRA del progetto cracksam_lora (`~/echo-twin`): `best_lora.pth`, i pesi SAM di base
  (`sam_vit_h_4b8939.pth` ...), tipo di modello (vit_b/l/h, dedotto dal nome del file), rango
  LoRA del training, la cartella con `model.py` / `sam_lora.py` / `tiling.py` e il Python con
  PyTorch e segment-anything. L'inferenza è la stessa di `infer.py` (tile nativi di `tiling.py`,
  `forward_batch()` di `model.py`, stesso blending). In alternativa un checkpoint unico con
  l'interfaccia di `cv_domain_adapt.py`. Chiesti la prima volta e salvati in `sam_model.json`
  nella cartella dati. `SAM_TILE_PX` (512) deve coincidere con `--tile-size` del training.
- **PyTorch non entra nell'app**: `sam_infer.py` gira in un processo separato con il Python
  scelto (es. il venv del training), che stampa l'avanzamento nella barra di stato. Così l'app
  installata non deve includere torch e il modello non condivide il processo con la finestra Tk
  (stessa lezione del crash macOS cv2/Tk). Lo spec PyInstaller include `sam_infer.py` e
  `cv_domain_adapt.py` come file dati.
- `test_v200_sam.py` e `test_v200_sam_download.py`: 57 test nuovi (due richiedono torch e vengono saltati senza).

## Novità 1.5.0: XML reference, Merge crack branches

- **🟨 XML reference** (barra sinistra, sezione View, e menu View; codice 133;
  `xml_reference.py`): disegna sulla foto le regioni di danno di
  `XML files/<foto>.xml` (riquadri e poligoni in stile Pascal VOC) come guida al
  tracciamento: crepe in giallo, altre classi in ciano, con l'etichetta. Solo a schermo:
  mai nel JSON, nelle maschere o nelle immagini esportate. Accetta anche una cartella
  `XML files ` con uno spazio finale. `test_v150_xml_reference.py`.
- **🌿 Merge crack branches** (barra destra, sezione Edit cracks, e menu Tools; codici
  134/135; `crack_branch_merge.py`): il primo clic su una crepa (linea o numero) sceglie
  la crepa **principale**, ogni clic successivo aggiunge una crepa come sua
  **diramazione**. Se la diramazione si ferma prima della principale (o di un'altra sua
  diramazione) viene collegata, lungo il bordo reale o con un tratto dritto come fa Link,
  fino a `BRANCH_MERGE_MAX_GAP_PX` (60 px in `config.py`); più lontana viene rifiutata.
  Una crepa che è già principale di altre diramazioni le porta con sé. Le crepe restano
  linee separate (Cut, Join, Edit extremes ... funzionano come prima) ma formano un solo
  oggetto: nel JSON hanno lo stesso `group_id`, con flag `branch_main` sulla principale e
  `branch` sulle diramazioni, e i marker diventano N, N.1, N.2 ... JSON e maschere sono
  scritti dopo ogni diramazione; `U` annulla l'ultima senza uscire. Si esce con
  **Maiusc+clic** sul pulsante o **Maiusc+C** (anche voce del menu Tools); un altro
  comando chiude la modalità. Un clic semplice sul pulsante a modalità attiva ricorda solo
  come uscire. `test_v150_merge_branch.py`: 20 test nuovi.

## Novità 1.4.2: manuale PDF nell'app installata

- **Manuale nell'app installata**: le versioni recenti di PyMuPDF, all'import, leggono
  file di dati propri (`pymupdf/layout/resources/...`) che PyInstaller non copiava
  nell'app, quindi il manuale falliva con `FileNotFoundError`. Lo spec ora include
  tutti i file di dati di PyMuPDF (`collect_data_files("pymupdf")`), e un errore
  all'avvio di PyMuPDF viene mostrato nel pannello. `test_v140_manual.py`: 2 test nuovi.

## Novità 1.4.1: manuale PDF

- **Manuale ([?] / Manual)**: se il disegno delle pagine falliva dopo l'apertura del PDF,
  restava un pannello grigio vuoto e premendo di nuovo Manual la foto non tornava più.
  Ora nel pannello compare il messaggio d'errore, la seconda pressione riporta sempre
  alla foto e l'errore non viene ritentato a ogni pressione; le pagine con righe
  allineate (stride di PyMuPDF) vengono lette correttamente. `test_v140_manual.py`:
  4 test nuovi.

## Novità 1.4.0: Edit extremes, marker nascosti con un clic, overlay per classe

- **↦ Edit extremes** (barra destra, sezione Edit cracks, e menu Tools; tasto **4**, codice
  132; `crack_extremes.py`): premuto una volta, i numeri delle crepe scompaiono e ogni
  estremo diventa un pallino rosso grande. Clic (o pressione e trascinamento) su un
  pallino: gli altri scompaiono, compare una linea arancione verso il cursore; clic sul
  punto da raggiungere e la crepa si allunga seguendo il bordo della fessura (A*, come un
  tracciamento normale), oppure clic sulla crepa stessa per accorciarla. Ricliccando lo
  stesso pallino lo si rilascia e ricompaiono tutti. I tratti Width-edit restano agganciati
  ai punti giusti. I clic lontano dai pallini tracciano nuove crepe (senza cancellazione
  dal marker); Cmd/Ctrl+C e Cmd/Ctrl+U non chiudono la modalità; con Zoom window attivo
  la pressione su un pallino va a Edit extremes, il trascinamento altrove continua a fare
  lo zoom. [U] annulla ogni modifica. Premuto di nuovo (pulsante o 4), o scegliendo un
  altro comando, i numeri ricompaiono e JSON e maschere vengono scritti; la navigazione
  senza salvataggio chiude la modalità senza scrivere.
- **Clic sulla linea di una crepa** (Crack tool, nessun tracciamento in corso;
  `crack_class_view.py`): nasconde l'intero marker della crepa (quadrato giallo con il
  numero e pallino finale); un secondo clic sulla crepa lo fa ricomparire. Un marker
  nascosto non può cancellare la crepa. Shift+clic o Cmd/Ctrl+clic sulla linea iniziano
  invece un tracciamento. Solo a schermo, non salvato nel JSON.
- **🟥 Hide uncertain overlay / 🟦 Hide normal overlay** (barra sinistra, sezione View, e
  menu View; codici 130 e 131; `crack_class_view.py`): nascondono solo il riempimento
  rosso delle crepe uncertain o solo quello blu delle normali; [N] continua a nasconderli
  entrambi. Marker, numeri e file esportati non cambiano.
- `test_v140_features.py`: 53 test nuovi.

## Novità 1.3.0: Ctrl+C / Ctrl+U, Crack labels, Warn uncertain, Ctrl+clic

- **💬 Crack labels** (barra destra, sezione Inspect cracks, e menu Tools; codice 11;
  `crack_labels.py`): premuto una volta, quando il cursore si ferma sul numero di una
  crepa o lungo la sua linea compare una finestra temporanea accanto alla crepa con
  lunghezza, larghezza (media e massima della banda esportata nella maschera),
  affidabilità, confidenza, multi-view, stato (normale / uncertain), eventuale
  traccia dentro una ignore region (IGNORED o percentuale), valori sotto soglia e
  giudizio complessivo: gli stessi dati del pannello [J]. Allontanando il cursore la
  finestra scompare. Premuto di nuovo, le etichette si disattivano.
- **Niente più crepe incerte automatiche**: la regola `CRACK_UNCERTAIN_*` non marca
  più da sola le crepe come incerte (`CRACK_UNCERTAIN_AUTO = False` in `config.py`;
  `True` ripristina il comportamento precedente). Una crepa è incerta solo se lo
  decide l'operatore (Uncertain crack o Warn uncertain).
- **Ctrl+clic** (Cmd+clic su macOS) con il Crack tool: inizia una traccia vicino al
  marker di inizio/fine di una crepa **senza cancellarla** (il clic semplice la
  cancella ancora).
- **⚠ Warn uncertain** (barra destra, sezione Tools, e menu Tools; codice 12;
  `warn_uncertain.py`): premuto prima di tracciare, al termine di ogni traccia
  controlla affidabilità e confidenza della nuova crepa; se è sotto
  `WARN_UNCERTAIN_RELIABILITY_PCT` (50%) o `WARN_UNCERTAIN_CONFIDENCE` (0.65) compare
  una finestra che propone di salvarla come uncertain: Sì = incerta (rossa, JSON e
  maschere aggiornati subito), No = resta normale. Sopra i limiti non compare nulla.
- **Scritte delle modalità nella barra di stato**: le indicazioni delle funzioni attive
  (WARN UNCERTAIN, CRACK LABELS, UNCERTAIN MODE, ERASER, FILTER, HWAV, ZOOM WINDOW,
  CRACK REPORT, ROUTE, BUILDING PORTION) non sono più scritte sulla foto ma nel
  riquadro giallo a destra della barra di stato bianca in basso; scompaiono quando la
  funzione viene disattivata. Nella sola finestra OpenCV (senza GUI) restano sulla foto.
- **Ctrl+C / Ctrl+U** (Cmd+C / Cmd+U su macOS; `crack_relabel.py`, codici 128 e 129):
  cambiano la classe di una crepa **già tracciata**. Ctrl+C (oppure Ctrl/Cmd+clic sul
  pulsante **Crack tool** della barra destra, o menu Tools), poi clic sulla crepa blu
  (sulla linea o sul numeretto): diventa **uncertain** (rossa). Ctrl+U (oppure
  Ctrl/Cmd+clic su **Uncertain crack**, o menu Tools), poi clic su una crepa rossa:
  torna **normale** (blu). Una crepa per volta: dopo il clic sulla crepa tutto torna
  come prima (per esempio la crepa si cancella di nuovo cliccando il suo marker); un
  clic lontano dalle crepe lascia la modalità in attesa (riga MAKE UNCERTAIN / MAKE
  NORMAL nel riquadro giallo della barra di stato), la stessa combinazione la annulla, e
  così qualsiasi altro comando (Cut, Join, uno strumento...); l'altra passa al cambio
  opposto. Dopo il cambio JSON e maschere (compresa `-crack_uncertain_mask.png`) vengono
  aggiornati subito; [U] annulla. I codici 128/129 non corrispondono a nessun tasto
  (nemmeno lettere accentate). Le altre combinazioni Ctrl+lettera non lanciano più
  per sbaglio comandi della barra (Ctrl+N dava 14 = HWAV, Ctrl+S 19 = filtro...).
- **Crepe vicine a uno spigolo** (`guided_trace.py`): con i punti Shift+clic, una crepa
  debole a pochi pixel da uno spigolo o da una linea d'ombra forte (per esempio sotto
  un cornicione) ora viene seguita, invece di far saltare il percorso sullo spigolo.
  Prima la forza di ogni linea era misurata rispetto alla linea più forte del
  corridoio, quindi accanto allo spigolo la crepa sembrava debole; ora ogni linea
  conta quanto le vicine (normalizzazione locale, `TRACE_GUIDE_LOCAL_PX`,
  `TRACE_GUIDE_LINE_FLOOR`, `TRACE_GUIDE_TEXTURE_FACTOR` in `config.py`) e sono i
  punti cliccati a scegliere la linea. Anche l'aggancio del clic va sulla linea più
  **vicina**, non più su quella più forte. `test_v130_edge_trace.py`: 4 test nuovi.
- `test_v130_features.py`: 27 test nuovi; `test_v130_relabel.py`: 22 test nuovi.

## Novità 1.2.0: crack interrotte e barre laterali richiudibili

- **Crack interrotta** (strumento Crack; `interrupted_trace.py`): quando si clicca
  l'ultimo punto, il percorso viene confrontato con la foto (maschera binaria delle
  crepe e, per le crepe larghe, scurezza rispetto al muro intorno). Se attraversa un
  tratto senza crepa lungo almeno `CRACK_GAP_MIN_PX` (10 px), compare il messaggio
  arancione **INTERRUPTED CRACK** e la traccia viene registrata come **crepe
  separate**, una per ogni tratto continuo, senza il tratto vuoto. **Save** [S] le
  scrive come shape separate nel JSON, con il vuoto nero nelle maschere PNG (in
  modalità Uncertain vengono scritte subito, come ogni traccia incerta); un solo [U]
  annulla l'intera traccia. I tratti senza crepa agli estremi non contano; puntini
  isolati dentro il vuoto (texture dell'intonaco) non lo spezzano. Disattivabile con
  `SPLIT_INTERRUPTED_CRACKS = False` in `config.py`.
- **Barre laterali richiudibili**: in cima a ciascuna barra c'è un'icona piatta
  "finestra con pannello laterale" (dal lato della foto; grigia, evidenziata al
  passaggio del mouse, pannello pieno se la barra è aperta, vuoto con una freccia
  se è chiusa). Cliccando quello di sinistra la barra sinistra
  scompare e la foto si estende a sinistra; quello di destra, idem a destra; cliccati
  entrambi, la foto prende tutto lo spazio (ingrandita finché sta in altezza, al
  massimo 2×). Della barra chiusa resta una striscia sottile con l'icona, per
  riaprirla. I clic sulla foto restano sul pixel esatto a qualsiasi scala.
- `test_v120_features.py`: 26 test nuovi.

## Novità 1.1.0: Uncertain crack

- **🔴 Uncertain crack** (barra destra, sezione Tools, e menu Tools; codice 7;
  `uncertain_trace.py`): premuto **prima** di tracciare, ogni crepa tracciata
  mentre è attivo viene salvata come incerta dall'operatore (`uncertain_manual`),
  indipendentemente da affidabilità e confidenza, ed è disegnata in **rosso**
  (anche la traccia in corso è rossa e l'HUD mostra `UNCERTAIN MODE`). Al termine
  di ogni tracciamento vengono aggiornati subito JSON (label `crack_incerta`,
  flags `uncertain` e `uncertain_manual`) e maschere binarie, compresa
  `-crack_uncertain_mask.png`. Premendolo di nuovo si torna alla modalità normale.
  Il segno resta dopo la riapertura della foto, Cut, Join e Link; **Remove
  uncertain** elimina anche queste crepe. Il codice 7 è stato scelto perché 32,
  il successivo dopo 31, è la barra spaziatrice.
- Barra strumenti con etichette corte (◀ Prev, ▶ Next, ⌖ Go to, 💾 Save,
  💾 Save+next, 📥 W, 🔗 L, ↶ Undo, ↷ Redo, 🗑 Clear, ℹ Info, ❓ Manual) e pulsanti
  larghi quanto il testo, così Manual resta nel riquadro; nomi completi e tasti
  restano nei menu. Previous/Next sono riconosciuti dal codice (5/4), non più
  dall'etichetta.
- Ignore region: nuova icona 🚫 nella barra destra e nel menu Tools.

## Novità 1.0.9: Go to image, Reset pipeline training, Dataset browser

- **⌖ Go to image** (barra strumenti e menu File, codice 29; `go_to_image.py`):
  finestra con **First** / **Last**, un menu a tendina con 10 immagini alla volta
  (scegliendo la 10ª compaiono le 10 successive, scegliendo la 1ª di una pagina le
  10 precedenti) e i pulsanti ◀ 10 / 10 ▶. Funziona in Modo 1 e Modo 2, senza
  salvare (come Previous / Next Image).
- **↺ Reset pipeline training** (barra sinistra, menu File, codice 30;
  `pipeline_reset.py`): riporta tutti i file di Training / Validation / Test set in
  `Images`, `JSON files` e `Binary files`; cancella `folds.csv` e `folds/`; non
  sovrascrive mai (i doppioni restano nel set e vengono elencati); rimuove le
  cartelle dei set rimaste vuote e ricarica la coda.
- **📂 Dataset browser** (barra sinistra, menu File, codice 31;
  `dataset_browser.py` + `DatasetBrowserPanel`): pannello bianco a tutta finestra
  come il manuale, con barra di scorrimento verticale; elenca le foto dei tre set
  con il numero del gruppo edificio e sposta le foto selezionate in un altro set
  (con **Whole building** si sposta l'intero edificio). Il Training set tiene
  foto + JSON + maschere, Validation e Test set solo la foto.
- **Auto split** (codice 28), già nel ramo dopo la 1.0.8, esce con la 1.0.9.

## Novità 1.0.8: due barre laterali

I pulsanti sono divisi tra due barre laterali, una per lato della tela,
raggruppati per funzione con un titoletto per gruppo (`_RIGHT_SIDEBAR_SECTIONS` e
`_LEFT_SIDEBAR_SECTIONS` in `crack_segmentation_gui.py`):

- **destra, More Features**: Tools (Crack, Detachment, Ignore region), Edit cracks
  (Cut, Join, Link, Eraser, Remove uncertain, Alternative route, Snap,
  Width-edit, Retrace), Inspect cracks (Show cracks by number, Crack report, HWAV);
- **sinistra, View & Dataset**: View (overlay blu, marker, Zoom window, Reset
  zoom, Fullscreen), Building & scale (Assign building, Building portion,
  Compatibility check, Set scale), Dataset (Switch Mode, Validation, Training /
  Test / Validation set, CV folds).

Se la tela è più stretta del fotogramma da 1200 px (es. su un portatile), il
fotogramma viene rimpicciolito per entrare tutto in larghezza invece di essere
tagliato; i clic vengono riportati al pixel esatto.

## Novità 1.0.8: Eraser, Remove uncertain, Validation

Nuovo modulo `crack_cleanup.py`, agganciato a `CrackSegmentation` come mixin.
La barra laterale ora si intitola **More Features**.

- **⌫ Eraser** (barra laterale, codice 21): una finestrella rossa segue il
  mouse; tenendo premuto e trascinandola sopra un crack si cancella la parte
  toccata (un crack attraversato a metà viene diviso in due). **[** / **]**
  rimpiccioliscono / ingrandiscono la finestra (`ERASER_*` in `config.py`).
  Al rilascio del mouse JSON e maschere binarie vengono aggiornati subito;
  **U** annulla a schermo, **S** salva di nuovo. Il pulsante resta premuto
  finché lo strumento è attivo; gli altri strumenti (C, D, I, 1/2/3, T, A,
  Zoom window, ...) lo chiudono.
- **🗑 Remove uncertain [?]** (barra laterale, codice 22): dopo una conferma
  elimina tutte le fratture visibili contrassegnate con `[?]` (incerte; quelle
  nascoste da Show cracks by number restano) e
  aggiorna subito JSON e maschere binarie; **U** annulla.
- **📚 Training set / 🧪 Test set / 📏 Validation set** (barra laterale e menu
  File, solo in modalità 2, codici 23-25; modulo `dataset_split.py`): spostano
  la foto a schermo nella cartella del set, creata se manca, e passano alla
  foto successiva. Training set sposta foto, JSON e file di `Binary files`
  (maschere e anteprima `-seg`) in `Training set/Images`, `JSON files`,
  `Binary files`; Test set e Validation set spostano solo la foto originale in
  `Test set/Images` o `Validation set/Images`, lasciando JSON e maschere al
  loro posto. Nessun file viene sovrascritto; se ci sono modifiche non salvate
  chiede se salvarle prima. Se nel set ci sono già foto dello stesso gruppo
  (`__BLDGnnn`), o il gruppo è già in un altro set, le elenca e chiede
  conferma prima di spostare. Passando con il mouse su uno dei tre pulsanti
  compare il numero di foto in ciascun set (Training, Validation, Test) e il
  totale.
- **⇶ Auto split** (barra sinistra e menu File, codice 28; modulo
  `auto_split.py`): divide in un colpo solo **tutte** le foto segmentate di
  `Images` nei tre set, invece di una alla volta. Chiede le percentuali
  Training / Validation / Test (default `AUTO_SPLIT_PERCENT = "70/15/15"`;
  `80/0/20` con la cross-validation), tiene ogni edificio in un solo set,
  lascia nel loro set i gruppi già assegnati a mano e bilancia in ogni set la
  quota di foto da drone e di foto senza crepe. Mostra il piano e sposta solo
  dopo conferma, con le stesse regole dei pulsanti singoli. Funziona in
  entrambe le modalità, anche dalla schermata "No photo left".
- **🗂 CV folds** (barra laterale e menu File, codice 26; modulo
  `cross_validation.py`): divide le foto di `Training set` in K fold per la
  cross-validation (default `CV_FOLDS = 5` in `config.py`), tenendo ogni
  gruppo `__BLDGnnn` in un solo fold e i fold bilanciati. Mostra foto ed
  edifici per fold e, dopo conferma, scrive `Training set/folds.csv` con
  foto, gruppo, fold e percorsi di JSON e maschere. Copia inoltre ogni fold in
  `Training set/folds/fold_1` .. `fold_K` (sottocartelle `Images`, `JSON files`,
  `Binary files`), pronti per un training a cartelle: al giro k si valida su
  `fold_k` e si addestra sulle altre. Premuto di nuovo sostituisce CSV e
  cartelle `folds/`; `Training set` non viene mai modificato. Una foto salvata
  senza nessuna frattura (muro sano con pluviali, cavi, ringhiere, giunti) è un
  esempio negativo: dalla 1.0.8 il salvataggio scrive comunque una
  `-crack_mask.png` tutta nera (`CRACK_MASK_WRITE_EMPTY` in `config.py`), così
  ogni foto ha la sua maschera; in `folds.csv` ha `negative = 1` e il training
  la usa con etichetta tutta a sfondo. Nomi delle cartelle: `DATASET_SPLIT_DIRS` in
  `config.py`.
- **Validation** è disponibile appena ogni foto in `Images` ha il suo JSON,
  su qualunque immagine: rientrando in modalità 2 non serve più arrivare
  all'ultima immagine.

## Novità 1.0.7: strumento Ignore region (tasto I)

Nuovo modulo `ignore_regions.py`, agganciato a `CrackSegmentation` come mixin.
Il tasto **I** (o il pulsante **⊘ Ignore region** nella barra laterale, che
resta premuto finché lo strumento è attivo) serve a delimitare le zone
occluse (rete di cantiere, ponteggi, cavi, vegetazione). Si apre una
finestrella in cui si sceglie la forma (**Rectangle**, **Square** o **Free
polygon**) e quali lati portare sul bordo della foto (sinistro, destro,
superiore, inferiore; nessuna spunta = regione libera in mezzo alla foto).
Rettangolo e quadrato si disegnano con due clic sugli angoli opposti, con
anteprima; i lati spuntati finiscono esattamente sul bordo (es. rete in basso:
spunta sinistro, destro e inferiore e basta indicare il bordo superiore). Il
poligono libero si disegna cliccando i vertici e si chiude con **Y**. La
finestrella ricorda l'ultima scelta; Cancel lascia lo strumento invariato. **U**
annulla il clic in corso o l'ultima regione; un clic dentro una regione già
salvata la cancella (se si sovrappongono, l'ultima disegnata). Per disegnare
una regione sovrapposta a un'altra, il primo vertice va messo fuori. Le regioni compaiono velate e
tratteggiate in magenta.

Nel JSON ogni regione è un `polygon` con etichetta `ignore_<foto>` e
`"flags": {"ignore": true}`; al salvataggio viene scritta anche
`Binary files/<foto>-ignore_mask.png` (255 = da escludere da loss e
metriche). Le regioni non vengono mai proiettate su altre foto da W/L e
non vengono contate come distacchi da Validation. Il tasto `I` prima era un
alias di zoom-in: ora lo zoom-in è `+` o `=`.

## Novità 1.0.6: quattro nuovi pulsanti nella barra laterale + Modo 2 riprende dall'ultima

Nuovi moduli: `inspection_tools.py` (HWAV, Zoom window, Crack report) e
`training_validation.py` (Validation), entrambi agganciati a
`CrackSegmentation` come mixin. Sono azioni solo-pulsante (codici 14-17 in
`process_keypress()`), come Switch Mode (codice 6): quasi tutte le lettere
sono già occupate da altri comandi.

- **⬚ Zoom window** (codice 15): trascina un rettangolo attorno a una
  crepa e lo zoom va direttamente lì (il rettangolo viene allargato alle
  proporzioni della foto, così nulla viene deformato; si può ripetere per
  ingrandire ancora, fino a 40x). Solo il trascinamento fa zoom: i clic
  semplici passano allo strumento attivo, quindi nella vista ingrandita si
  possono tracciare le crepe (e usare Cut/Join/Link). Ripremendo il pulsante
  lo strumento si chiude e lo zoom torna alla foto intera.
- **🟩 Highlight viewed (HWAV)** (codice 14): durante lo spostamento a
  zoom attivo ogni finestra che lasci viene registrata come "già vista".
  Premendo il pulsante le zone già viste vengono velate in verde vetro
  con un bordo, e in basso compare la percentuale della foto già
  ispezionata. Ripremendolo i colori vengono cancellati e la registrazione
  riparte da zero (nuova passata di ispezione). Ogni foto nuova parte
  senza zone viste.
- **📋 Crack report** (codice 16): premi il pulsante e clicca una crepa:
  il pannello vetro di `J` si apre da solo e mostra solo il report
  ("CRACK 4 REPORT": lunghezza, reliability, confidence, multi-view,
  incertezza e un giudizio complessivo HIGH/MEDIUM/LOW), con la crepa
  evidenziata in giallo. Ripremendo il pulsante il vetro viene nascosto.
- **✅ Validation** (codice 17): attivo solo sull'ultima immagine della
  coda (quando Next non può più andare avanti). Seleziona le foto con
  JSON che superano le soglie `VALIDATION_*` di `config.py` (reliability
  media, confidence media, quota di crepe incerte), scarta le foto quasi
  identiche tenendo quella con i punteggi migliori (hash per differenze a
  256 bit, confrontato anche con le foto già validate in precedenza),
  chiede conferma e sposta foto, JSON, overlay e maschere in
  `Suitable for training/` (stesse sottocartelle `Images`, `Binary files`,
  `JSON files`), con un `validation_report_<data>.csv`. Nessun file viene
  mai sovrascritto. Dopo lo spostamento la coda viene ricaricata.
- **Modo 2 riprende dall'ultima foto segmentata**: entrando nel Modo 2
  con Switch Mode (o dal dialogo di fine coda) si parte dalla foto il cui
  JSON è stato salvato più di recente, non dalla prima. All'avvio
  dell'app il Modo 2 parte ancora dalla prima.

I pulsanti-interruttore appaiono "premuti" finché il loro strumento è
attivo. Test: `test_v106_features.py` (36 test).

## Redo dopo Annulla-di-un'eliminazione: la correzione precedente era a metà

Segnalazione: "adesso undo funziona redo no". Avevo corretto solo metà
del ciclo -- Annulla dopo un click-to-delete ora riporta indietro la
crepa/il distacco, ma non avevo registrato nulla per un successivo
Ripristina, quindi premendolo non succedeva niente.

Capito il motivo: il meccanismo di Ripristina in questo programma
significa sempre "rimetti questo elemento" (è così che funziona per il
caso normale: disegni una crepa, Annulla la rimuove, Ripristina la
rimette). Ma per un'eliminazione diretta via click, il ciclo corretto è
l'opposto -- Annulla deve *rimettere* la crepa eliminata, e Ripristina
subito dopo deve *rieliminarla di nuovo*, non rimetterla una seconda
volta. Serviva quindi un'etichetta di cronologia nuova e distinta (non
una di quelle già esistenti, che significano tutte "rimetti"), con un
comportamento opposto nel codice di Ripristina. Corretto per crepe e
distacchi, con un ciclo completo verificato: click-to-delete -> Annulla
(ripristina) -> Ripristina (elimina di nuovo) -> di nuovo annullabile
esattamente come l'eliminazione originale.

**149 test in totale** ora, tutti verdi.

## Undo/Redo sulle fratture: trovato un terzo bug, probabilmente il più rilevante

Continuando la ricerca (senza aspettare la sequenza esatta che stavi
usando) ho controllato **ogni singolo punto** del codice dove una crepa
o un distacco viene modificato o eliminato, per vedere se Annulla aveva
davvero un caso corrispondente per ciascuno. Trovato un terzo bug,
probabilmente il più probabile di tutti perché nasce dall'interazione
più comune in assoluto:

**Cliccare vicino all'estremità di una crepa la elimina immediatamente**
(funzione già esistente, non una novità di queste consegne) -- e questa
eliminazione veniva registrata con l'etichetta `crack_delete`. Il
controllo l'aveva già previsto per Ripristina (Redo la riconosceva
correttamente), ma **Annulla non aveva mai avuto un caso per questa
etichetta specifica** -- veniva scartata in silenzio, senza fare nulla.
Risultato pratico: se durante il lavoro normale capita di cliccare per
sbaglio vicino all'estremità di una crepa (facile, dato che il margine di
tolleranza è di 22 pixel), quella crepa sparisce e Annulla non la
riporta indietro -- esattamente il sintomo di "undo non funziona più".
Corretto in modo simmetrico anche per i distacchi (stesso identico
problema, stessa funzione di click-to-delete).

**146 test in totale** ora, tutti verdi. In totale, in questa indagine,
ho trovato e corretto tre bug distinti (T, V, e ora questo) più probabile
di tutti perché il click-to-delete è un'interazione quotidiana, non un
comando specialistico. Se il problema persiste ancora dopo questa
correzione, la sequenza esatta di passaggi resta comunque la cosa più
utile che puoi darmi per continuare a restringere il campo.

## Undo/Redo sulle fratture: due bug reali trovati (ma serve conferma)

Segnalazione: "undo e redo sulle fratture non funzionano più". Sono
partito rifacendo un test end-to-end che passa per il vero percorso
tastiera → Tkinter → programma (non solo la logica isolata) per il caso
più semplice -- disegna una crepa, Annulla, Ripristina -- e quel percorso
**risulta ancora corretto**. Questo significa che il problema più comune
(quello già corretto in una consegna precedente) non si è ripresentato.

Continuando a cercare ho però trovato **due bug reali e distinti**,
entrambi preesistenti nel codice originale, che rendono Annulla
inaffidabile in scenari più specifici -- possibile causa di quello che
hai visto, ma non posso esserne certo senza sapere esattamente cosa
stavi facendo prima di premere Annulla/Ripristina:

1. **Tasto [T] (aggancio automatico di una crepa importata)**: quando
   corregge una crepa, la modifica sul posto (stessa crepa, forma
   diversa) ma la registrava in Annulla come se fosse "una crepa nuova
   aggiunta". Risultato: premendo Annulla dopo un [T], invece di
   ripristinare la forma precedente, cancellava l'intera crepa. Corretto
   registrando la forma originale (posizione iniziale/finale/percorso)
   così Annulla ripristina davvero quella, senza toccare l'esistenza
   della crepa.

2. **Tasto [V] (ritraccia in blocco tutte le crepe importate)**: questa
   modifica anche più crepe insieme, ma non registrava assolutamente
   nulla per Annulla. Risultato: Annulla dopo un [V] non faceva niente,
   oppure annullava per sbaglio un'azione precedente non correlata.
   Corretto registrando la forma originale di ogni crepa toccata in
   un'unica voce, così un solo Annulla le ripristina tutte insieme
   (coerente col fatto che [V] è una singola azione dell'operatore).

Se il problema che hai visto **non** coinvolgeva [T] o [V] -- cioè hai
semplicemente disegnato una crepa, premuto Annulla, e Ripristina non
l'ha riportata indietro, senza altro nel mezzo -- allora questi due
correzioni non sono la causa e mi servirebbe sapere con più precisione
la sequenza esatta di tasti/click che hai usato, per continuare a
cercare nel punto giusto invece di continuare a tirare a indovinare.

**143 test in totale** ora, tutti verdi.

## Invio ancora rotto (causa vera trovata) + trascinamento reale sulla guida

Avevo frainteso entrambe le segnalazioni precedenti. Chiarito:

**"Invio non funziona" persisteva anche dopo la correzione sul focus dei
pulsanti** -- perché la causa reale era un'altra. La funzione che traduce
i tasti di Tkinter in codici per il programma si basava su `event.char`
anche per Invio/Backspace/Canc/Esc, assumendo che Tkinter lo popolasse in
modo affidabile con il carattere di controllo giusto (`'\r'`, ecc.) --
non garantito su tutte le piattaforme per tasti non stampabili, a
differenza di lettere e numeri normali. Corretto usando lo stesso
approccio già in uso per le frecce: questi tasti ora vengono riconosciuti
direttamente dal loro nome Tkinter (`keysym`), non più da `event.char`.
Aggiunti anche `KP_Enter` (invio del tastierino numerico). La correzione
precedente sul focus dei pulsanti resta comunque valida e utile, solo
non era la causa di *questo* problema.

**La "barra verticale che non funziona" era in realtà quella della guida
(`?`), non il canvas della foto** -- avevo frainteso a quale barra si
riferisse il messaggio precedente. Il click sulla barra della guida
faceva già qualcosa (saltava di una "pagina"), ma **trascinarla** non
faceva nulla: gestivo solo la pressione del pulsante del mouse, non il
movimento con il pulsante tenuto premuto. Ora è un trascinamento vero:
clic sulla barra salta subito a quel punto proporzionalmente E inizia il
trascinamento; muovere il mouse tenendo premuto continua a seguirlo
(anche oltre i bordi della barra stessa, con blocco ai limiti); rilasciare
il pulsante conclude il trascinamento.

**138 test in totale** ora, tutti verdi.

## Invio non funzionava per "Save and next" + barra orizzontale rimossa

**Invio non salvava**: causa trovata -- cliccare un pulsante della barra
strumenti gli dava il "focus" della tastiera in Tkinter, e i pulsanti
spesso intercettano Invio per conto proprio invece di lasciarlo passare
al resto del programma. Corretto in due modi: i pulsanti non prendono
più il focus quando cliccati (`takefocus=0`), e in più, dopo ogni click
su un pulsante o voce di menu, il focus torna esplicitamente al canvas
della foto -- coprendo entrambe le strade con cui il problema poteva
presentarsi.

**Barra di scorrimento orizzontale**: rimossa invece che corretta. Il
motivo: la larghezza minima della finestra è ora legata alla larghezza
della barra strumenti (per mostrarla per intero, vedi sotto), che con 13
pulsanti è già più larga della foto stessa (1200px). Questo significa
che il canvas non può MAI essere più stretto della foto -- la barra
orizzontale non aveva mai nulla da scorrere, quindi trascinarla non
faceva nulla non per un difetto di interazione, ma perché strutturalmente
non c'era mai spazio "oltre" da raggiungere. Tolta per non lasciare un
controllo che sembra rotto quando in realtà è solo superfluo.

**127 test in totale** ora, tutti verdi.

## Due correzioni importanti: Undo/Redo e scorrimento col mouse

**Redo non ripristinava una crepa annullata con Undo -- bug vero,
preesistente nel codice originale.** Trovato analizzando il codice: il
tasto U (Undo), quando annulla una crepa appena disegnata, la rimette in
coda per un eventuale Redo etichettandola `'crack_new'`. Il tasto R
(Redo) però controllava solo le etichette `'crack'`/`'crack_delete'` --
mai `'crack_new'` -- quindi quella specifica situazione (la più comune:
disegna una crepa, annullala, prova a ripristinarla) non veniva mai
riconosciuta: l'elemento veniva tolto dalla coda ma scartato in
silenzio, senza nessun errore visibile. Corretto aggiungendo
`'crack_new'` alle etichette riconosciute da Redo. Verificato con un
test che rifà l'intero percorso reale (disegna una crepa finta, Undo,
Redo) invece di limitarsi a controllare il pezzo di codice isolato --
proprio perché un test più superficiale non avrebbe scoperto il problema.

**Scorrimento verticale via mouse**: quello che percepivi come
"scorrimento che funziona da tastiera" era in realtà la funzione di
zoom/panoramica già esistente nell'app (tasto frecce), un meccanismo
completamente diverso dalla nuova barra di scorrimento Tkinter. Quella
vera aveva un problema reale: collegare la rotellina del mouse
direttamente al widget canvas è noto per essere inaffidabile tra
piattaforme diverse in Tkinter. Corretto usando lo schema più robusto
raccomandato proprio per questo problema: la rotellina si "aggancia" a
livello di finestra solo mentre il cursore è sopra il canvas (eventi
Enter/Leave), garantendo che l'evento venga sempre intercettato
indipendentemente da quale widget abbia il focus in quel momento.

**124 test in totale** ora, tutti verdi.

## Cinque aggiustamenti dopo il primo test funzionante

Lo screenshot che hai mandato confermava che l'impianto generale
funziona bene -- questi sono aggiustamenti mirati:

1. **Barra strumenti tagliata a destra (Info/Help non visibili)**: la
   larghezza della finestra ora viene misurata dalla larghezza *reale*
   richiesta dalla barra strumenti (`winfo_reqwidth()`), non da una
   formula fissa legata al canvas -- si allarga automaticamente
   qualunque sia il numero di pulsanti, entro i limiti dello schermo.

2. **Click sulla guida che attivava lo strumento crepe** (i quadratini
   gialli/arancioni): la barra di scorrimento della guida era solo
   disegnata (pixel sull'immagine), non un controllo Tkinter vero --
   cliccarci sopra passava il click al canvas sottostante, attivando lo
   strumento crepe. Corretto: quando la guida è aperta, `mouse_callback`
   ora intercetta ogni evento del mouse con priorità assoluta -- un
   click dentro l'area della barra di scorrimento scorre la lista (metà
   superiore = pagina su, metà inferiore = pagina giù), un click altrove
   viene semplicemente ignorato invece di raggiungere lo strumento.

3. **Carattere della barra di stato**: aumentato a 12pt (era 9pt), righe
   visibili ridotte da 5 a 2 come richiesto.

4. **Previous/Next disattivati ai limiti della coda**: "Previous" è
   disattivato sulla prima immagine, "Next" sull'ultima -- aggiornato a
   ogni fotogramma confrontando l'immagine corrente con la posizione
   nella coda (che resta sincronizzata anche dopo le rinomine
   automatiche, vedi la correzione precedente).

5. **"Session time" in alto a destra, poco contrasto**: aggiunto lo
   stesso pannello semi-trasparente "vetro" già usato per Info/Help
   dietro a quel testo.

**121 test in totale** ora, tutti verdi.

## Novità di questa consegna: scorrimento, navigazione senza salvare, guida "vetro"

**Finestra ora ridimensionabile, con barre di scorrimento sul canvas.**
Segnalazione ricorrente "la barra di stato non si vede": la causa vera
non era una misura sbagliata (già corretta due volte prima), ma
un'impostazione strutturale -- la finestra era bloccata a dimensione
fissa, e il canvas da solo riservava sempre 900px pieni. Ora:
- Il canvas vive dentro un contenitore con **barra di scorrimento
  verticale e orizzontale** -- il widget può essere più piccolo del
  contenuto (1200x900) e restare comunque completamente raggiungibile
  scorrendo.
- La finestra è **ridimensionabile** (prima era bloccata), si apre a
  un'altezza iniziale prudente pensata per stare su schermi comuni, e la
  puoi allargare per vedere più foto in una volta (fino a 1200x900 pieni
  su schermi grandi) o rimpicciolire.
- Barra strumenti e barra di stato sono ora "agganciate" per prime
  (sopra/sotto), e solo il canvas si adatta allo spazio che resta --
  quindi restano sempre visibili indipendentemente da quanto è alta la
  finestra, invece di dipendere da un calcolo preciso che due volte non
  ha funzionato.
- **Rotellina del mouse**: scorre la foto normalmente; se la guida (`?`)
  è aperta, scorre invece la sua lista di comandi.
- I click ora passano per `canvasx()`/`canvasy()` di Tkinter, che
  traducono correttamente la posizione anche quando la vista è scorsa --
  senza questo, un click su una vista scorsa sarebbe finito nel punto
  sbagliato.

**Effetto "vetro" esteso alla guida (`?`) + scorrimento.** La lista
comandi è più lunga dello spazio disponibile ed era tagliata in fondo
senza modo di raggiungere il resto. Ora:
- Stesso pannello semi-trasparente e stessa palette di colori
  ammorbiditi già usati per l'overlay Info (che avevi apprezzato).
- Solo una porzione della lista viene disegnata per volta, con una vera
  barra di scorrimento (traccia + cursore) disegnata sul bordo destro
  del pannello.
- **[Su]/[Giù]** (frecce, o rotellina del mouse) scorrono la lista
  mentre la guida è aperta -- fuori dalla guida, le frecce continuano a
  fare quello che hanno sempre fatto (panoramica/estensione crepa).

**Pulsanti "Previous Image" / "Next Image" (◀/▶) nella barra strumenti
e nel menu File.** Permettono di sfogliare le foto della cartella
**senza salvare** -- diversi da [S]/[Q]/[Invio], che salvano sempre.
Per rendere possibile tornare indietro ho dovuto riscrivere il ciclo
principale (`run()`) da un semplice "for" (solo avanti) a un contatore
manuale -- e proprio scrivendo questo ho trovato un bug reale
preesistente: quando una foto viene rinominata automaticamente
(assegnazione del gruppo edificio), l'elenco delle foto in coda non
veniva aggiornato con il nuovo nome. Tornando indietro con "Previous
Image" verso una foto già rinominata, il programma avrebbe cercato di
riaprire un file che non esisteva più con quel nome. Corretto e
verificato con un test end-to-end dedicato.

**Barra di stato**: corretto un punto debole reale trovato nel codice
(un aggiornamento fallito della barra poteva propagarsi e rompere
silenziosamente altra logica dell'app) -- vedi la sezione dedicata più
sotto per i dettagli, resta valida.

**110 test in totale** ora, tutti verdi.

## Correzione crash "CrackSegmentation quit unexpectedly" (importante)

Dal log del crash che mi hai mandato, la causa era chiara: su macOS
`cv2.waitKey()` non pompa solo la propria finestra, ma **l'intero ciclo
eventi nativo del processo**. Con una finestra Tkinter vera nello stesso
processo, un suo ridisegno che capita mentre `cv2.waitKey()` sta pompando
quel ciclo condiviso fa scattare il callback di Tk fuori dal contesto che
Python si aspetta -- corrompendo il thread state dell'interprete e
causando l'abort fatale (SIGABRT) che hai visto.

Ho trovato **ogni** chiamata a `cv2.waitKey()` nel codice (6 in totale,
non solo quella del loop principale -- due erano dentro finestre di
conferma "Salvataggio" e "Filtro crepe incompatibili", peraltro già
invisibili in modalità GUI perché disegnate su finestre cv2 separate mai
mostrate). Tutte e 6 estratte in metodi sovrascrivibili (stesso schema
degli altri hook -- comportamento da terminale identico), e in modalità
GUI **nessuna chiama più il vero `cv2.waitKey()`**: la tastiera arriva
già tramite Tkinter, e le due finestre di conferma sono diventate
dialoghi Tkinter veri (finalmente visibili, cosa che prima non erano).

Verificato con un test end-to-end dedicato che fa girare un'intera
sessione (compreso un salvataggio) e controlla esplicitamente che
`cv2.waitKey` non venga mai chiamato -- prova diretta che il
meccanismo del crash è eliminato, non solo "sembra funzionare".

Come precauzione aggiuntiva ho anche rimesso la finestra di console
(`console=True` nello spec PyInstaller, tolta nella consegna precedente):
non era la causa del crash, ma è la modifica più recente e meno
necessaria, e avere una console visibile aiuta a diagnosticare eventuali
problemi futuri.

## Icone nel menu

Ogni voce del menu -- inclusi i nomi di primo livello nella barra
(File, Edit, Tools...) -- ha ora un simbolo Unicode davanti al testo,
come icona leggera. Non sono immagini bitmap (macOS non le supporta nei
titoli di primo livello della barra menu di sistema, è un limite del
sistema operativo, non di Tkinter), ma caratteri di testo veri e propri:
nessun file esterno da includere nel pacchetto, nitidi a qualsiasi
risoluzione dello schermo. Stessa cosa per i pulsanti della barra
strumenti. Un test verifica che ogni voce abbia davvero un'icona, per
evitare regressioni.

## Come si usa

Identico a prima:
```
python3 crack_segmentation_gui.py
```
Si apre UNA finestra: menu in alto, una riga di pulsanti per le azioni
più comuni, la foto sotto. La tastiera funziona sempre, esattamente come
i tasti originali (S, W, L, +/-, frecce, ecc.) -- il menu/i pulsanti sono
solo un modo alternativo di mandare lo stesso comando.

Da riga di comando senza GUI, invariato:
```
python3 smart_segmentation.py
```

## Testo FILE/Cracks Length/BUILDING ora nascondibile (tasto J / pulsante Info)

Il testo verde e ciano sopra la foto (riga "FILE: ...", "Cracks Length:
...", "EDIFICIO"/"BUILDING: ...") veniva disegnato **sempre**, senza modo
di toglierlo. Corretto:

- **Di default ora è nascosto** (`show_info_overlay = False` in
  `config.py`) -- non più un overlay permanente.
- **Tasto [J]** (libero, nessuna collisione) lo mostra/nasconde. Stessa
  cosa dal pulsante **ℹ Info** aggiunto nella barra strumenti (icona
  circolare con la "i", la stessa che mi hai allegato) e dalla voce
  "Toggle Info" nel menu Visualizza -- premi una volta per mostrarlo,
  premi di nuovo per nasconderlo, esattamente come richiesto.
- **Colori ammorbiditi**: un pannello scuro semi-trasparente dietro al
  testo (stesso stile già usato per la guida a schermo `?`), con testo
  bianco-grigio tenue e oro/crema invece del verde e ciano acceso di
  prima. La riga BUILDING mantiene il significato dei colori (verde =
  assegnato, arancio = da assegnare, rosso = errore) ma con toni più
  tenui, non più puro RGB acceso.

## Barra di stato: correzione difensiva

Segnalazione "la barra di stato non funziona": ho trovato un punto
debole concreto nel codice, anche se non ho potuto riprodurre il
problema esatto in questo ambiente (nessun display reale qui). Il punto
che aggiorna la barra con ogni nuovo messaggio non aveva protezione: se
per qualsiasi motivo quell'aggiornamento avesse sollevato un'eccezione,
l'errore si sarebbe propagato fino al `print()` che l'aveva innescato --
e dato che gran parte di `smart_segmentation.py` ha blocchi
`except Exception` piuttosto ampi, un singolo aggiornamento fallito della
barra avrebbe potuto far sparire silenziosamente anche logica applicativa
non correlata, non solo il testo nella barra stessa. Ora è protetto: un
problema nella barra di stato non può più propagarsi altrove. Aggiunto un
test dedicato che simula esattamente questo scenario.

Se il problema persiste anche dopo questa correzione, fammi sapere
esattamente cosa vedi (vuota? pulsanti che non rispondono? testo
tagliato?) -- mi aiuta a restringere il campo rispetto a tirare a
indovinare.

## Tutto in inglese (menu, barra strumenti, guida a schermo, console)

**Traduzione completa** in questa consegna -- prima era tradotta solo la
GUI che avevo scritto io (menu, barra strumenti, finestre di dialogo),
mentre il testo HUD sopra la foto e i ~160 `print()`/messaggi a schermo
nel codice principale (`smart_segmentation.py` e
`compare_and_filter_cracks.py`) restavano in italiano per una scelta di
progetto di una consegna precedente. Ora è tutto in inglese, **inclusa la
guida comandi a schermo** (tasto `?`), che era rimasta indietro nel primo
giro di traduzione.

Cosa NON ho tradotto, di proposito, perché non è testo mostrato
all'operatore:
- Due citazioni testuali di segnalazioni utente dentro i commenti del
  codice (`"quando carico il programma o passo all'immagine
  successiva"`, `"schermo bianco... non funziona"`) -- sono preservate
  parola per parola come prova storica di cosa fu effettivamente
  segnalato, esattamente come già avveniva altrove nel progetto.
- Il doppio riconoscimento `"crack"/"crepa"` e `"detachment"/"distacco"`
  quando il programma LEGGE un JSON esistente -- se lo traducessi
  rischierei di rompere la compatibilità con file esportati da versioni
  precedenti dello strumento che potrebbero ancora avere l'etichetta
  italiana.
- Nomi di variabili Python interne (es. `nome_foto_corrente`) -- non
  sono testo visibile, rinominarle non cambia nulla per chi usa il
  programma ma aggiunge rischio inutile.

99 test ancora tutti verdi dopo la traduzione (nessun test dipendeva dal
testo esatto dei messaggi, tranne uno che ho aggiornato di conseguenza).

## Inglese nell'interfaccia + striscia di stato incorporata

**Testo tradotto in inglese**: menu, barra strumenti, finestre di
dialogo (scelta modalità, calibrazione, errori) -- tutto ciò che questa
GUI genera.

**Striscia di stato fissa, incorporata in basso** nella finestra
principale (non più una finestra separata -- tornata indietro su
segnalazione: c'era in realtà spazio libero sullo schermo, il problema
vero non era la mancanza di spazio ma il modo in cui dimensionavo la
finestra). Prima mi affidavo solo al ridimensionamento automatico di
Tkinter (calcola la dimensione "naturale" dal contenuto, poi blocca);
adesso invece la finestra viene dimensionata **esplicitamente**, con
larghezza e altezza dichiarate in pixel calcolate dopo aver costruito
tutto il contenuto (menu, barra strumenti, canvas, striscia di stato),
invece di sperare che il blocco implicito la calcoli giusta da solo.

Ha una vera barra di scorrimento verticale oltre ai due pulsanti freccia
(▲/▼) richiesti. Cattura automaticamente tutto ciò che il programma
stampa in console -- compresi i messaggi italiani sopra citati -- senza
aver toccato un solo `print()`: ho semplicemente "agganciato"
`sys.stdout`/`sys.stderr` così che ogni scrittura arrivi sia alla
console vera (se c'è) sia alla striscia. Risolve in modo generale lo
stesso problema per cui avevo già aggiunto un popup dedicato per
l'errore "cartella Images vuota" -- ora QUALSIASI messaggio è visibile
anche quando lanci l'app col doppio click (senza terminale collegato).

**La console era stata tolta dal pacchetto in una consegna precedente**
(`console=False`, sostituita dalla striscia di stato) ma è stata rimessa
(`console=True`) come precauzione dopo il crash -- vedi la sezione
dedicata più sopra. `packaging/crack_segmentation_gui.spec` spiega come
toglierla di nuovo quando si sarà sicuri che non serva più per il
debug.

**99 test in totale** ora, incluso uno specifico che verifica che la
finestra riceva davvero una dimensione esplicita (larghezza x altezza),
non solo una posizione, per evitare che questo stesso problema si
ripresenti in futuro senza che un test lo segnali.

## Perché è ancora sicuro (nessuna riscrittura della logica)

Tre cose bastano a mostrare un'immagine e farci lavorare sopra: disegnare
i pixel, leggere i click del mouse, leggere i tasti. Per ciascuna ho
trovato il punto giusto per agganciarmi senza toccare la logica:

**Disegno.** `render_scene()` (invariato) produce sempre lo stesso
fotogramma di sempre -- ogni crepa, marcatore, testo HUD -- esattamente
come prima. L'UNICA differenza è che ora, invece di chiamare
direttamente `cv2.imshow(...)`, chiama `self._display_frame(...)`: un
nuovo aggancio che di default fa esattamente `cv2.imshow(...)` (nessun
cambiamento da riga di comando), e che la finestra unica sovrascrive per
disegnare invece nel proprio canvas incorporato.

**Mouse.** `mouse_callback(event, x, y, flags, param)` (invariato) è
stato letto con attenzione prima di collegarci qualcosa: usa solo tre
eventi (click, rilascio, movimento) e non legge mai `flags`/`param`. I
click sul canvas Tkinter vengono quindi passati a QUESTO STESSO metodo,
con gli stessi valori che una finestra OpenCV vera gli avrebbe mandato --
zero traduzioni rischiose, zero modifiche a `mouse_callback` stesso.

**Coordinate.** `transform_window_to_real_coords()` /
`transform_real_to_window_coords()` (invariate) davano per scontato uno
spazio di visualizzazione di 1200x900 pixel -- un'assunzione già presente
in tutto `render_scene()` (posizioni HUD, controlli sui marcatori...).
Invece di reinventare quella matematica per farla combaciare con una
finestra di dimensione variabile (un rischio concreto: coordinate storte
= click nel punto sbagliato), il canvas incorporato è semplicemente
**costruito esattamente a 1200x900**, così quella matematica resta
corretta automaticamente, senza toccarla.

**Tastiera.** Riusa la stessa coda `_pending_keys`/`process_keypress()`
già presente e testata dalla consegna precedente (lì usata dai pulsanti
del vecchio pannello) -- un tasto premuto nella finestra Tkinter viene
tradotto nello stesso codice che `cv2.waitKey()` avrebbe restituito (vedi
`tk_key_event_to_code()`) e messo nella stessa coda.

## Perché esiste ancora una finestra OpenCV, anche se invisibile

Ho scoperto (con un test dedicato, prima di scrivere qualsiasi codice)
che diverse funzioni del programma chiamano direttamente
`cv2.getWindowImageRect("Crack Detector Workspace")` per sapere quanto è
grande la finestra -- e se quella finestra non esiste proprio, la
chiamata solleva un'eccezione che interrompe `render_scene()` **prima
ancora di disegnare qualsiasi cosa**, fotogramma completamente perso.

Per questo la finestra unica crea comunque una finestra OpenCV vera.
**Correzione dopo una segnalazione su un Mac reale**: inizialmente
provavo a tenerla nascosta spostandola fuori schermo
(`cv2.moveWindow(..., -10000, -10000)`), ma il window manager di macOS
l'ha rimessa dentro lo schermo, visibile per intero, esattamente quello
che si vedeva nello screenshot condiviso. Invece di rincorrere trucchi
specifici per ogni sistema operativo, ora **la correttezza non dipende
più da dove/come quella finestra finisce per davvero**:
`cv2.getWindowImageRect()` viene intercettata (solo per il nome "Crack
Detector Workspace") per restituire sempre la dimensione fissa del
canvas, qualunque cosa faccia realmente la finestra nascosta. Quella
finestra viene comunque rimpicciolita al minimo e spostata fuori schermo
come tentativo, ma ora è solo un dettaglio estetico -- se il sistema
operativo la mostra comunque da qualche parte, resta un fastidio visivo,
non più un bug funzionale.

## Limiti noti di questa prima versione

- **Il tasto [F] (schermo intero) non è stato verificato su un Mac o PC
  Windows reale.** Prova ancora ad agire sulla finestra OpenCV nascosta;
  dato il punto sopra, anche se dovesse renderla visibile non può più
  rompere il posizionamento di mouse/HUD (la correttezza non dipende più
  dal suo stato reale) -- nel peggiore dei casi resta solo una finestra
  di troppo a schermo, non un malfunzionamento. Se càpita, segnalamelo:
  la soluzione pulita sarebbe far agire F sulla finestra Tkinter vera
  (ingrandire/ripristinare) invece che su quella nascosta.

## Correzioni dopo il primo test su un Mac reale

Il primo screenshot inviato ha mostrato due problemi, entrambi corretti
in questa consegna:

1. **Finestra dell'app troppo piccola** (pulsanti tagliati, immagine
   minuscola invece che 1200x900). Causa: `resizable(False, False)`
   veniva chiamato PRIMA di creare menu/barra strumenti/canvas, quando la
   finestra era ancora vuota -- bloccandola a quella dimensione
   placeholder minuscola invece di lasciarla crescere fino al contenuto
   vero. Corretto spostando quella chiamata alla fine, dopo aver
   costruito tutto e chiesto a Tkinter di ricalcolare la dimensione reale
   (`update_idletasks()`).
2. **La finestra OpenCV nascosta era visibile** invece di restare fuori
   schermo -- vedi la sezione sopra ("Perché esiste ancora una finestra
   OpenCV") per la correzione.

Aggiunti 2 test dedicati per entrambi.

## Nuovo comando: nascondi/mostra il riempimento blu delle crepe (tasto N)

Il riempimento blu delle crepe tracciate veniva sempre disegnato senza
possibilità di nasconderlo (a differenza dei marcatori gialli/rossi, già
nascondibili con Spazio). Aggiunto il tasto **N** (libero, nessuna
collisione con nulla): alterna `cfg.show_crack_overlay`, di default
`True` -- quindi finché non lo premi, tutto appare come sempre. È anche
nel menu Visualizza e nella guida a schermo (`?`). I marcatori
gialli/rossi e il riempimento verde dei distacchi NON sono toccati da
questo tasto.

## Errore "silenzioso" al doppio click (corretto in una consegna precedente)

Lanciando l'app col doppio click su Mac (o l'.exe senza terminale su
Windows), Finder/Explorer non collegano mai una finestra di console.
Se ad esempio la cartella `Images` risultava vuota, l'app si chiudeva
subito dopo, senza che l'operatore vedesse alcun messaggio. Aggiunto un
hook (`_report_fatal_error`, stesso schema degli altri: no-op da riga di
comando) che ora fa apparire una finestra di errore vera in quel caso.

## Dove mettere le immagini da segmentare

**Da sorgente** (`python3 smart_segmentation.py` o `python3 crack_segmentation_gui.py`):
crea una cartella `Images` nella STESSA cartella dove si trovano
`config.py`/`smart_segmentation.py`, e mettici dentro le foto (jpg, jpeg,
png, bmp, tiff). Dalla versione 1.0.5 le foto restano sempre in `Images`; i
JSON finiscono in `JSON files` e i PNG (maschere binarie e overlay `-seg`)
in `Binary files`, sempre lì accanto. Le vecchie cartelle `segmentated
images` e `already processed images` vengono migrate automaticamente
all'avvio.

**Dalla app pacchettizzata (.app/.exe)**: `~/Documents/CrackSegmentation/Images`
(creata automaticamente al primo avvio) -- un `.app`/`.exe` pacchettizzato
non gira più "dentro" la sua cartella sorgente, quindi il programma usa
un posto normale e scrivibile del profilo utente invece che una cartella
sepolta dentro il pacchetto stesso.

## Pacchettizzazione in .dmg / installer Windows / pacchetto .deb Linux

**Importante**: né PyInstaller né gli strumenti di firma/pacchettizzazione
di macOS (`hdiutil`), Windows (Inno Setup) o Linux (`dpkg-deb`) fanno
compilazione incrociata. Ogni pacchetto va generato UNA VOLTA sul sistema
operativo reale a cui è destinato -- non è possibile generare quello di
un sistema da un altro.

Su Mac (produce sia `.app` che `.dmg` in un solo comando):
```
cd packaging
chmod +x build_mac.sh
./build_mac.sh
# risultato: packaging/dist/CrackSegmentation.app
#            packaging/dist/CrackSegmentation.dmg   <- da distribuire
```
Il `.dmg` si apre come un installer classico: doppio click, trascina
l'icona nella cartella Applications mostrata accanto, espelli il disco.

Su Windows (produce l'eseguibile, e un vero `Setup.exe` se Inno Setup è
installato):
```
cd packaging
build_windows.bat
REM risultato: packaging\dist\CrackSegmentation\CrackSegmentation.exe
REM            packaging\dist\CrackSegmentation-Setup.exe   <- se trova Inno Setup
```
Inno Setup (gratuito, https://jrsoftware.org/isdl.php) va installato una
volta sul PC Windows usato per compilare; lo script lo rileva da solo. Se
non è presente, lo script te lo segnala e si ferma comunque con un
eseguibile funzionante in `dist\CrackSegmentation\`.

Su Linux Ubuntu/Debian (produce l'eseguibile, e un pacchetto `.deb`
installabile con `apt`):
```
cd packaging
chmod +x build_linux.sh
./build_linux.sh
# risultato: packaging/dist/CrackSegmentation/CrackSegmentation
#            packaging/dist/cracksegmentation_1.0.4_amd64.deb   <- da distribuire
```
A differenza di Mac e Windows, Python su Linux **non include Tkinter di
default** -- va installato a parte col pacchetto di sistema
`sudo apt install python3-tk` prima di compilare (lo script lo controlla
e te lo segnala se manca). Lo script crea inoltre un ambiente virtuale
isolato (`.venv`) per installare le dipendenze, invece di toccare il
Python di sistema -- evita conflitti come `ImportError: numpy.core.
multiarray failed to import`, che capita quando un `matplotlib` installato
via `apt` resta incompatibile con la versione di `numpy` installata via
`pip` nello stesso Python di sistema (bug reale riscontrato su Ubuntu).
Il `.deb` si installa con
`sudo apt install ./cracksegmentation_1.0.4_amd64.deb`, aggiunge una voce
"Crack Segmentation" al menu Applicazioni e un comando `cracksegmentation`
lanciabile da terminale. Ho verificato la logica di generazione del `.deb`
in questo ambiente con un build PyInstaller fittizio (`dpkg-deb` è
disponibile qui) -- struttura del pacchetto, nome conforme alle
convenzioni Debian (minuscolo), permessi e voce da menu tutti corretti;
resta comunque da provare un avvio vero su una macchina Ubuntu reale,
come per Mac e Windows.

Tutti e tre gli script installano le dipendenze da `requirements.txt`
(inclusi Pillow e PyInstaller) e puliscono le build precedenti prima di
ricreare. Note pratiche incluse negli script stessi: Gatekeeper su Mac
(primo avvio va sbloccato manualmente), falsi positivi
antivirus/SmartScreen su Windows, e pacchetto non firmato su Linux
(tutti normali per un pacchetto locale non firmato, non un segno di
problemi).

**Non ho potuto eseguire una build PyInstaller reale né aprire una vera
finestra in questo ambiente** (sandbox Linux senza rete, senza Tkinter
installato, senza display): tutta la logica di traduzione mouse/tastiera
e il cablaggio di menu/pulsanti sono stati verificati con un doppio
livello di test (stub che registra le chiamate senza un vero Tk, più un
test end-to-end che fa girare l'intera sessione compreso il salvataggio),
e la logica di pacchettizzazione `.deb` è stata verificata con un build
fittizio -- ma il primo vero avvio va comunque provato una volta sui
vostri computer, su tutti e tre i sistemi operativi.

## Foto e pagine PDF centrate nel pannello

Sia la foto principale (canvas) sia le pagine del manuale PDF (vedi sezione
sopra) ora vengono **centrate orizzontalmente/verticalmente** nel loro
riquadro quando la finestra è più larga/alta del contenuto fisso (1200x900
per la foto), invece di restare ancorate nell'angolo in alto a sinistra
con un bordo nero esteso sull'altro lato.

Per la foto questo tocca un punto delicato: i clic del mouse devono
continuare a mappare esattamente sullo stesso pixel della foto reale
indipendentemente da quanto viene spostata per restare centrata --
`_canvas_xy()` ora sottrae lo stesso scostamento usato per posizionare
l'immagine, prima di passare le coordinate a `mouse_callback()`. Verificato
con 4 nuovi test dedicati proprio a questa corrispondenza clic-pixel.

## Manuale utente PDF al posto della guida a schermo (`?`)

Il tasto `?` (e la voce "Show user manual" nel menu/barra strumenti) ora
apre il **manuale utente PDF vero** (`Crack_Segmentation_User_Manual.pdf`,
incluso nel pacchetto) direttamente dentro la finestra principale, al
posto del vecchio testo sovraimpresso sul canvas. Il pannello ha
scorrimento **sia verticale che orizzontale** (una pagina PDF renderizzata
può essere più larga del riquadro, a differenza della foto che è sempre
1200x900): rotellina del mouse per scorrere verticalmente, trascinamento
delle barre per entrambe le direzioni.

Il rendering usa **PyMuPDF** (`pip install pymupdf`, nuova dipendenza in
`requirements.txt` e inclusa nello script di packaging come risorsa
bundle) invece di `pdf2image`/poppler: quest'ultimo richiederebbe un
binario di sistema esterno che PyInstaller non include automaticamente,
rompendo silenziosamente l'eseguibile pacchettizzato su una macchina
senza poppler installato. Il rendering è **pigro** (avviene solo al primo
utilizzo, non all'avvio dell'app) e non blocca il resto dell'app se
`pymupdf` non è installato o il PDF manca/è corrotto: mostra un messaggio
esplicativo nel pannello stesso invece di far crashare tutto.

Questo cambiamento riguarda **solo la modalità GUI**
(`crack_segmentation_gui.py`): la vecchia guida testuale sovraimpressa
resta identica e invariata in modalità senza interfaccia (avvio diretto
di `smart_segmentation.py`, o dello script `compare_and_filter_cracks.py`
da riga di comando), dove non esiste un pannello Tkinter in cui mostrare
un PDF. Tecnicamente: `show_help_menu` in `config.py` resta sempre
`False` durante l'uso della GUI (la sovrascrittura di `_toggle_help_menu`
in `GuiCrackSegmentation` non lo tocca più), quindi il vecchio codice di
disegno/scorrimento della guida in `render_scene()` semplicemente non si
attiva mai in quella modalità -- nessuna riga toccata lì.

**Non ho potuto installare `pymupdf` in questo ambiente** (sandbox senza
accesso a internet), quindi non ho potuto verificare visivamente il
rendering vero del PDF. La logica di integrazione (costruzione del
pannello, doppia barra di scorrimento, rendering pigro, gestione degli
errori, collegamento del tasto `?`) è verificata con 9 nuovi test che
usano un modulo `fitz` finto (`tests_support/fake_fitz.py`, stesso
principio di `fake_tkinter.py`: tutta la pipeline PIL/Tkinter gira per
davvero, solo la decodifica del PDF è simulata) -- ma il rendering vero
va comunque controllato su una macchina reale con `pymupdf` installato.

## Eseguire i test

```
python3 -m unittest discover -p "test_*.py" -v
```
