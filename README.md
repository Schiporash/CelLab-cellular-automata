# CelLab

Proiect la Inteligență Artificială, FII Iași, grupa A3
Echipa: Alexie Tudor, Schipor Andrei-Alexandru, Vasilica Anca

Aplicație în care descrii un automat celular în câteva propoziții (grila, stările, regulile), iar programul îl simulează și răspunde la întrebări despre el: cum arată după N generații, când devine stabil, dacă intră într-un ciclu etc. Ideea completă e în [`docs/CelLab_Livrabil1.docx`](docs/CelLab_Livrabil1.docx).

## Ce trebuie să avem la Livrabilul 2 (L6)

Modelul automatului, fără interfață grafică deocamdată:

1. pornim de la o descriere text, din care parserul scoate un model (JSON) cu grila, stările, regulile și parametrii experimentului (seed, nr. de generații, procente inițiale);
2. modelul e validat (stări nedeclarate, reguli care se bat cap în cap etc.);
3. se generează starea inițială și se rulează simularea: citim generația curentă, aplicăm regulile și obținem generația următoare;
4. simularea se poate salva și apoi relua de unde a rămas.

Trebuie să meargă pe cel puțin 2-3 automate. Noi le avem pregătite pe toate cinci în `examples/`: Forest Fire, Game of Life, Cyclic CA, S-I-R și Rule 30.

## Cine ce face

| Cine | Partea lui | Stare |
|---|---|---|
| Andrei | parserul și validarea | gata |
| Tudor | simularea: pasul de la o generație la alta (cu `convolve2d` pentru vecini), Rule 30, regulile cu probabilitate (cu seed); mai târziu întrebările și rețeaua neuronală | simularea gata |
| Anca | salvarea și încărcarea: modelul în JSON, generațiile în `.npz` (toate sau doar ultima), reluarea unei simulări salvate; mai târziu interfața în PySide6 | salvarea gata |

## Ce e gata

**Parserul** (`cellab/parser.py`, gramatica în `cellab/grammar.lark`) ia textul propoziție cu propoziție și construiește modelul. Sinonimele sunt înlocuite înainte de parsare (`neighbors`/`neighbours`, `turns into`/`becomes`, `remains`/`stays` etc.). Dacă o propoziție nu e recunoscută, sunt afișate toate propozițiile cu probleme, cu linia și cuvântul unde s-a oprit.

**Validarea** (`cellab/validation.py`) verifică:
- grila are dimensiuni pozitive și există minim 2 stări, fără duplicate;
- toate stările folosite în reguli și în configurația inițială sunt declarate;
- nicio regulă nu cere mai mulți vecini decât există (ex. `at least 9` la 8 vecini);
- nu există două reguli care se contrazic (aceeași stare, condiții care pot fi adevărate simultan, rezultat diferit);
- probabilitățile sunt între 0 și 1, iar procentele inițiale nu trec de 100;
- regulile cu probabilitate care pot fi valabile în același timp pentru o celulă nu au suma probabilităților mai mare de 1;
- la Rule 30: o singură linie, 2 stări și tabelul complet cu 8 cazuri.

Pot fi validate și modelele citite dintr-un JSON salvat, nu doar cele obținute din text.

**Simularea** (`cellab/simulation.py`):
- grila e un array NumPy cu indexul stării fiecărei celule (0 = prima stare declarată);
- vecinii se numără pentru toată grila odată cu `convolve2d` (8 sau 4 vecini); la marginea `fixed` celulele din afara grilei nu contează ca vecini, la `wrap` grila se continuă pe partea cealaltă;
- starea inițială: dacă sunt date procente, fiecare stare primește atâtea celule (rotunjit, minim una dacă procentul nu e 0), puse aleator; restul celulelor primesc prima stare declarată care nu are procent (la Game of Life: DEAD). Dacă nu e dat niciun procent, toată grila e în prima stare și celula din mijloc în a doua (un singur foc în pădure, o singură celulă ON la Rule 30), ca în Livrabilul 1;
- regulile cu probabilitate folosesc un singur număr aleator per celulă și generație, dintr-un generator pornit cu `seed`, deci același model cu același seed dă mereu aceeași simulare;
- Rule 30 (și orice regulă elementară dată prin tabel) se calculează din tabelul cu 8 cazuri; la marginea `fixed` celulele din afară sunt în starea 0.

**Salvarea și reluarea** (`cellab/storage.py`): o simulare se salvează în două fișiere, `nume.json` (modelul, generația curentă, ce generații s-au păstrat și starea generatorului aleator) și `nume.npz` (generațiile, toate sau doar ultima). La încărcare modelul e validat din nou și se verifică dacă generațiile se potrivesc cu el. Pentru că se salvează și starea generatorului, o simulare reluată continuă exact ca și cum nu s-ar fi oprit (inclusiv la S-I-R, care e cu probabilități).

## Livrabilul 3 (L11): setul de date și rețeaua neuronală

Cerința: un set de date cu generații și un experiment cu o rețea neuronală (sau RL) pe el. Am făcut ce scria în Livrabilul 1: o rețea convoluțională mică primește generația t și trebuie să prezică generația t+1.

**Setul de date** (`cellab/dataset.py`). Pentru un automat rulăm simulatorul de mai multe ori (implicit 50 de rulări a câte 50 de pași) și păstrăm toate perechile (generația t, generația t+1). Fiecare rulare pornește de la altă grilă: jumătate din ele ca în descriere (aceleași procente, alt seed), cealaltă jumătate de la o grilă complet aleatoare, în care și proporția stărilor e aleatoare. Așa rețeaua vede și grile aproape goale, și grile foarte pline. Dacă grila nu se mai schimbă, rularea se oprește, altfel un Game of Life care s-a stins ar umple setul cu sute de perechi identice. În `.npz` se salvează perechile, rularea și generația din care vine fiecare și modelul. Împărțirea train/test se face pe rulări (80/20), ca în test să nu ajungă generații dintr-o simulare pe care rețeaua a văzut-o deja.

**Rețeaua** (`cellab/nn.py`, PyTorch). Grila intră one-hot, cu câte un canal pentru fiecare stare, și trece prin trei straturi: conv 3x3 → ReLU → conv 1x1 → ReLU → conv 1x1. La ieșire are un scor pentru fiecare stare, în fiecare celulă. Primul strat vede exact celula și cei 8 vecini, deci are aceeași „rază” ca automatul, iar ponderile sunt aceleași peste tot pe grilă. Din cauza asta aceeași rețea merge și pe o grilă mai mare decât cea pe care a fost antrenată. La marginea `wrap` padding-ul e circular. Are în jur de 2000 de ponderi și se antrenează în câteva secunde pe CPU (Adam, cross-entropy, 30 de epoci).

Ca să avem cu ce compara, am pus și două variante fără rețea:
- **copy**: generația următoare e la fel ca cea curentă;
- **lookup**: un tabel cu toate vecinătățile 3x3 văzute la antrenare și starea care a urmat cel mai des după fiecare. E cel mai bun predictor posibil pentru vecinătățile pe care le-a văzut, dar pentru una nouă nu are ce să spună.

**Rezultate** (acuratețea pe celulele din test; detaliile sunt în [`docs/livrabil3_rezultate.md`](docs/livrabil3_rezultate.md)):

| Automat | Copy | Lookup | CNN | CNN pe o grilă de 2x mai mare |
|---|---|---|---|---|
| Game of Life | 83.35% | 100% | 100% | 100% |
| Forest Fire (30x30) | 82.16% | 99.74% | 100% | 100% |
| Cyclic, 4 stări | 11.16% | 95.71% | 100% | 100% |
| S-I-R | 96.74% | 96.67% | 96.74% | 97.01% |
| Rule 30 | 59.07% | 100% | 100% | 100% |

Ce am observat:
- La cele 4 automate deterministe rețeaua învață regula exact. Am lăsat-o și să simuleze singură 50 de pași, fiecare generație fiind prezisă din cea prezisă înainte, și ajunge la aceleași grile ca simulatorul.
- Diferența dintre rețea și tabel se vede la Cyclic. Acolo sunt 4^9 vecinătăți posibile, iar tabelul nu le prinde pe toate nici din 40 de rulări (95.71%). Rețeaua ajunge la 99.9% antrenată pe o singură rulare, pentru că nu ține minte vecinătăți, ci învață că o celulă trece în starea următoare dacă are cel puțin un vecin în starea aia. La fel se întâmplă la Forest Fire. La Game of Life și Rule 30 sunt puține vecinătăți posibile (512, respectiv 8), așa că tabelul le vede repede pe toate.
- S-I-R e cu probabilități, deci nicio metodă nu poate prezice exact. Fiindcă 0.3 și 0.1 sunt sub 0.5, cel mai bun lucru pe care îl poți ghici pentru o celulă e că rămâne cum e, iar rețeaua face exact asta, deci are cât copy. Partea interesantă e că probabilitățile date de rețea sunt practic cele din reguli: pentru SUSCEPTIBLE → INFECTED (cu vecin infectat) dă în medie 0.298, unde regula zice 0.3, iar pentru INFECTED → RECOVERED dă 0.100, unde regula zice 0.1. Deci a învățat regulile din date, fără să le vadă scrise.

### Pe un automat primit pe loc

Pentru un automat pe care nu l-am mai văzut (de exemplu unul dat la laborator) e o singură comandă. Primește descrierea în engleză (`.txt`), un model salvat (`.json`) sau, fără fișier, descrierea scrisă direct în terminal. Construiește setul de date, antrenează rețeaua și afișează tabelul cu rezultate, cu totul cam într-un minut:

```bash
python -m cellab.nn automat.txt
python -m cellab.nn automat.txt --quiet --save-data data/automat   # fără loss-ul pe epoci, păstrează și setul de date
python -m cellab.nn                                               # scrii descrierea, un rând gol la final
```

Dacă grila e mică (sub 20x20), rețeaua se antrenează pe o grilă de 30x30. Regulile sunt locale, deci e același automat, doar că avem mai multe date (`--size` ca să alegi altă dimensiune). Dacă rulările se termină repede, cum ar fi un foc care se stinge în câțiva pași, se adaugă rulări până se strâng cel puțin 1000 de perechi.

Am încercat așa 9 automate pe care rețeaua nu le-a văzut când am scris codul: Brian's Brain, Wireworld, Seeds, HighLife, Day & Night, Maze, majority vote, Rule 90 și Rule 110. La 8 dintre ele a ajuns la 100% pe test. La Maze are 100% pe celule, dar 99.42% pe grile întregi. La Wireworld, care are 4 stări, tabelul de vecinătăți ajunge doar la 93%.

### Tot experimentul

Pentru tot experimentul (setul de date pentru toate cele 5 automate, câte 3 seed-uri pentru fiecare, curba de învățare), care durează vreo 3 minute pe CPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # sau doar pip install torch
python experiments/livrabil3.py            # scrie docs/livrabil3_rezultate.md, seturile de date ajung în data/
```

Sau separat, pentru un singur automat:

```bash
python -m cellab.dataset examples/game_of_life.txt -o data/gol --runs 50 --generations 50
python -m cellab.dataset examples/forest_fire.txt -o data/ff --size 30x30 --runs 200
python -m cellab.nn data/gol.npz                       # antrenează și afișează rezultatele
python -m cellab.dataset examples/game_of_life.txt -o data/gol_mare --size 40x40 --runs 10 --seed 1
python -m cellab.nn data/gol.npz --bigger data/gol_mare.npz --save gol.pt   # testează și pe grila mare
```

## Rulare

```bash
pip install -r requirements.txt
python -m pytest
python -m cellab examples/forest_fire.txt              # afișează modelul
python -m cellab examples/game_of_life.txt -o gol.json # îl salvează
python -m cellab examples/rule30.txt --run             # simulează (nr. de generații din descriere)
python -m cellab examples/sir_epidemic.txt --run 50 --save sir   # sir.json + sir.npz
python -m cellab --resume sir --run 150                # continuă de la generația 50
python -m cellab --resume sir --from 20 --run 30       # se întoarce la generația 20 și continuă de acolo
python -m cellab examples/cyclic.txt --run 500 --save cyc --keep last   # doar ultima generație
python -m cellab examples/forest_fire.txt --grid examples/forest_fire_l1.grid --run 4   # pornește de la grila din fișier
python -m cellab examples/forest_fire.txt --grid examples/forest_fire_l1.grid --run 4 --show   # afișează fiecare generație
python -m cellab --run 3 --show                        # scrii descrierea în terminal, un rând gol la final
```

`--from` merge doar cu generațiile păstrate, deci nu și după `--keep last`, iar fișierele salvate nu se schimbă decât dacă folosești `--save` cu același nume. La automatele fără probabilități ajungi din nou la aceleași generații. La cele cu probabilități (S-I-R) simularea o ia pe alt drum, pentru că generatorul aleator e salvat doar pentru ultima generație, nu pentru fiecare.

Fișierul pentru `--grid` are câte o linie pentru fiecare rând și un caracter pentru fiecare celulă: prima literă a stării (`T`, `F`, `E`) sau exact ce afișează programul, deci `.` și `#` la automatele cu două stări și cifre dacă stările încep cu aceeași literă (`S0`, `S1` etc.). Atenție: `#` e a doua stare declarată, iar la Game of Life aia e `DEAD`, așa că acolo e mai clar cu `A` și `D`. `examples/forest_fire_l1.grid` e pornirea din figura din Livrabilul 1.

Din cod:

```python
from cellab import load_description, CelLabError, Simulation, load_grid, save_simulation, load_simulation

try:
    model = load_description(text)   # parsare + validare
except CelLabError as err:
    for p in err.problems:
        print(p)

sim = Simulation(model)        # generația 0
# sau de la o grilă din fișier: Simulation(model, grid=load_grid("start.grid", model))
sim.run(50)                    # încă 50 de generații (fără argument: cât scrie în descriere)
sim.grid, sim.generation       # unde a ajuns
sim.history                    # toate generațiile de până acum
sim.counts()                   # {"ALIVE": 37, "DEAD": 363}
print(sim.render())            # grila ca text

save_simulation(sim, "gol", keep="all")   # sau keep="last"
sim = load_simulation("gol")              # se poate continua cu sim.run(...)
```

Funcțiile separate, dacă e nevoie de ele (ex. pentru întrebări sau pentru setul de date al rețelei): `initial_grid(model)`, `step(grid, model, rng)` și `neighbour_counts(grid, stare, vecini, margine)`.

## Exemplu de descriere

```
The world is a 20x20 grid. The grid wraps around.
Cells can be ALIVE or DEAD.
An ALIVE cell becomes DEAD if fewer than 2 neighbours are ALIVE.
An ALIVE cell becomes DEAD if more than 3 neighbours are ALIVE.
A DEAD cell becomes ALIVE if exactly 3 neighbours are ALIVE.
Initially 30% of cells are ALIVE. The seed is 42. Run for 100 generations.
```

Mai sunt acceptate `Each cell has 4 neighbours`, `... with probability 0.3`, `... if 2 or 3 neighbours are X`, `... if between 2 and 4 neighbours are X`, `... if any neighbour is X`, `The rule is rule 30` sau tabelul `Pattern 110 becomes 1`. Lista completă se vede în gramatică și în teste.

Descrierea nu trebuie scrisă exact ca mai sus. Același Game of Life poate fi dat și așa:

```
A 20x20 grid. The edges wrap around.
There are two states: ALIVE and DEAD.
A DEAD cell is born when it has exactly three ALIVE neighbours.
An ALIVE cell with two or three ALIVE neighbours stays alive.
Otherwise it dies.
At the start, 30% of the cells are ALIVE. Simulate 100 generations. Seed: 42.
```

`dies` înseamnă trecerea în starea numită DEAD, OFF sau EMPTY, iar `is born` / `comes alive` trecerea în ALIVE sau ON, indiferent în ce ordine au fost date stările. Dacă automatul nu are o astfel de stare sau are mai multe, parserul cere `becomes X`. `Otherwise` se transformă într-o regulă obișnuită pentru numerele de vecini rămase: mai sus, „altfel moare” devine „moare dacă are 0, 1 sau 4–8 vecini ALIVE”. Merge când regulile de dinainte pentru starea respectivă numără același fel de vecini. Mai sunt acceptate `when` în loc de `if`, pluralul (`DEAD cells become ALIVE ...`), `if 3 of its neighbours are X`, `if it has exactly 3 X neighbours`, `if 2 to 4 neighbours are X`, `with a probability of 0.1`, `The grid has 10 rows and 10 columns`, `Each cell is either ON or OFF`, `Run 50 generations`. Dacă o propoziție tot nu e înțeleasă, mesajul de eroare arată și un exemplu de formă care merge.

## Formatul modelului

Formatul pe care îl primește simularea (tot ce produce parserul are forma asta):

```json
{"rows": 5, "cols": 5, "neighbours": 8, "border": "fixed",
 "states": ["TREE", "FIRE", "EMPTY"],
 "rules": [
   {"state": "FIRE", "next": "EMPTY"},
   {"state": "TREE", "next": "FIRE", "if": ["FIRE", ">=", 1]}
 ],
 "seed": 42, "generations": 50, "initial": {"TREE": 60, "FIRE": 1}}
```

- `neighbours`: 8 sau 4; `border`: `fixed` sau `wrap`
- `if`: `[stare_vecin, operator, n]`, operator poate fi `>= <= == > <` sau `in` cu o listă (`["ALIVE", "in", [2, 3]]`)
- `prob`: opțional, probabilitatea ca regula să se aplice
- pentru Rule 30 apare `table`: `{"111": 0, "110": 0, ...}`, unde 0/1 e indexul stării din `states`
- `seed`, `generations`, `initial` sunt opționale

Ce trebuie știut când scriem simularea:
- dacă nicio regulă nu se potrivește, celula rămâne cum era;
- validarea garantează că o celulă nu poate avea două reguli deterministe valabile în același timp, deci ordinea regulilor nu contează;
- două reguli cu probabilitate pentru aceeași stare pot exista doar dacă suma probabilităților e ≤ 1, așa că ajunge un singur număr aleator per celulă.

## Structura

```
cellab/      parser, gramatică, validare, simulare, salvare, setul de date, rețeaua
experiments/ experimentul pentru Livrabilul 3
examples/    descrierile celor 5 automate
tests/       teste pentru parser, validare, simulare, salvare, setul de date și rețea
docs/        Livrabilul 1 și rezultatele de la Livrabilul 3
```
