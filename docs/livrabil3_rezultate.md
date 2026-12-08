# Livrabilul 3 – rezultate

Generat de `experiments/livrabil3.py` pe 2026-12-08. Rețeaua: conv 3x3 → conv 1x1 → conv 1x1, 32 de canale ascunse, Adam, 30 epoci. 80% din rulări pentru antrenare, 20% pentru test.

## Acuratețea pe setul de test

| Automat | Perechi (train/test) | Copy | Lookup | CNN | CNN pe celulele care se schimbă | CNN, grile întregi | CNN pe grila mare |
|---|---|---|---|---|---|---|---|
| Game of Life | 1667/409 | 83.35% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% (40x40) |
| Forest Fire | 880/226 | 82.16% | 99.74% | 100.00% | 100.00% | 100.00% | 100.00% (60x60) |
| Cyclic (4 stări) | 1981/478 | 11.16% | 95.71% | 100.00% | 100.00% | 100.00% | 100.00% (60x60) |
| S-I-R | 1808/441 | 96.74% | 96.67% | 96.74% (96.48%–96.74%) | 0.00% | 1.36% | 97.01% (80x80) |
| Rule 30 | 2000/500 | 59.07% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% (1x122) |

Copy = „nimic nu se schimbă”, lookup = tabelul cu vecinătățile 3x3 văzute în antrenare. Între paranteze, la CNN: cel mai slab și cel mai bun dintre cele 3 seed-uri, dacă diferă.

## Pe automate

### Game of Life

Set de date: 2076 perechi din 50 de rulări, grila 20x20; 13.2% din celule se schimbă de la t la t+1; celulele: ALIVE 15%, DEAD 85%.

Rețeaua are 1730 de ponderi și s-a antrenat în 6 s. Acuratețea pe celule cu seed-urile 0, 1, 2: 100.00%, 100.00%, 100.00%. Tabelul (lookup) a văzut în antrenare 100.00% din vecinătățile din test.

Rețeaua simulează singură (fiecare generație e prezisă din cea prezisă înainte), pornind de la generația 0 a rulărilor de test:

| Pași | Celule corecte | Grile identice cu simulatorul |
|---|---|---|
| 1 | 100.00% | 100.00% |
| 5 | 100.00% | 100.00% |
| 10 | 100.00% | 100.00% |
| 20 | 100.00% | 100.00% |
| 50 | 100.00% | 100.00% |

### Forest Fire

Set de date: 1106 perechi din 200 de rulări, grila 30x30; 17.8% din celule se schimbă de la t la t+1; celulele: TREE 11%, FIRE 12%, EMPTY 77%.

Rețeaua are 2051 de ponderi și s-a antrenat în 9 s. Acuratețea pe celule cu seed-urile 0, 1, 2: 100.00%, 100.00%, 100.00%. Tabelul (lookup) a văzut în antrenare 99.61% din vecinătățile din test.

Rețeaua simulează singură (fiecare generație e prezisă din cea prezisă înainte), pornind de la generația 0 a rulărilor de test:

| Pași | Celule corecte | Grile identice cu simulatorul |
|---|---|---|
| 1 | 100.00% | 100.00% |
| 5 | 100.00% | 100.00% |
| 10 | 100.00% | 100.00% |
| 20 | 100.00% | 100.00% |
| 50 | 100.00% | 100.00% |

### Cyclic (4 stări)

Set de date: 2459 perechi din 50 de rulări, grila 30x30; 92.7% din celule se schimbă de la t la t+1; celulele: S0 25%, S1 25%, S2 25%, S3 24%.

Rețeaua are 2372 de ponderi și s-a antrenat în 12 s. Acuratețea pe celule cu seed-urile 0, 1, 2: 100.00%, 100.00%, 100.00%. Tabelul (lookup) a văzut în antrenare 94.75% din vecinătățile din test.

Rețeaua simulează singură (fiecare generație e prezisă din cea prezisă înainte), pornind de la generația 0 a rulărilor de test:

| Pași | Celule corecte | Grile identice cu simulatorul |
|---|---|---|
| 1 | 100.00% | 100.00% |
| 5 | 100.00% | 100.00% |
| 10 | 100.00% | 100.00% |
| 20 | 100.00% | 100.00% |
| 50 | 100.00% | 100.00% |

### S-I-R

Set de date: 2249 perechi din 50 de rulări, grila 40x40; 3.3% din celule se schimbă de la t la t+1; celulele: SUSCEPTIBLE 10%, INFECTED 18%, RECOVERED 72%.

Rețeaua are 2051 de ponderi și s-a antrenat în 13 s. Acuratețea pe celule cu seed-urile 0, 1, 2: 96.74%, 96.64%, 96.48%. Tabelul (lookup) a văzut în antrenare 99.86% din vecinătățile din test.

- SUSCEPTIBLE → INFECTED dacă INFECTED >= 1: probabilitatea reală 0.30, rețeaua dă în medie 0.298 (35399 celule din test)
- INFECTED → RECOVERED: probabilitatea reală 0.10, rețeaua dă în medie 0.100 (123254 celule din test)

### Rule 30

Set de date: 2500 perechi din 50 de rulări, grila 1x61; 41.6% din celule se schimbă de la t la t+1; celulele: OFF 51%, ON 49%.

Rețeaua are 1730 de ponderi și s-a antrenat în 4 s. Acuratețea pe celule cu seed-urile 0, 1, 2: 100.00%, 100.00%, 100.00%. Tabelul (lookup) a văzut în antrenare 100.00% din vecinătățile din test.

Rețeaua simulează singură (fiecare generație e prezisă din cea prezisă înainte), pornind de la generația 0 a rulărilor de test:

| Pași | Celule corecte | Grile identice cu simulatorul |
|---|---|---|
| 1 | 100.00% | 100.00% |
| 5 | 100.00% | 100.00% |
| 10 | 100.00% | 100.00% |
| 20 | 100.00% | 100.00% |
| 50 | 100.00% | 100.00% |

## Curba de învățare

Antrenare doar pe primele n rulări, test pe aceleași rulări de test ca mai sus (acuratețea pe celule). Cu puține date rețeaua primește mai multe epoci, ca să facă cel puțin 1500 de pași de antrenare.

**Cyclic (4 stări)**

| Rulări | Perechi | CNN | Lookup | Vecinătăți cunoscute |
|---|---|---|---|---|
| 1 | 50 | 99.90% | 69.21% | 64.72% |
| 2 | 100 | 99.90% | 77.93% | 74.31% |
| 5 | 250 | 100.00% | 85.40% | 83.30% |
| 10 | 500 | 100.00% | 90.41% | 88.72% |
| 40 | 1981 | 100.00% | 95.71% | 94.75% |

**Forest Fire**

| Rulări | Perechi | CNN | Lookup | Vecinătăți cunoscute |
|---|---|---|---|---|
| 1 | 5 | 99.85% | 87.35% | 72.13% |
| 2 | 23 | 100.00% | 88.75% | 82.02% |
| 5 | 42 | 100.00% | 91.11% | 86.69% |
| 10 | 66 | 100.00% | 93.85% | 90.73% |
| 40 | 219 | 100.00% | 98.07% | 97.10% |

**Game of Life**

| Rulări | Perechi | CNN | Lookup | Vecinătăți cunoscute |
|---|---|---|---|---|
| 1 | 50 | 100.00% | 99.94% | 99.90% |
| 2 | 100 | 100.00% | 99.99% | 99.97% |
| 5 | 202 | 100.00% | 100.00% | 100.00% |
| 10 | 404 | 100.00% | 100.00% | 100.00% |
| 40 | 1667 | 100.00% | 100.00% | 100.00% |
