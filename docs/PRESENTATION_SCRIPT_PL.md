# Skrypt prezentacji — CogniCurve
**Cel: ~10 minut · Podział: Hubert (slajdy 1–4) · Andrii (slajdy 5–9)**

---

## HUBERT — slajdy 1–4

---

### Slajd 1 — Hook

Każdy ogląda wykłady. Wiemy, jak to wygląda — jeden wymaga pełnego skupienia, a inny można puścić w tle w drodze do pracy, na przykład podczas jazdy samochodem. Tylko czy ten wykład w ogóle jest trudny — i w którym momencie się taki staje? My chcemy to zmierzyć, automatycznie.

*(pauza)*

Zbudowaliśmy system, który to robi. Nazywa się CogniCurve.

---

### Slajd 2 — TRIBE v2

Zaczynamy od zwykłego wykładu wideo. Pytanie: jak z takiego nagrania wyciągnąć, co dzieje się w głowie oglądającego?

Tu wchodzi TRIBE — model od Meta, uczony na ponad 500 godzinach prawdziwych skanów rezonansu mózgu. Z jego pomocą dla każdej sekundy wyznaczamy aktywność 7 najważniejszych obszarów mózgu. Te 7 sygnałów podajemy do naszego modelu i na wyjściu dostajemy krzywą trudności.

---

### Slajd 3 — Dane + multimodal_label

Po wszystkich przekształceniach dostaliśmy 241 wykładów, różnej długości i różnej złożoności. To daje 773 tysiące wierszy, gdzie jeden wiersz to jedna sekunda.

`multimodal_label` to nasza zmienna celu — liczba trudności dla każdej sekundy. Składamy ją pół na pół: połowa to trudność tekstu z modelu GPT-2, połowa to złożoność obrazu na ekranie. Liczymy ją względem każdego wykładu osobno — czyli mierzy, kiedy dana chwila jest trudniejsza niż średnia tego wykładu.

---

### Slajd 4 — Droga przez próby

R-kwadrat mówi, jak dobrze model przewiduje — 1 to idealnie, 0 to losowo.

W pierwszej próbie trenowaliśmy model na poziomie całej lekcji, nie pojedynczej sekundy, i wyszło praktycznie losowo — bo model nie widział, co dzieje się w trakcie wykładu. Dlatego zeszliśmy na poziom sekundy.

Potem mieliśmy podejrzanie wysoki wynik, ale okazało się, że model oszukiwał — uczył się z długości wykładu, nie z mózgu. Usunęliśmy to.

I w finalnej iteracji doszliśmy do takich wyników, które przedstawi wam Andrii.

---

## ANDRII — slajdy 5–9

---

### Slajd 5 — Wyniki SESSION5

Po wszystkich iteracjach i poprawkach dotarliśmy do SESSION 5 — finalnego, czystego eksperymentu.
Trenowaliśmy na poziomie sekundy, przewidywaliśmy multimodal_label na poziomie sekundy.
Trzy modele, ten sam podział danych:

**Ridge L2** — R² = 0.004. Ridge zakłada liniową zależność między aktywacjami mózgu a etykietą.
Ta zależność nie jest liniowa — Ridge nie miał żadnych szans i praktycznie nic nie przewidywał.

**Random Forest** — R² = 0.285 — najwyższy wynik na papierze.
Można by powiedzieć: to nasz najlepszy model. Ale nie do końca tak jest.

**Gradient Boosted Trees** — R² = 0.192 — i to jest nasz model finalny.
Dlaczego wybraliśmy model z niższym R²? Następny slajd odpowiada.

Ale zanim — jedno zdanie o tym co te liczby znaczą:
R² = 0.285 na zbiorze testowym z wykładami których model nigdy nie widział, z celem znormalizowanym wewnątrz każdego wykładu — to jest naprawdę trudne zadanie.
I co ważne: nie ma żadnego innego automatycznego narzędzia które robi to samo.
Porównanie to **my versus nic**.

---

### Slajd 6 — Mózg + SHAP

*[chwila — niech sala zobaczy slajd]*

> „Tak. To jest najlepszy slajd w tej prezentacji."

Pytanie: dlaczego GBT, skoro RF ma wyższe R²?

Odpowiedź leży w wartościach SHAP — miara ważności cech.

W Random Forest ważność cech była zbyt skoncentrowana.
Model za mocno opierał się na pozycji czasowej — `second_normalized`, miejsce w wykładzie —
zamiast na samych aktywacjach mózgu.
Innymi słowy: RF częściowo przewidywał na podstawie tego *gdzie* jesteśmy w wykładzie, nie *co się dzieje* w mózgu.

GBT rozłożył ważność równomiernie między wszystkie 7 regionów mózgu.
I tu jest kluczowy moment — ten model nie czytał żadnego artykułu naukowego.
Uczył się wyłącznie z korelacji między aktywacjami a etykietą.

I co odkrył?

- **Insula — 16%** — najsilniejszy predyktor. Sieć saliencji, wysiłek poznawczy.
- **Broca — 13%** — przetwarzanie języka, złożona składnia.
- **dlPFC — 12%, mPFC — 12%** — pamięć robocza, kontrola poznawcza.
- **DMN — 11%** — sieć domyślna, tłumiona gdy myślisz intensywnie.
- **STG — 7%** — rozumienie mowy.

To dokładnie to, co 40 lat badań nad obciążeniem poznawczym przewiduje.
Model sam znalazł właściwą hierarchię — bez podpowiedzi.
To nie zbieg okoliczności — to walidacja.

Dwa klastry które Hubert pokazał na początku przy TRIBE —
sieć wysiłku i sieć językowa — GBT odkrył je samodzielnie z danych.

---

### Slajd 7 — Krzywa obciążenia

To jest przykład jak nasz model działa w praktyce.

Jeden wykład HIGH — MIT, około 46 minut.
Czerwona linia — rzeczywisty multimodal_label w czasie.
Niebieska przerywana — predykcja GBT.

Co widzimy:
- Około minuty 10. — wykład na poziomie normalnym, ani za trudny ani za łatwy.
- Około minuty 23. — szczyt trudności, maksimum złożoności.
- Widać strukturę: spokojny wstęp gdy prowadzący angażuje słuchaczy, potem wchodzi trudny temat — krzywa skacze w górę. Model to wychwytuje.

Nie potrzebujesz dokładnych wartości. Potrzebujesz kształtu.
Gdzie jest szczyt? Gdzie student traci wątek? Gdzie wstawić powtórzenie?
Model odpowiada — z samego pliku wideo, bez czujników.

---

### Slajd 8 — Zastosowania

> *(tekst do uzupełnienia)*

Trzy rynki do omówienia: e-learning ($320 mld), szkolenia korporacyjne ($8→32 mld), twórcy treści (500 mln+).
Zamknij: *„Każde wideo. Bez czujników. Bez skanera."*

---

### Slajd 9 — Closing card

> *(slajd mówi sam za siebie — stań z boku lub powiedz tylko:)*
> *„Dziękujemy."*

---

## Czas orientacyjny

| # | Slajd | Kto | Czas |
|---|---|---|---|
| 1 | Tytuł / Hook | Hubert | ~30 sek |
| 2 | TRIBE v2 | Hubert | ~1.5 min |
| 3 | Dane + multimodal_label | Hubert | ~1.5 min |
| 4 | Droga przez próby | Hubert | ~1.5 min |
| 5 | Wyniki SESSION5 | Andrii | ~1 min |
| 6 | Mózg + SHAP | Andrii | ~2 min |
| 7 | Krzywa obciążenia | Andrii | ~1 min |
| 8 | Zastosowania | Andrii | ~45 sek |
| 9 | Closing | — | ~15 sek |
| **Suma** | | | **~10 min** |

---

## Liczby których nie można zapomnieć

| Liczba | Co to |
|---|---|
| 500+ godzin fMRI, 700+ uczestników | Dane treningowe TRIBE v2 |
| 20 484 | Wierzchołki kory na sekundę z TRIBE |
| 7 | ROI — obszary mózgu |
| 324 → 241 | Wykłady pobrane → przeżyły TRIBE |
| 773 000 | Wierszy w datasecie |
| 0.818 | Fałszywy wynik SESSION 3 (duration_s leak) |
| 200 / 38 | Trening / test (SESSION5) |
| 0.285 / 0.192 / 0.004 | RF / GBT / Ridge R² |
| 16% Insula, 13% Broca | SHAP top 2 |
| 47% | Sieć wysiłku łącznie (SHAP) |
| 32% | Sieć językowa łącznie (SHAP) |
| ~23 min | Szczyt trudności na wykładzie HIGH |
| $320 mld | Rynek e-learning |
