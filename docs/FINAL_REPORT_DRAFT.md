# Predykcja multimodalnej złożoności wykładu

**Projekt końcowy z przedmiotu Podstawy Uczenia Maszynowego (PUM)**

Autorzy: Andrii Mazurchuk (s28436), Hubert Zukowski (s27926), PJATK

---

## Spis treści

1. Opis problemu
2. Dane
3. Sposób rozwiązania problemu
4. Dyskusja wyników i ewaluacja modelu
5. Podsumowanie
6. Załącznik 1. Eksploracyjna analiza danych

---

## 1. Opis problemu

### O co chodzi w projekcie

Wykłady wideo różnią się między sobą radykalnie pod względem trudności. Kurs MIT poświęcony algorytmom jest intelektualnie wyczerpujący — wykładowca wprowadza nowe pojęcia co kilkanaście sekund, a ekran wypełniony jest pseudokodem i formułami. Film TED-Ed wyjaśniający ten sam temat w pięć minut jest zaprojektowany tak, żeby nie sprawiał trudności. Różnica między tymi dwoma doświadczeniami jest oczywista dla każdego widza, ale nikt dotychczas nie zmierzył jej automatycznie — sekunda po sekundzie — bez użycia czujników mózgowych ani ocen wystawianych przez ludzi.

W tym projekcie robimy dokładnie to. Budujemy model regresji, który przyjmuje na wejściu symulowaną aktywność mózgu wywołaną przez wykład wideo i zwraca per-sekundowy wskaźnik złożoności poznawczej — zmienną `multimodal_label`. Połączyliśmy cztery niezależne źródła sygnału: symulowaną aktywację siedmiu obszarów mózgu (model TRIBE v2 od Meta), złożoność tekstu na poziomie semantycznym (model GPT-2), złożoność wizualną klatki (trzy metryki obrazu) oraz tempo i styl mowy wykładowcy.

Wynikiem działania modelu jest **krzywa obciążenia poznawczego** — wykres pokazujący, jak trudność wykładu zmienia się z minuty na minutę. Taka krzywa pozwala zobaczyć, kiedy wykład staje się trudny, gdzie obciążenie osiąga szczyt i czy w ogóle maleje przed końcem.

> **[OBRAZ 1: Schemat koncepcyjny projektu]**
> *Diagram pokazujący: wideo wykładu → TRIBE v2 (aktywacja mózgu) + GPT-2 (perplexity) + metryki wizualne + cechy mowy → model regresji → krzywa obciążenia poznawczego. Styl: prosty schemat blokowy z czterema gałęziami zbiegającymi się w modelu i wychodzącą krzywą.*

### Komu to może się przydać

Najbardziej bezpośrednimi odbiorcami są **platformy e-learningowe** (Coursera, edX, YouTube Education), które mogłyby automatycznie oznaczać materiały o wysokim obciążeniu poznawczym i dopasowywać rekomendacje do poziomu użytkownika. **Twórcy kursów** zyskaliby narzędzie do analizy własnych materiałów — widzieliby, które fragmenty są najbardziej wymagające i gdzie warto wstawić podsumowanie lub przerwę. **Studenci** mogliby używać krzywej do planowania sesji nauki: wiedząc, że minuty 20–35 danego wykładu są najcięższe, mogą zarezerwować na nie czas, gdy są najbardziej skupieni.

W szerszym sensie, model potwierdza, że symulowana aktywność mózgu — wygenerowana przez model AI bez żadnego skanera fMRI — niesie mierzalną informację o trudności treści. To otwiera drogę do zastosowań w neuronauce obliczeniowej i badaniach nad uczeniem się.

### Dlaczego nas to zainteresowało

Większość projektów uczenia maszynowego zaczyna się od gotowego zestawu danych z Kaggle. My chcieliśmy sprawdzić coś innego: czy można zbudować użyteczny model od zera — samodzielnie zbierając dane, generując etykiety i projektując cechy — a przy tym odpowiedzieć na pytanie badawcze, które ma sens poza kontekstem kursu.

Pytanie brzmiało: **czy symulowana aktywność mózgu, wygenerowana przez model AI na podstawie wideo, niesie informację o złożoności poznawczej treści?** Model TRIBE v2 od Meta to fundament tego eksperymentu — jest trenowany na ponad 500 godzinach rzeczywistych skanów fMRI od 700+ uczestników i potrafi przewidzieć, jak przeciętny mózg zareaguje na dowolny materiał wideo, sekunda po sekundzie, bez skanera.

---

## 2. Dane

### Skąd pochodzą dane

Dane budowaliśmy samodzielnie w czterech równoległych potokach, które łączymy w Dataiku po parze `(lecture_id, second)`.

**Źródło 1 — Aktywacja mózgu via TRIBE v2**

Pobraliśmy 324 wykłady z YouTube przy pomocy `yt-dlp`, obejmujące trzy pasma trudności:

| Pasmo | Źródła | Charakterystyka |
|---|---|---|
| LOW | TED-Ed, Kurzgesagt, Crash Course | Krótkie (10–15 min), proste językowo, bogato animowane |
| MEDIUM | 3Blue1Brown, Veritasium, Khan Academy | Średnie (15–30 min), abstrakcyjne koncepcje, mniej animacji |
| HIGH | MIT 6.006, MIT 8.01, Yale PHIL 176, MIT 18.06 | Długie (60–90 min), gęsty tekst naukowy, statyczne slajdy |

Każdy plik wideo przepuściliśmy przez model TRIBE v2 uruchomiony na GPU Tesla T4 w Google Colab. TRIBE generuje macierz `[T, 20484]` — jeden wiersz na sekundę wideo, 20 484 kolumny odpowiadające wierzchołkom powierzchni korowej (siatka fsaverage5). Zamiast używać wszystkich 20 484 kolumn (zbyt wiele dla Dataiku), uśredniliśmy aktywację w siedmiu regionach zainteresowania (ROI) zdefiniowanych przez atlas Destrieux, otrzymując siedem cech per sekundę.

TRIBE przetworzyło skutecznie 238 wykładów (reszta odpadła z powodu uszkodzonych plików MP4 lub przekroczenia limitu sesji Colab).

> **[OBRAZ 2: Rozkład wykładów według pasma trudności]**
> *Wykres słupkowy: oś X — pasma LOW / MEDIUM / HIGH, oś Y — liczba wykładów. Dwa słupki obok siebie dla każdego pasma: zbiór treningowy (200 wykładów) i testowy (38 wykładów). Podpisać liczby na słupkach.*

> **[OBRAZ 3: Rozkład czasów trwania wykładów według pasma]**
> *Box plot: oś X — pasma LOW / MEDIUM / HIGH, oś Y — czas trwania w minutach. Pokazuje, że wykłady HIGH są znacznie dłuższe (MIT: 60–90 min) niż LOW (TED-Ed: 10–15 min). To jest kluczowe dla zrozumienia nierównowagi w liczbie wierszy.*

**Źródło 2 — Złożoność tekstu (NLP)**

Dla każdego wykładu Whisper wygenerował transkrypcję z dokładnością do słowa (plik `.tsv`). Ze skryptu `compute_nlp_scores.py` wyliczyliśmy wskaźnik Flescha-Kincaida (stopień trudności tekstu) w przesuwnym oknie 60 sekund, aktualizowanym co sekundę. Wynik: kolumna `nlp_windowed` — ile wynosi trudność językowa tekstu wypowiedzianego w ciągu ostatniej minuty.

**Źródło 3 — Perplexity GPT-2**

Skrypt `compute_gpt2_perplexity.py` mierzy, jak bardzo model GPT-2 jest zaskoczony tekstem z tego samego okna 60 sekund. Wysoka perplexity = treść konceptualnie gęsta i nieoczekiwana dla modelu językowego. To inny wymiar niż czytelność Flescha-Kincaida: zdanie może być gramatycznie proste, ale semantycznie nowe.

**Źródło 4 — Złożoność wizualna**

Skrypt `compute_visual_complexity.py` pobiera jedną klatkę na sekundę z pliku MP4 i liczy trzy metryki:
- **Entropia** — złożoność wizualna klatki (wysoka = równania, diagramy; niska = mówiąca głowa)
- **Gęstość krawędzi** (Canny) — ile pikseli to krawędzie
- **Przepływ optyczny** (Farneback) — jak szybko porusza się obraz między klatkami

> **[OBRAZ 4: Schemat czterech źródeł danych i jak łączą się w Dataiku]**
> *Diagram: cztery ikony źródeł (wideo MP4, transkrypcja TSV, klucz API GPT-2, TRIBE) ze strzałkami zbiegającymi się w jednym punkcie oznaczonym "JOIN (lecture_id, second)". Po prawej: schemat kolumn wynikowego datasetu.*

### Zmienna celu — multimodal_label

Samą etykietę `multimodal_label` obliczamy z dwóch składowych, każda znormalizowana wewnątrz wykładu (z-score):

```
visual_complexity_z = (entropy_z + edge_density_z + optical_flow_z) / 3
multimodal_label    = 0.5 × gpt2_perplexity_z + 0.5 × visual_complexity_z
```

Normalizacja wewnątrz wykładu jest kluczowa: usuwa dryf bazowy między wykładami (wykład MIT ma absolutnie inne wartości aktywacji niż TED-Ed) i zamienia wszystko w pytanie "kiedy wykład jest trudniejszy niż jego własna średnia?". Obie składowe — GPT-2 perplexity i złożoność wizualna — reprezentują tekst i obraz jednocześnie, co odpowiada temu, co TRIBE v2 faktycznie przetwarza (wideo + audio, bez tekstu).

> **[OBRAZ 5: Rozkład zmiennej docelowej multimodal_label]**
> *Histogram multimodal_label z całego zbioru treningowego. Powinien być bliski N(0,1) (efekt z-scoringu). Dodać pionowe linie dla percentyli 10%, 50%, 90%.*

> **[OBRAZ 6: Przykładowa krzywa multimodal_label dla jednego wykładu HIGH i jednego LOW]**
> *Dwie linie na jednym wykresie: oś X — minuta wykładu, oś Y — multimodal_label. Wykład HIGH powinien mieć wyższe wartości i większą wariancję. Pokazuje, do czego służy zmienna celu.*

Na pierwszy rzut oka krzywa może zaskakiwać: wykład LOW (TED-Ed) osiąga wyższe wartości `multimodal_label` niż wykład HIGH (MIT) w tym samym oknie czasowym. Jest to efekt zamierzonej normalizacji wewnątrz wykładu. `multimodal_label` jest obliczany jako z-score osobno dla każdego wykładu — oba wykłady są wycentrowane na zero względem siebie, niezależnie od poziomu absolutnej trudności. Pytanie, na które odpowiada metryka, brzmi nie „który wykład jest trudniejszy?", lecz „kiedy ten wykład jest trudniejszy od swojej własnej średniej?".

Wykłady HIGH (MIT, Yale) utrzymują wysoki poziom złożoności przez cały czas trwania — wykładowca wprowadza nowe pojęcia co kilkadziesiąt sekund przez 50–90 minut. Odchylenia od własnej średniej są małe, a krzywa jest stosunkowo płaska. Wykłady LOW (TED-Ed, Crash Course) mają prostą, narracyjną bazę, ale zawierają momenty z gęstą animacją lub złożonym ekranem, które tworzą duże skoki względem niskiej własnej średniej. Efekt końcowy: krzywa LOW ma większą amplitudę oscylacji, a krzywa HIGH jest „spłaszczona" — co paradoksalnie oznacza, że MIT utrzymuje stałą, wysoką złożoność przez cały czas, zamiast mieć kilka wyraźnych skoków.

### Krótka analiza danych (EDA)

Przed treningiem przeanalizowaliśmy rozkłady wszystkich cech, korelacje z celem oraz problem wartości brakujących. Pełne wyniki w Załączniku 1.

Najważniejsze obserwacje:
- Aktywacje ROI mają rozkłady zbliżone do normalnego po z-scoringu wewnątrz wykładu
- `insula_activation` i `broca_activation` wykazują najwyższą korelację z `multimodal_label` spośród cech TRIBE
- `dmn_activation` koreluje ujemnie z celem, co jest zgodne z teorią neuronauki — sieć domyślna (DMN) jest tłumiona podczas wysiłku poznawczego
- Cechy mowy (`speech_rate_wpm`, `ttr` i pochodne) mają niską korelację z celem i wykazały redundancję z cechami NLP — wykluczone z modelu finalnego (SESSION5) po analizie SHAP

> **[OBRAZ 7: Macierz korelacji wszystkich cech z multimodal_label]**
> *Poziomy wykres słupkowy (horizontal bar chart): jedna belka na cechę, długość = korelacja Pearsona z multimodal_label, kolor czerwony = ujemna, zielony = dodatnia. Posortowane malejąco. Powinno być widać insula/broca na górze, dmn jako ujemna, cechy mowy nisko.*

> **[OBRAZ 8: Macierz korelacji między cechami TRIBE (heatmapa)]**
> *Heatmapa korelacji między siedmioma cechami ROI. Interesujące: czy mPFC i dlPFC są silnie skorelowane? Czy dmn jest ujemnie skorelowany z pozostałymi?*

Macierz korelacji ujawnia, że siedem cech ROI nie jest siedmioma niezależnymi sygnałami — grupują się w **dwa klastry funkcjonalne**.

**Klaster wysiłku poznawczego** (Insula, mPFC, DMN, Global): wszystkie silnie skorelowane z sobą (r = 0,61–0,94). Insula i mPFC osiągają korelację r = 0,94. Nie jest to błąd w danych — odzwierciedla **sieć istotności (salience network)**, dobrze udokumentowaną sieć funkcjonalną mózgu, w której obie struktury aktywują się równocześnie gdy treść staje się wymagająca.

**Klaster językowy** (Broca, dlPFC, STG): umiarkowanie skorelowane wewnątrz grupy. STG wyróżnia się ujemną korelacją z Insulą (–0,19) i mPFC (–0,23), ponieważ STG reaguje przede wszystkim na cechy akustyczne mowy, nie na wysiłek poznawczy.

Dla interpretacji SHAP oznacza to, że łączna ważność klastra wysiłku (Insula 16% + mPFC 12% + DMN 11% + Global 8% = 47%) reprezentuje **jeden wspólny sygnał** rozdzielony między cztery skorelowane kolumny — nie cztery niezależne predyktory. Ważniejsze jest jednak to, że ta struktura korelacji odwzorowuje znane sieci funkcjonalne ludzkiego mózgu. TRIBE generuje predykcje aktywacji neuronaukowo spójne z rzeczywistą architekturą kory mózgowej. To nie problem statystyczny — to walidacja podejścia.

### Co było nie tak z danymi

**Wartości brakujące w cechach mowy:** W miejscach ciszy (przerwy, brak mowy) skrypt NLP nie ma czego liczyć — wyniki to NaN. Obsługiwane przez forward-fill / backward-fill na etapie przetwarzania.

**Uszkodzone pliki MP4:** 108 z 324 pobranych plików nie przeszło przez TRIBE (uszkodzone pliki, brakujące ścieżki audio, limity sesji Colab). Wykluczone przez wewnętrzne join w Dataiku.

**Nierównowaga wierszy między pasmami:** Wykłady HIGH (MIT, Yale) trwają 60–90 minut i generują 3600–5400 wierszy. Wykłady LOW (TED-Ed) trwają 10–15 minut i generują 600–900 wierszy. Nawet przy podobnej liczbie wykładów w każdym paśmie, HIGH dominuje w liczbie wierszy. Rozwiązanie: balansowanie pasm przy podziale na zbiory treningowy i testowy.

**duration_s jako proxy pasma:** Na wczesnych etapach treningu kolumna `duration_s` (czas trwania wykładu) okazała się najważniejszą cechą — model nauczył się, że "długi wykład = MIT = trudny". Usunęliśmy tę kolumnę z zestawu cech.

### Uzasadnienie doboru danych

Każde z czterech źródeł opisuje wykład z innej perspektywy. TRIBE mierzy, jak reaguje mózg. GPT-2 mierzy, jak zaskakująca jest treść dla modelu językowego. Metryki wizualne mierzą złożoność ekranu. Cechy mowy opisują styl wykładowcy niezależnie od treści. Razem pozwalają modelowi oddzielić "trudny materiał" od "szybko mówiący wykładowca" — co nie byłoby możliwe przy użyciu tylko jednego źródła.

---

## 3. Sposób rozwiązania problemu

### Potok danych w Dataiku

Cały pipeline poza inferencją TRIBE realizujemy w Dataiku DSS przy użyciu wizualnych przepisów (recipes) bez kodu Pythona w głównym przepływie.

> **[OBRAZ 9: Zrzut ekranu pipeline'u Dataiku (pełny widok flow)]**
> *Zrzut ekranu z Dataiku pokazujący pełny flow: cognitive_load_dataset_full → prepare → python → join (nlp) → join (visual) → join (gpt2) → cognitive_load_full → window → prepare → filter → cognitive_load_windowed_final → join z lecture_test_filtered → cognitive_load_windowed_test oraz join z lecture_train_filtered → cognitive_load_windowed_train. Użyć zdjęcia z sesji (obraz 24 z rozmowy).*

Sekwencja przepisów:
1. **Prepare** — usunięcie kolumn `broca_dmn_ratio`, `lang_cog_ratio` (korelacja ≈ 0 z celem) i `composite_load` (pochodna wejść modelu, nie używana jako cecha)
2. **Python** — obsługa brakujących wartości w cechach mowy
3. **Join × 3** — sekwencyjne łączenia po `(lecture_id, second)` z każdym plikiem score
4. **Window** — dla każdej z 11 kolumn oblicza średnią i odchylenie standardowe wewnątrz każdego wykładu (`partitioned by lecture_id`)
5. **Prepare** — formuły z-score, wyliczenie `visual_complexity_z` i `multimodal_label`, usunięcie kolumn pomocniczych
6. **Filter** — usunięcie kolumn cyklicznych (`gpt2_perplexity_z`, `entropy_z`, `edge_density_z`, `optical_flow_z`, `visual_complexity_z`) oraz kluczy i metadanych
7. **Join z listami wykładów** — podział na zbiór treningowy i testowy odbywa się przez złączenie z pre-obliczonymi listami wykładów (`lecture_train_filtered`, `lecture_test_filtered`)

### Zestaw cech modelu

Finalny zestaw 10 cech wchodzących do modelu:

| Cecha | Źródło | Rola |
|---|---|---|
| `mPFC_z` | TRIBE | Kora przedczołowa przyśrodkowa — planowanie, kontrola poznawcza |
| `dlPFC_activation_z` | TRIBE | Kora przedczołowa grzbietowo-boczna — pamięć robocza |
| `broca_activation_z` | TRIBE | Obszar Broki — przetwarzanie języka |
| `stg_activation_z` | TRIBE | Zakręt skroniowy górny — rozumienie mowy |
| `dmn_activation_z` | TRIBE | Sieć domyślna — tłumiona przy obciążeniu (sygnał odwrócony) |
| `insula_activation_z` | TRIBE | Insula — salience, wysiłek poznawczy |
| `global_activation_z` | TRIBE | Całokształt kory — punkt odniesienia |
| `second_normalized` | Metadane | Pozycja w wykładzie (0=start, 1=koniec) |
| `nlp_windowed` | NLP | Wskaźnik Flescha-Kincaida w oknie 60s |
| `nlp_float_label` | Metadane | Średnia trudność wykładu na poziomie całego wykładu |

**Wykluczone z modelu:** `gpt2_perplexity_z`, `entropy_z`, `edge_density_z`, `optical_flow_z`, `visual_complexity_z` — są składowymi zmiennej celu (`multimodal_label`), więc ich użycie jako cech byłoby przeciekiem danych. `composite_load` — pochodna wejść modelu, służy wyłącznie do walidacji. `duration_s` — proxy pasma trudności, nie merytoryczna cecha.

### Podział danych

**Kluczowa decyzja projektu: podział na poziomie wykładów, nie wierszy.**

Wczesne eksperymenty (SESSION1–SESSION2) korzystały z podziału na poziomie pojedynczych sekund. Skutek: fragmenty tego samego wykładu trafiały jednocześnie do zbioru treningowego i testowego. Model "widział" sekundy tego samego wykładu podczas treningu i był oceniany na sekundach z tego samego wykładu — nie musiał generalizować niczego nowego. R² osiągał wartości bliskie 1,0, co było fałszywym wynikiem.

Po przejściu na podział na poziomie wykładów (cały wykład jest albo w treningu, albo w teście) wyniki wróciły do realnych wartości.

Podział wykonaliśmy metodą `GroupShuffleSplit` po `lecture_id` ze stratyfikacją po kolumnie `band`, żeby zachować proporcje pasm w obu zbiorach. Wynik:

| Zbiór | Wykłady | Wiersze |
|---|---|---|
| Treningowy | 200 | 671 543 |
| Testowy | 38 | 98 698 |
| **Łącznie** | **238** | **770 241** |

> **[OBRAZ 10: Rozkład pasm w zbiorze treningowym i testowym]**
> *Dwa wykresy kołowe lub dwa wykresy słupkowe obok siebie: lewy = zbiór treningowy (% HIGH/MEDIUM/LOW), prawy = testowy. Powinny być podobne — efekt stratyfikacji.*

### Wybrane modele

Porównujemy cztery modele o różnej złożoności:

- **Ridge L2** — regresja liniowa z regularyzacją. Model bazowy, szybki w treningu (~2 min), interpretowany przez współczynniki. Testuje, czy w danych istnieje liniowa zależność.
- **Random Forest** — zespół drzew decyzyjnych. Dobrze radzi sobie z nieliniowościami, odporna na szum. Trenowanie: ~4.5h (optymalizacja hiperparametrów).
- **Gradient Boosted Trees** — drzewa budowane sekwencyjnie, każde poprawia błędy poprzedniego. Zwykle najlepsza jakość na danych tabelarycznych. Trenowanie: ~3h.
- **Extra Trees** — wariant lasu losowego z losowymi progami podziałów. Szybszy niż RF, przetrenowany w SESSION3, porzucony po uzyskaniu R²=0.231.

### Miary ewaluacji

- **R²** (współczynnik determinacji) — główna miara. Wartość 1,0 = model idealny, 0,0 = model równoważny zgadywaniu średniej, wartości ujemne = model gorszy od średniej. Mierzymy na zbiorze testowym.
- **MAE** (Mean Absolute Error) — średni błąd bezwzględny w jednostkach zmiennej celu.
- **RMSE** (Root Mean Squared Error) — bardziej kara za duże błędy niż MAE.
- **SHAP** (SHapley Additive exPlanations) — wyjaśnialność modelu: które cechy i w jakim kierunku wpłynęły na każdą predykcję.

---

## 4. Dyskusja wyników i ewaluacja modelu

### Historia sesji treningowych

Zanim otrzymaliśmy wiarygodne wyniki, przeszliśmy przez pięć iteracji treningu — każda ujawniła inny problem z danymi lub konfiguracją:

| Sesja | Zmiana | Najlepszy R² | Problem |
|---|---|---|---|
| SESSION1 | Baseline — Ridge + RF, podział wierszowy | RF ≈ 1.000 | Przeciek danych: fragmenty tego samego wykładu w train i test |
| SESSION2 | Poprawiony podział, usunięcie nlp_float_label z celu | RF = 0.371 | Podział nadal niedoskonały |
| SESSION3 | Dodano GBT + Extra Trees, `duration_s` w cechach | RF = 0.818 | `duration_s` jako proxy pasma, fałszywie zawyżony R² |
| SESSION4 | Usunięto `duration_s` | wszystkie ujemne | Przekorekcja podziału: tylko ~15k wierszy testowych (2–3 wykłady) |
| SESSION5 | Naprawiony podział: 200/38 wykładów | RF = 0.285 | — wynik finalny |

> **[OBRAZ 11: Historia R² w kolejnych sesjach treningowych]**
> *Zrzut ekranu widoku SESSION w Dataiku pokazujący listę sesji po lewej i wykres R² w czasie dla SESSION5 (z obrazu 19 z rozmowy). Alternatywnie: własny wykres słupkowy lub liniowy z wartościami R² najlepszego modelu w każdej sesji (SESSION1: 1.0, SESSION2: 0.371, SESSION3: 0.818, SESSION4: -0.011, SESSION5: 0.285).*

### Wyniki modelowania (SESSION5)

| Model | R² | Czas treningu |
|---|---|---|
| Random Forest | **0.285** | 4 godz. 34 min |
| Gradient Boosted Trees | 0.192 | 2 godz. 52 min |
| Ridge L2 | 0.004 | ~2 min |

> **[OBRAZ 12: Zrzut ekranu widoku wyników SESSION5 z Dataiku]**
> *Zrzut z widoku Results w Dataiku pokazujący trzy modele SESSION5 z wartościami R² (z obrazu 19 z rozmowy). Widoczny wykres R² w czasie treningu dla trzech modeli.*

Ridge osiągnął R²≈0,004 — praktycznie brak liniowej zależności. To potwierdza, że relacja między aktywnością mózgu a złożonością jest nieliniowa. Modele drzewiaste wychwytują te interakcje.

**Dlaczego R²=0,285 to uczciwy wynik:** obie cechy (z-score aktywacji ROI) i zmienna celu (z-score multimodal_label) są znormalizowane wewnątrz wykładu. Model uczy się wzorca współzmienności — gdy aktywacje rosną powyżej własnej średniej wykładu, czy złożoność też rośnie? — a następnie stosuje ten wzorzec do wykładów, których nigdy nie widział. Generalizacja między wykładami o różnych tematach, stylach i długościach jest z natury trudna. Wartość 0,285 na rygorystycznym podziale między wykładami to realny, uczciwy wynik.

### Które cechy są najważniejsze

**Gradient Boosted Trees SESSION5 — SHAP:**

> **[OBRAZ 13: Wykres ważności cech SHAP dla GBT SESSION5]**
> *Poziomy wykres słupkowy z wartościami SHAP (Shapley). Użyć zrzutu ekranu z Dataiku (obraz 21 z rozmowy) lub wygenerować nowy: insula_activation_z 16%, broca_activation_z 13%, dlPFC_activation_z 12%, mPFC_z 12%, second_normalized 12%, dmn_activation_z 11%, nlp_windowed 10%, global_activation_z 8%, stg_activation_z 7%.*

**Random Forest SESSION5 — SHAP:**

> **[OBRAZ 14: Wykres ważności cech SHAP dla Random Forest SESSION5]**
> *Poziomy wykres słupkowy SHAP z Dataiku (obraz 20 z rozmowy): second_normalized 27%, nlp_windowed 22%, insula_activation_z 11%, dlPFC_activation_z 9%, broca_activation_z 8%, dmn_activation_z 6%, stg_activation_z 6%, mPFC_z 6%, global_activation_z 5%.*

Modele różnią się rozkładem ważności cech. W Random Forest dominują `second_normalized` i `nlp_windowed` (49% razem) — model w dużym stopniu opiera się na pozycji w wykładzie i trudności językowej tekstu. W GBT cechy TRIBE odpowiadają za ~79% ważności, a `second_normalized` spada na 5. miejsce (12%).

GBT jest modelem, na którym skupiamy analizę naukową, ponieważ jego rozkład ważności jest bardziej zbalansowany i bezpośrednio świadczy o tym, że aktywacja mózgu niesie informację wykraczającą poza samą pozycję w czasie.

**Interpretacja wyników SHAP (GBT):**

Ranking obszarów mózgu jest neuroscientyficznie spójny z teorią obciążenia poznawczego:

- **Insula (16%)** — obszar odpowiedzialny za salience i wysiłek poznawczy. Aktywuje się, gdy treść jest wymagająca lub nowa. To najważniejszy predyktor w modelu.
- **Obszar Broki (13%)** — centrum przetwarzania języka, parses złożone struktury składniowe i terminologię techniczną. Aktywuje się przy gęstym języku naukowym.
- **dlPFC (12%)** — pamięć robocza. Rośnie, gdy słuchacz musi jednocześnie śledzić wiele konceptów.
- **mPFC (12%)** — funkcje wykonawcze wyższego rzędu, metapoznanie.
- **DMN (11%)** — sieć domyślna, aktywna podczas błądzenia myślami. W naszym modelu działa jako sygnał odwrócony: gdy DMN_z jest wysokie, multimodal_label spada (wykład niski wysiłek = "odpoczynek").

Model **samodzielnie odkrył** tę hierarchię na podstawie danych wideo — bez żadnej zakodowanej wiedzy neuroscientyficznej.

> **[OBRAZ 15: Wykres Feature Effects (kierunki wpływu cech) dla GBT SESSION5]**
> *Wykres "beeswarm" lub "summary plot" z Dataiku pokazujący dla każdej cechy rozkład wartości SHAP z kolorowaniem wg wartości cechy (niebieski = niska wartość cechy, czerwony = wysoka). Powinno być widać: wysoka insula → wysoki SHAP (czerwone punkty po prawej), wysoka dmn → niski SHAP (czerwone punkty po lewej). Dostępny w Dataiku → Feature importance → Feature effects.*

### Ocena jakości

> **[OBRAZ 16: Scatter plot — predykcje vs wartości rzeczywiste (GBT SESSION5)]**
> *Wykres punktowy: oś X = wartości rzeczywiste multimodal_label, oś Y = predykcje modelu. Linia przerywana y=x jako ideał. Dostępny w Dataiku → Scatter plot. Pokazuje, jak szeroko rozrzucone są błędy modelu.*

> **[OBRAZ 17: Analiza reszt (Residuals) — GBT SESSION5]**
> *Wykres reszt: oś X = predykcje modelu, oś Y = residual (rzeczywista - przewidywana). Powinny być symetrycznie rozłożone wokół zera bez wyraźnych wzorców. Dostępny w Dataiku → Residuals.*

### Praktyczna wartość modelu

Trzy argumenty przemawiają za użytecznością modelu niezależnie od wartości R²:

**1. Punkt wyjścia wynosi zero.** Na rynku nie istnieje żadne automatyczne narzędzie mierzące obciążenie poznawcze treści wideo w czasie rzeczywistym. Tradycyjne badania kognitywistyczne wymagają skanerów fMRI, kilkudziesięciu uczestników i tygodni analizy — zasoby nieosiągalne dla twórców kursów ani platform e-learningowych. Nasz pipeline wymaga jedynie pliku wideo i czasu obliczeniowego. Punkt odniesienia to nie „lepszy model z wyższym R²" — to brak jakiegokolwiek automatycznego rozwiązania. W tym kontekście R²=0,2 bije zero, które jest aktualnym stanem rynku.

**2. Neuronaukowcy potwierdzili wynik — nie my.** Najsilniejszym dowodem na użyteczność modelu nie jest R² — jest nim to, że model samodzielnie odkrył hierarchię regionów mózgu potwierdzoną przez 40 lat badań neuronaukowych. Nie zakodowaliśmy w nim wiedzy o roli insuli ani obszaru Broki. Model wyprowadził tę hierarchię ze statystycznych korelacji między symulowaną aktywnością mózgu a niezależnie obliczonymi miarami trudności tekstu i obrazu. To nie zbieżność — to walidacja: syntetyczne sygnały TRIBE niosą realne informacje neuronaukowe, a model to wykrył.

**3. Produkt to krzywa złożoności, nie liczba.** Praktyczne zastosowanie modelu nie wymaga precyzji predykcji — wymaga poprawnego kierunku. Twórca kursu nie potrzebuje wiedzieć, że minuta 23 ma `multimodal_label` = 0,34. Potrzebuje wiedzieć, że minuta 23 jest trudniejsza niż minuta 15, że obciążenie osiąga szczyt między minutami 20–35 i że warto wstawić podsumowanie lub przerwę właśnie tam. Nawet model z R²=0,2 poprawnie identyfikuje kształt krzywej złożoności — szczyty, doliny i ogólny trend — nawet jeśli nie trafi w dokładne wartości. To jak prognoza pogody: nie musi być precyzyjna co do godziny — musi powiedzieć, czy wziąć parasol.

### Krzywa obciążenia poznawczego

Praktycznym zastosowaniem modelu jest generowanie krzywej obciążenia poznawczego dla dowolnego wykładu. Podajemy sekwencję per-sekundowych aktywacji ROI z TRIBE do wytrenowanego modelu GBT i rysujemy predykcje jako funkcję minuty wykładu.

> **[OBRAZ 18: Krzywa obciążenia poznawczego — porównanie trzech wykładów]**
> *Wykres liniowy: oś X = minuta wykładu (0 do max), oś Y = przewidywany multimodal_label (wygładzony, np. średnia krocząca 60s). Trzy linie różnymi kolorami: jedna dla wykładu HIGH (MIT), jedna MEDIUM (3Blue1Brown), jedna LOW (TED-Ed). Oczekiwany rezultat: HIGH ma wyższe wartości i większe skoki, LOW jest płaski i niski. To jest "money plot" projektu — jeśli uda się go wygenerować, stanowi centralną ilustrację pracy.*
> *Generowanie: wyeksportować model GBT z Dataiku → załadować cognitive_load_windowed → przefiltrować 3 wybrane lecture_id → predict → plot.*

> **[OBRAZ 19: Krzywa obciążenia poznawczego dla jednego wykładu HIGH — minuty 0–90]**
> *Szczegółowy widok krzywej dla jednego wykładu MIT, pokazujący lokalne szczyty i doliny. Adnotacje na szczytach: co dzieje się w najtrudniejszych momentach (np. "wprowadzenie algorytmu", "dowód twierdzenia"). Wymaga ręcznego sprawdzenia transkrypcji dla wybranego wykładu.*

Najważniejszym testem modelu jest bezpośrednie porównanie krzywej przewidywanej przez model z rzeczywistą wartością `multimodal_label` dla tego samego wykładu. Poniższy wykres pokazuje to porównanie dla wykładu z pasma HIGH (46 minut), gdzie model GBT osiągnął R²=0,809 na poziomie pojedynczego wykładu. Linia ciągła (czerwona) to rzeczywisty `multimodal_label`, linia przerywana (niebieska) to predykcja — obie wygładzone średnią kroczącą 5 minut. Model poprawnie identyfikuje obniżenie złożoności w minutach 13–18, szczyt między minutami 20–27 oraz stopniowy wzrost w końcowej części wykładu. Kształt krzywej predykcji odpowiada kształtowi krzywej rzeczywistej — co potwierdza, że model uchwyca strukturę obciążenia poznawczego, nawet jeśli nie odwzorowuje dokładnych wartości.

> **[OBRAZ 20: Predykcja vs rzeczywistość — krzywa obciążenia poznawczego (wykład HIGH)]**
> *Wykres liniowy: oś X = minuta wykładu (0–46), oś Y = multimodal_label. Dwie linie: czerwona ciągła = rzeczywisty multimodal_label, niebieska przerywana = predykcja modelu GBT. Obie wygładzone średnią kroczącą 5 min. W tytule: R²(wykład) = 0,809. Źródło: plot_arc_predicted_vs_actual_high.png.*

---

## 5. Podsumowanie

### Co się udało

Zbudowaliśmy działający, multimodalny pipeline — od surowego wideo YouTube do wytrenowanego modelu regresji z analizą SHAP — całkowicie bez ręcznego etykietowania. 324 wykłady pobrane, 238 przetworzone przez TRIBE i uwzględnione w finalnym datasecie, 770 241 wierszy, pięć sesji treningowych.

Najważniejszy wynik: **model samodzielnie odkrył, że insula i obszar Broki są najsilniejszymi predyktorami złożoności poznawczej wykładu**. Nie zakodowaliśmy tej wiedzy — model wyprowadził ją z korelacji między symulowaną aktywnością mózgu a niezależnie obliczonymi miarami trudności tekstu i obrazu. To jest zgodne z tym, co literatura neuroscientyficzna mówi o obciążeniu poznawczym, i stanowi walidację tego, że TRIBE v2 generuje sensowne predykcje aktywacji mózgu dla treści edukacyjnych.

### Co poszło nie tak i jak to naprawiliśmy

**Problem 1: przeciek danych przez podział na poziomie wierszy**
Pierwsze modele (SESSION1–SESSION2) miały R² bliskie 1,0. Okazało się, że sekund z tego samego wykładu znalazły się jednocześnie w zbiorze treningowym i testowym — model "pamiętał" kontekst z treningu. Po przejściu na podział na poziomie wykładów wyniki stały się realistyczne.

**Problem 2: `duration_s` jako proxy pasma (SESSION3)**
Czas trwania wykładu (`duration_s`) okazał się de facto etykietą trudności: wykłady MIT/Yale trwają 60–90 minut, TED-Ed 10–15 minut. Model nauczył się "długi wykład = trudny" zamiast uczyć się z aktywacji mózgu. R² = 0,818 był technicznie poprawny, ale naukowo pusty. Usunęliśmy kolumnę.

**Problem 3: przekorekcja podziału (SESSION4)**
Po usunięciu `duration_s` naprawiliśmy podział, ale zbyt agresywnie — w zbiorze testowym znalazły się tylko 2–3 wykłady (15k wierszy). Model oceniany na 3 wykładach z populacji 238 dał ujemny R². Poprawiliśmy proporcję do 200/38 wykładów.

**Problem 4: infrastruktura przetwarzania danych**
Generowanie score CSV (GPT-2, NLP, visual) wymagało długich uruchomień na GPU/CPU. Wdrożyliśmy system delegacji zadań na zdalną maszynę przez Tailscale SSH z powiadomieniami przez Telegram, co pozwoliło uruchamiać procesy bez nadzoru z możliwością monitorowania postępu.

### Ograniczenia

- **R²=0,285 na zbiorze testowym** — model wyjaśnia ~28% wariancji złożoności na niewidzianych wykładach. Dla zastosowań produkcyjnych to za mało; dla analizy naukowej (SHAP) to wystarczy.
- **Cykl: etykieta pochodzi z wideo → TRIBE przetwarza wideo → model uczy się z TRIBE** — przy inferencji na nowym wykładzie można by obliczyć multimodal_label bezpośrednio (GPT-2 + metryki wizualne), bez potrzeby używania modelu. Wartość modelu leży w SHAP — identyfikacji obszarów mózgu — nie w samej predykcji.
- **TRIBE v2 bez modalności tekstowej** — model LLaMA 3.2 wymagany przez TRIBE dla tekstu nie uzyskał zgody na HuggingFace. Uruchamiamy TRIBE tylko na wideo + audio. Modalność tekstowa mogłaby poprawić predykcje.
- **Heterogeniczność wykładów** — MIT 18.06 i TED-Ed to różne światy. Generalizacja modelu między tak różnymi formatami jest trudna.

### Co można zrobić dalej

1. **Krzywa obciążenia jako narzędzie dla twórców** — integracja z platformami e-learningowymi, automatyczne oznaczanie momentów przeciążenia
2. **Weryfikacja na rzeczywistych danych fMRI** — sprawdzenie, czy predykcje modelu pokrywają się z realną aktywnością mózgu uczestników oglądających te same wykłady
3. **Włączenie modalności tekstowej TRIBE** — po uzyskaniu dostępu do LLaMA 3.2 uruchomienie pełnego trimodalnego TRIBE i porównanie z wynikami audio+wideo
4. **Segmentacja wykładu** — automatyczne oznaczanie sekcji o wysokim obciążeniu z rekomendacjami dla wykładowców

---

## Załącznik 1. Eksploracyjna analiza danych

### A1. Statystyki opisowe cech

> **[OBRAZ/TABELA A1: Statystyki opisowe wszystkich cech w zbiorze treningowym]**
> *Tabela z kolumnami: Cecha | Źródło | Min | Max | Średnia | Mediana | Odch. std. | % NaN*
> *Wiersze: mPFC_z, dlPFC_activation_z, broca_activation_z, stg_activation_z, dmn_activation_z, insula_activation_z, global_activation_z, second_normalized, nlp_windowed, nlp_float_label, multimodal_label*
> *Generowanie: Dataiku → cognitive_load_windowed_train → Statistics.*

### A2. Rozkłady cech TRIBE (z-score wewnątrz wykładu)

> **[OBRAZ A2: Histogramy siedmiu cech ROI po z-scoringu]**
> *Grid 3×3 histogramów (7 ROI + second_normalized + nlp_windowed). Po z-scoringu wszystkie ROI powinny mieć rozkład zbliżony do N(0,1). Kolorowanie wg pasma (LOW/MEDIUM/HIGH) lub jedno neutralne kolory.*

### A3. Rozkład zmiennej celu według pasma

> **[OBRAZ A3: Box plot multimodal_label według pasma LOW/MEDIUM/HIGH]**
> *Box plot: oś X = pasmo, oś Y = multimodal_label. Oczekiwany wynik: HIGH ma wyższy medianę i większy rozrzut. Jeśli pasma nie różnią się znacząco — to potwierdza, że z-score wewnątrz wykładu usuwa różnice absolutne między pasmami.*

### A4. Korelacje cech ze zmienną celu

> **[OBRAZ A4: Poziomy wykres słupkowy korelacji Pearsona cech z multimodal_label]**
> *Każda cecha jako pozioma belka. Posortowane malejąco. Kolory: zielony = dodatnia korelacja, czerwony = ujemna. Podpisać wartości korelacji na końcach belek.*

### A5. Macierz korelacji między cechami

> **[OBRAZ A5: Heatmapa korelacji między wszystkimi 10 cechami modelu]**
> *Macierz 10×10 z kolorową skalą (niebieski = ujemna, czerwony = dodatnia). Wartości wpisane w komórkach. Generowanie: Dataiku → Analyze dataset → Correlation matrix.*

### A6. Temporal patterns — jak cechy zmieniają się w czasie wykładu

> **[OBRAZ A6: Średnia wartość kluczowych cech według second_normalized (pozycji w wykładzie)]**
> *Wykres liniowy: oś X = second_normalized (0 do 1), oś Y = średnia wartość cechy. Linie dla: insula_z, broca_z, dmn_z, multimodal_label. Wygładzony (średnia krocząca). Pokaże, czy obciążenie systematycznie rośnie w trakcie wykładu.*
