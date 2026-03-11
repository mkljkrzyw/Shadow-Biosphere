# Architektura i Komponenty Systemu — HACK-4-SAGE

---

## Architektura i Komponenty Systemu

System **HACK-4-SAGE** (Cyfrowy Bliźniak atmosfer egzoplanet) składa się z modułów współpracujących w celu wykrywania **anomalii termodynamicznych** — sygnatur potencjalnych *Shadow Biospheres* — poprzez porównanie stanu przewidywanego przez model fizyko‑chemiczny z danymi obserwacyjnymi. Poniżej opisano architekturę techniczną i uzasadnienie naukowe poszczególnych komponentów.

---

### 1. Orchestrator i punkt wejścia

**Rola:** Koordynacja pipeline’u danych, modelu i interfejsu użytkownika.

- **Interfejs webowy (Mission Control):** Aplikacja Streamlit (`dashboard.py`) pełni funkcję głównego punktu wejścia i pulpitu nawigacyjnego. Uruchomienie: `streamlit run scripts/dashboard.py`.
- **Ścieżki CLI:** Poszczególne etapy pipeline’u można uruchamiać niezależnie: ingest danych (`data_ingest.py`), budowa grafu (`build_graph.py`), przygotowanie do treningu i test forward pass (`train_prep.py`), detekcja anomalii (`anomaly_detector.py`), symulacja GenAI (`genai_simulator.py`), test guardrails (`guardrails.py`).
- **Przepływ danych:** NASA TAP → KIDA (VENOT2019) → graf reakcji → konwersja do PyTorch Geometric → model GE-GNN + guardrails → metryki (energia Gibbsa, współczynnik anomalii) → wizualizacja i alerty.

W środowisku produkcyjnym rolę **orchestratora** może pełnić `main.py` (lub skrypt nadrzędny) wywołujący kolejno ingest, budowę grafu, trening i serwis dashboardu.

---

### 2. Moduł Danych i Preprocessingu

**Cel:** Dostarczenie danych egzoplanet i sieci reakcji chemicznych w formacie nadającym się do uczenia grafowych sieci neuronowych.

| Źródło | Opis | Implementacja |
|--------|------|----------------|
| **NASA Exoplanet Archive (TAP)** | Spektroskopia i parametry planet (np. K2-18 b) | `data_ingest.py`: zapytania SQL przez protokół TAP, eksport CSV do `data/nasa/`. |
| **KIDA (VENOT2019)** | Mechanizmy reakcji gazowej fazy (współczynniki Arrheniusa) | Pobieranie/rozpakowanie `VENOT2019.zip` do `data/kida/`; parsowanie plików `reactions_*.dat`. |

**Budowa grafu reakcji (`build_graph.py`):**

- **Graf dwudzielny skierowany:** węzły **ITYPE 1** — gatunki chemiczne (*species*); węzły **ITYPE 2** — reakcje. Krawędzie: *substrat → reakcja → produkt*; wagi krawędzi mogą być powiązane ze współczynnikami szybkości (A, B, C Arrheniusa).
- **Parsowanie KIDA:** z każdej linii wyciągane są substraty (kolumny 0–1), produkty (2–4) oraz parametry kinetyczne; filtrowane są tokeny numeryczne, aby zachować wyłącznie nazwy cząsteczek.
- **Konwersja do PyG (`train_prep.py`):** mapowanie węzłów na indeksy, budowa tensora krawędzi `edge_index` oraz **wektora cech węzłów** \(x \in \mathbb{R}^{N \times C}\). W bieżącej implementacji \(C=1\) (cecha binarna: reakcja vs species); architektura dopuszcza rozszerzenie do **9‑kanałowych wektorów cech** (np. stężenia, temperatura, ciśnienie, typ reakcji) dla pełnego pipeline’u astrochemicznego.

Dane z NASA służą następnie do porównania z wyjściem Cyfrowego Bliźniaka w module detekcji anomalii.

---

### 3. Silnik AI / Mózg Systemu (GE-GNN)

**Plik:** `model.py` — klasa `GE_GNN`.

Model jest **grafową siecią neuronową** przewidującą **molową nadmiarową energię swobodną Gibbsa** \(g^E\) (w jednostkach \(RT\)), stanowiącą skalarnego reprezentanta stanu termodynamicznego atmosfery.

**Architektura:**

1. **Message Passing (SAGEConv):** Dwie warstwy GraphSAGE (SAGEConv) realizują agregację informacji z sąsiedztwa w grafie reakcji. Dla węzła \(i\):
  \[
  \mathbf{h}_i^{(k+1)} = \sigma\left(\mathbf{W}^{(k)} \cdot \text{AGG}\big(\{ \mathbf{h}_j^{(k)} : j \in \mathcal{N}(i) \}\big)\right),
  \]
   gdzie \(\mathcal{N}(i)\) to zbiór sąsiadów, AGG — agregacja (np. mean), \(\sigma\) — aktywacja. Topologia sieci chemicznej (species–reakcja–species) jest w ten sposób w pełni wykorzystywana.
2. **Aktywacja Softplus:** \(\sigma(z) = \ln(1 + e^z)\) — funkcja gładka i różniczkowalna w całym dziedzinie, co jest **konieczne** dla Physics-Informed Loss i guardrails opartych na \(\partial g^E / \partial x\).
3. **Global Mean Pooling:** Agregacja reprezentacji wszystkich węzłów do jednego wektora stanu atmosfery (po batchu).
4. **Warstwa liniowa:** Wyjście: jedna wartość skalarna — **\(g^E\) (RTgE)**.

**Uzasadnienie:** Energia Gibbsa \(G\) i jej nadmiar \(g^E\) są centralne w równowadze fazowej i reakcjach; odchylenie od wartości przewidzianej przez abiotyczny model może wskazywać na nierównowagę termodynamiczną związaną z procesami biologicznymi (Shadow Biosphere). Architektura jest rozszerzalna na warstwy typu **GATv2** (attention na krawędziach) dla lepszego ważenia reakcji kluczowych dla składu atmosfery.

---

### 4. Moduł Treningowy i Fizyka (PINN, Guardrails)

**Pliki:** `guardrails.py`, `train_prep.py`.

**Physics-Informed Neural Network (PINN):** Ograniczenia fizyczne są narzucane poprzez **różniczkowanie wyjścia modelu względem wejść**.

- **Wyjście modelu:** \(g^E = f_\theta(x, \mathcal{G})\) — molowa nadmiarowa energia Gibbsa.
- **Guardrail termodynamiczny:** Włączane jest \(\texttt{requires_grad=True}\) na cechach węzłów \(x\). Obliczana jest pochodna
  \[
  \boldsymbol{\mu} \propto \frac{\partial g^E}{\partial x},
  \]
  interpretowana jako **potencjały chemiczne** (lub ich składowe). W ten sposób model nie może zwracać stanów łamiących zależności termodynamiczne między \(g^E\) a stężeniami.
- **Implementacja:** `torch.autograd.grad` z `create_graph=True`, aby loss treningowy mógł zawierać składnik zależny od gradientów (np. **Mass Balance Loss** lub zgodność z równaniami zachowania masy).

**Składniki treningu (koncepcyjnie):**

- **Loss danych:** dopasowanie \(g^E\) do wartości z symulacji lub danych obserwacyjnych (np. NASA).
- **Loss fizyczny (PINN):** np. spełnienie bilansu masy w węzłach reakcji; ewentualnie ograniczenia na znak lub monotoniczność pochodnych.
- **Contrastive Learning:** wykorzystanie zbiorów „Mentorki” (scenariusze abiotyczne vs. z wstrzykniętą biosferą) do nauki reprezentacji rozdzielających stan martwej natury od anomalii — realizowane w pipeline’ie przez porównanie \(g^E\) baseline vs. perturbowany (patrz GenAI Simulator).

`train_prep.py` zapewnia konwersję grafu KIDA → PyG oraz pojedynczy forward pass w celu walidacji pipeline’u (w tym poprawnego kształtu wyjścia \(g^E\)).

---

### 5. Wykrywanie Anomalii i GenAI Simulator

**Wykrywanie anomalii termodynamicznych:**

- **Baseline abiotyczny:** Dla grafu z domyślnymi (lub obserwacyjnymi) cechami węzłów obliczane jest \(g^E_{\text{base}}\) przez GE-GNN + guardrails.
- **Stan aktualny:** Cechy mogą pochodzić z obserwacji (NASA) lub z **syntetycznego wstrzyknięcia** (GenAI). Obliczane jest \(g^E_{\text{current}}\).
- **Współczynnik anomalii:** np. \(\text{score} = |g^E_{\text{current}} - g^E_{\text{base}}| \times 100\) (w procentach). Przekroczenie progu (np. 50%) sygnalizuje **potencjalną Shadow Biosphere** — nierównowagę chemiczną niewytłumaczalną czysto abiotycznym modelem.

**GenAI Simulator (`genai_simulator.py`):** Generuje syntetyczne profile atmosferyczne przez dodanie zaburzenia (szum typu „egzotyczna biosfera”) do bazowych cech węzłów: \(x_{\text{synth}} = x + |\xi|\), \(\xi \sim \mathcal{N}(0, \sigma^2)\), \(\sigma\) sterowane parametrem `perturbation_scale`. Pozwala to na testowanie czułości detektora i generowanie scenariuszy do contrastive learning.

**Anomaly Detector (`anomaly_detector.py`):** Ładuje dane NASA (`load_nasa_observation`), buduje Cyfrowego Bliźniaka (graf + GE-GNN + guardrails), oblicza baseline abiotyczny i porównuje z obserwacją, zwracając status (równowaga abiotyczna vs. alert anomalii).

---

### 6. Interfejs Użytkownika / Mission Control

**Plik:** `dashboard.py` (Streamlit).

| Element | Opis |
|--------|------|
| **MISSION CONTROL (sidebar)** | Wybór planety (K2-18 b, LHS 1140 b, TRAPPIST-1 e), suwak **GenAI Simulator** do wstrzykiwania anomalii (Shadow Biosphere). |
| **Metryki na górze** | Liczba węzłów chemicznych, liczba połączeń (reakcji), **Energia Gibbsa (baseline)**, **Energia Gibbsa (current)** oraz delta. |
| **Mapa 3D reakcji** | Graf sieci reakcji w 3D (Plotly): węzły species vs. reakcje, krawędzie substrat–reakcja–produkt; układ wiosenny 3D. |
| **Termodynamika (gauge)** | Wskaźnik **współczynnika anomalii (%)** z progiem (np. 50); powyżej progu — alert „WYKRYTO SHADOW BIOSPHERE”, poniżej — „RÓWNOWAGA ABIOTYCZNA”. |
| **Dewiacja sygnału** | Wykres porównawczy sygnału baseline (martwe tło) vs. aktualny (z możliwą anomalią) — symulacja widma / oscyloskopu. |

Motyw wizualny: ciemne tło, akcenty w kolorze cyan (#00ffcc) i czerwieni (#ff0055), czcionka typu monospace — spójne z kontekstem „mission control” i Cyfrowego Bliźniaka.

---

### 7. Podsumowanie: od danych do decyzji

1. **Dane:** NASA TAP (spektroskopia) + KIDA VENOT2019 (reakcje) → graf species–reakcja z cechami węzłów.
2. **Reprezentacja:** Graf → PyG (tensory `x`, `edge_index`) → ewentualnie 9‑kanałowe wektory cech.
3. **Model:** GE-GNN (SAGEConv + Softplus + global mean pool) → skalar \(g^E\).
4. **Fizyka:** Guardrails przez \(\partial g^E / \partial x\) (potencjały chemiczne); PINN i Mass Balance w treningu.
5. **Anomalia:** \(|g^E_{\text{current}} - g^E_{\text{base}}|\) → współczynnik anomalii → decyzja: równowaga abiotyczna vs. potencjalna Shadow Biosphere.
6. **Eksploracja:** Dashboard 3D + gauge + GenAI Simulator dla weryfikacji i prezentacji wyników.

Ta architektura łączy **astrochemię** (KIDA, NASA), **uczenie grafowe** (GNN), **fizykę w pętli** (PINN, energia Gibbsa) oraz **GenAI** (syntetyczne scenariusze) w jeden spójny system wykrywania anomalii termodynamicznych w atmosferach egzoplanet.

---
