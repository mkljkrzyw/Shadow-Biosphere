# 🌌 HACK-4-SAGE: Cyfrowy Bliźniak Egzoplanetarnych Pętli Sprzężeń Zwrotnych
**Zaawansowany Framework GNN i PINN w Detekcji Cienistych Biosfer (Shadow Biospheres)**

![Status](https://img.shields.io/badge/Status-MVP_Ready-brightgreen)
![Tech](https://img.shields.io/badge/Tech-PyTorch_Geometric_%7C_PINN_%7C_Streamlit-blue)
![Science](https://img.shields.io/badge/Science-Astrochemistry_%7C_Thermodynamics-purple)

## 🚀 O Projekcie (Elevator Pitch)
Tradycyjna astrobiologia szuka w kosmosie "Ziemi 2.0". My szukamy wyłomów w prawach fizyki. 
**HACK-4-SAGE** to zaawansowany symulator i analizator chemii atmosferycznej egzoplanet. Zamiast skupiać się na pojedynczych cząsteczkach (jak metan czy tlen), nasz system reprezentuje całą atmosferę jako **dynamiczny graf reakcji chemicznych**. Wykorzystując architekturę **Graph Attention Networks (GATv2)** oraz twarde zasady zachowania masy (**Physics-Informed Neural Networks - PINN**), nasz system wykrywa "Cieniste Biosfery" – życie oparte na nieznanej biochemii, które manifestuje się jako nieliniowe zaburzenie termodynamiczne.

---

## 🔬 Architektura i Rygor Naukowy

Nasz system to nie czarna skrzynka. To hybryda uczenia maszynowego i twardej astrochemii (bazy KIDA / UMIST).

### 1. 🧬 Mózg Systemu: 9-wymiarowy GATv2
Każdy element atmosfery (zarówno cząsteczki, jak i reakcje) jest węzłem w grafie dwudzielnym. Węzły posiadają 9-kanałowy wektor cech (w tym Masę, Entalpię, Jonizację oraz flagę fotochemii ITYPE 1-3). Warstwa **GATv2** używa dynamicznej uwagi (Attention), aby samodzielnie "uczyć się", które szlaki metaboliczne są kluczowe.

### 2. ⚖️ Guardrails: Physics-Informed Neural Networks (PINN)
Zapobiegamy "halucynacjom" AI. Nasz system optymalizuje Energię Gibbsa ($g^E$) z jednoczesnym wymuszeniem **Mass Balance Constraint**. 
Całkowita funkcja straty modelu to:

$$L_{total} = \underbrace{\|g^E_{abio}\|_{1}}_{\text{Minimalizacja Energii}} + \underbrace{\lambda_{phys} \cdot \left| \sum_{i} (\dot{c}_i \cdot m_i) \right|}_{\text{Mass Balance (PINN)}} + \underbrace{\max(0, \delta - |g^E_{mentor}|)}_{\text{Contrastive Margin Loss}}$$

*Dzięki różniczkowalnej funkcji aktywacji `Softplus`, gwarantujemy, że stężenia gazów nigdy nie spadną poniżej zera (fizyczna poprawność).*

### 3. ☀️ Stellar Forcing & JWST Telemetry
Wbudowaliśmy symulator aktywności gwiazdy. Reakcje fotochemiczne reagują na wskaźnik **Stellar UV Index**. Model za pomocą **Monte Carlo Dropout** estymuje niepewność bayesowską, odróżniając szum gwiezdny (Stellar Flare) od rzeczywistej biosygnatury. Obliczamy również stosunek sygnału do szumu (SNR), mapując go na możliwości Kosmicznego Teleskopu Jamesa Webba (JWST).

---

## 🎛️ Mission Control: Interfejs Użytkownika

Uruchomienie flagi `--ui` przenosi użytkownika do interaktywnego centrum dowodzenia:
* **🕸️ 3D XAI Attention Heatmap:** Graf 3D, który na żywo podświetla na czerwono anomalne reakcje chemiczne (Explainable AI).
* **📊 Live Oscilloscope:** Płynący strumień danych widmowych z wstęgą niepewności (MC Uncertainty).
* **🔍 NASA CoLD Scale:** 7-stopniowa skala *Confidence of Life Detection*, na bieżąco ewaluująca poziom pewności znalezienia życia.
* **🧪 Contrastive Mentor Data:** Wstrzykiwanie referencyjnych scenariuszy biologicznych (Ziemia, Fosfina na Wenus) w celu rozciągnięcia przestrzeni ukrytej modelu.

---

## 💻 Instalacja i Uruchomienie (Docker)

Zbudowaliśmy system z myślą o natychmiastowej replikacji wyników (Reproducibility). Nie musisz instalować lokalnie skomplikowanych zależności C++ dla PyTorch Geometric.

**Wymagania:** Docker & Docker Compose

```bash
# 1. Klonowanie repozytorium
git clone https://github.com/TwojProfil/hack-4-sage.git
cd hack-4-sage

# 2. Uruchomienie całego środowiska jednym poleceniem
docker-compose up --build

# 3. (Opcjonalnie) Uruchomienie z interfejsem użytkownika
# Po zbudowaniu kontenera: docker-compose run --service-ports app python main.py --ui
```

---

## 📖 Dokumentacja Szczegółowa

Rozszerzone opisy znajdują się w folderze `readme's/`:

| Plik | Zawartość |
|------|-----------|
| **math.md** | Formalna matematyka: Graph Attention (GATv2), termodynamika, PINN, Monte Carlo Dropout |
| **gui.md** | Instrukcja operacyjna GUI: Mission Control, XAI Heatmap, CoLD Scale, Live Oscilloscope |
| **3dgraph.md** | Przewodnik po grafie 3D: węzły, krawędzie, „płonące” attention, reakcje UV |

---

## 🎮 Użycie

- **Tryb z interfejsem (rekomendowany):** `python main.py --ui` — uruchamia Mission Control z grafem 3D, oscyloskopem i skalą CoLD.
- **Tryb treningu:** Uruchom `train.py` w celu uczenia modelu na danych abiotycznych i mentorze (Ziemia, Wenus).
- **Źródła danych:** Graf reakcji budowany jest z baz **KIDA** (Kinetic Database for Astrochemistry) i **UMIST**.

---

## 📁 Wymagania

- **Docker** i **Docker Compose** (wystarczą do uruchomienia bez lokalnej instalacji PyTorch Geometric / C++).
- W kontenerze: Python 3.x, PyTorch, PyTorch Geometric, Streamlit, NumPy oraz zależności z `requirements.txt`.

---

## 📜 Licencja i Autorzy

Projekt **HACK-4-SAGE** — Cyfrowy Bliźniak Egzoplanetarnych Pętli Sprzężeń Zwrotnych.  
Szczegóły licencji i autorów w pliku LICENSE (jeśli istnieje w repozytorium).