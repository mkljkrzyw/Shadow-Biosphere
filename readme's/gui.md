# 🛰️ SHADOW BIOSPHERE DETECTOR: Instrukcja Operacyjna GUI

---

## 1. Panel Boczny: MISSION CONTROL (Wejście)

To tutaj decydujesz, na co patrzymy i jak bardzo „psujemy” fizykę planety.

- **Cel Obserwacji:** Wybierasz konkretną egzoplanetę (np. K2-18b). System ładuje wtedy jej bazowy graf chemiczny z bazy KIDA.

- **Zbiory Referencyjne (Mentor Data):** To jest nasz "bezpiecznik naukowy". Możesz wstrzyknąć gotowe profile gazów (Ziemia, Wenus), które mentorka uznała za kluczowe.

- **Shadow Biosphere Simulator (Suwak):** Nasz silnik GenAI. Przesuwając go, dodajesz nieliniowe zaburzenia do stężeń gazów. To symuluje procesy biologiczne, które "pompują" atmosferę poza stan równowagi.

- **Stellar UV Index (Nowość):** Kontrolujesz aktywność gwiazdy, co wpływa na fotochemię (reakcje ITYPE 1-3).

---

## 2. Centrum Główne: XAI ATTENTION HEATMAP (Graf 3D)

To jest serce Twojego „Cyfrowego Bliźniaka”.

- **Wizualizacja:** Widzisz chmurę 3D połączonych kropek. Kropki to gazy i reakcje.

- **Attention Mechanism (GATv2):** Gdy AI wykryje anomalię, model nie tylko mówi "coś jest nie tak". Warstwa Attention podświetla na wściekły czerwony kolor te krawędzie (reakcje), które najbardziej "bolą" model.

- **Interpretowalność:** Jeśli wstrzykniesz metan i tlen, zobaczysz, że czerwone linie zapalają się wokół węzłów $CH_4$ i $O_2$. To dowód, że AI "wie", dlaczego krzyczy o życiu.

- **Animacja:** W trybie LIVE kamera obraca się wokół grafu, dając efekt kinowej głębi.

---

## 3. Panel Diagnostyczny: TERMODYNAMIKA i SKALA CoLD

Tutaj odbywa się walidacja naukowa w czasie rzeczywistym.

- **Współczynnik Anomalii (Gauge):** Wielki licznik pokazujący odchyłkę Energii Gibbsa od stanu martwego (Abiotic Baseline). Powyżej 50% włącza się czerwony alarm.

- **NASA CoLD Scale:** 7-stopniowy pasek postępu. To nasz "certyfikat jakości". Zaczynasz od L1 (wykrycie sygnału), a dochodzisz do L6-L7, gdy model jest pewny, że anomalia nie jest wynikiem szumu gwiazdy (dzięki PINN).

---

## 4. Dolny Panel: LIVE OSCILLOSCOPE (Widmo Sygnału)

To jest najbardziej dynamiczny element, który "robi robotę" na filmiku.

- **Sygnał Teleskopu vs Baseline:** Widzisz szarą, przerywaną linię (martwa planeta) i kolorową, pulsującą linię (odczyt z teleskopu).

- **Monte Carlo Uncertainty:** Wokół linii sygnału widzisz półprzezroczystą wstęgę. To margines błędu. Jeśli wstęga jest wąska – AI jest pewne. Jeśli szeroka – dane są zbyt zaszumione (np. przez rozbłysk gwiazdy).

- **Efekt Live:** W trybie LIVE wykres płynie z prawej do lewej, a pik anomalii "rośnie" na Twoich oczach, gdy przesuwasz suwak w Sidebarze.
