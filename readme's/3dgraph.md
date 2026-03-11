# XAI: 3D ATTENTION HEATMAP – Przewodnik po Grafie

Ten wykres to **graf dwudzielny (Bipartite Graph)** reprezentujący całą atmosferę jako żywy organizm chemiczny.

---

## 1. Węzły (Kropki): Dwa rodzaje „bytów”

- **Neonowe kropki (Species):** To konkretne atomy i cząsteczki ($H_2O$, $CH_4$, $O_2$, $HCN$). Każda z nich ma w sobie zaszyte 9 cech (masę, entalpię, potencjał jonizacji itp.).
- **Ciemniejsze węzły (Reactions):** To „centrale logistyczne”. Każdy taki węzeł to konkretna reakcja chemiczna z bazy KIDA. To one decydują, jak szybko masa przepływa między cząsteczkami.

---

## 2. Krawędzie (Linie): Fizyczne autostrady

Linie łączące kropki to **przepływ masy**. Jeśli widzisz linię od $H$ i $O$ do węzła reakcji, a potem od reakcji do $H_2O$, oznacza to syntezę wody.

**W stanie martwym (Abiotic):** Linie są cienkie, niebiesko-szare i „spokojne”. Model uznaje, że wszystko płynie zgodnie z prawami termodynamiki.

---

## 3. „Płonące” krawędzie (XAI Attention) – TO JEST KLUCZ!

To jest najważniejszy element Twojego projektu. Wykorzystaliśmy warstwę **GATv2 (Graph Attention Network)**.

Gdy przesuniesz suwak anomalii, model zaczyna „stresować się” w konkretnych miejscach.

| Co widać | Wybrane linie nagle stają się grube i jaskrawoczerwone. |
|----------|--------------------------------------------------------|
| Co to oznacza | To jest **wyjaśnialna AI (Explainable AI)**. Model mówi: *„Patrzę tutaj! Ta konkretna reakcja między Metanem a Tlenem zachowuje się nienaturalnie. To ona łamie bilans masy i energię Gibbsa!”* |
| Wartość naukowa | Pokazujesz sędziom, że system potrafi wskazać „winowajcę” anomalii. Nie szukamy igły w stogu siana – model sam ją podświetla. |

---

## 4. Reakcja na „Stellar UV” (ITYPE 1–3)

Dzięki 9. kanałowi, który właśnie wdraża Cline, graf zyska nowy wymiar:

- Gdy zwiększysz aktywność gwiazdy, zobaczysz, że **specyficzne krawędzie (fotochemiczne)** zaczynają pulsować.
- Model odróżnia te zmiany od biosygnatur:
  - Jeśli czerwony kolor pojawi się na ścieżkach UV → wiemy, że to „tylko” słońce smaży atmosferę.
  - Jeśli pojawi się gdzie indziej → mamy życie (**Shadow Biosphere**).

---

## 5. Dynamika i Perspektywa

- **Obrotowa kamera:** Powolny ruch wokół grafu pozwala dostrzec klastry (skupiska) cząsteczek. Zauważysz, że chemia organiczna tworzy gęste „miasta” połączeń, podczas gdy proste gazy są na obrzeżach.
- **Głębia 3D:** Pozwala na wizualną separację setek reakcji, które na płaskim wykresie byłyby nieczytelną plamą.

---

## Tekst na prezentację

> *„Nasz graf 3D to wgląd w procesy decyzyjne sieci neuronowej. Dzięki mechanizmowi Attention, system na żywo mapuje hierarchię ważności reakcji. Czerwone ścieżki, które państwo widzą, to nie błąd – to zidentyfikowane przez AI ogniska nieliniowej dysproporcji chemicznej, których nie da się wyjaśnić czystą geochemią.”*
