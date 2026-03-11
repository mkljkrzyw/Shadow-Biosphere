# Matematyka grafu i GATv2

## 1. Uwaga grafu (Graph Attention) — interpretacja krawędzi

Standardowe sieci neuronowe operują na mnożeniu macierzowym. W systemie zastosowano **Graph Attention Network v2 (GATv2)** w celu uczenia się przez model względnych ważności reakcji chemicznych w danym kontekście.

Dla węzła \(i\) (cząsteczka) i sąsiada \(j\) (reakcja) sieć wyznacza współczynnik uwagi \(e_{ij}\):

$$
e_{ij} = \mathbf{a}^T \,\text{LeakyReLU}\left( \mathbf{W} x_i + \mathbf{W} x_j \right)
$$

**Oznaczenia:**

- \(x_i\), \(x_j\) — 9-wymiarowe wektory cech (masa, entalpia, ITYPE itd.),
- \(\mathbf{W}\) — wyuczalna macierz wag (reprezentacja fizyki w parametrach),
- \(\mathbf{a}\) — wektor atencji.

Wartości \(e_{ij}\) są normalizowane funkcją **Softmax**, dając końcową wagę \(\alpha_{ij}\) (odpowiadającą grubości i intensywności krawędzi na wizualizacji 3D):

$$
\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i)} \exp(e_{ik})}
$$

**Uzasadnienie:** Model nie narzuca z góry ważności gazów; wagi uwagi \(\alpha_{ij}\) są wyznaczane dynamicznie dla każdego układu. W przypadku anomalii (np. sygnatury biologicznej) prowadzącej do intensywnej reakcji metanu, równanie zwiększa wagę odpowiedniej krawędzi, co w interfejsie użytkownika jest wizualizowane jako podświetlenie na czerwono.

---

## 2. Termodynamika i ograniczenia fizyczne (guardrails)

Sieć GNN redukuje graf do skalarnej wielkości — nadmiarowej **energii Gibbsa** \(g^E\). Stężenia (lub przepływy masy) gazów uzyskuje się przez **automatyczne różniczkowanie (Autograd)** w PyTorch.

Stężenie (lub przepływ masy) \(c_i\) dla cząsteczki \(i\) definiuje się jako pochodną cząstkową energii po cechach węzła (gradient), z zastosowaniem **Softplus**:

$$
c_i = \text{Softplus}\left( -\frac{\partial g^E}{\partial x_i} \right)
$$

**Uzasadnienie:** Stężenia nie są estymowane zwykłymi warstwami liniowymi. Wykorzystywany jest graf obliczeniowy PyTorch do analitycznego wyznaczenia gradientu energii Gibbsa. Funkcja Softplus zapewnia matematycznie nieujemność stężeń, zgodnie z wymogami fizyki.

---

## 3. Funkcja straty typu PINN

Funkcja straty w pliku `train.py` ma charakter **hybrydowy**: łączy uczenie maszynowe z równaniami fizyki (Physics-Informed Neural Network, PINN):

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Gibbs}} + \lambda_{\text{phys}} \mathcal{L}_{\text{Mass}} + \mathcal{L}_{\text{Margin}}
$$

**Składowe:**

| Składowa | Wzór | Opis |
|----------|------|------|
| **Abiotic baseline** | \(\mathcal{L}_{\text{Gibbs}} = \frac{1}{N} \sum \lvert g^E_{\text{abio}} \rvert\) | Minimalizacja nadmiarowej energii Gibbsa dla układów abiotycznych (linia bazowa „martwych” planet). |
| **Bilans masy (PINN)** | \(\mathcal{L}_{\text{Mass}} = \left\lvert \sum_{i} (c_i \cdot m_i) \right\rvert\) | Ograniczenie fizyczne (guardrail): naruszenie zachowania masy jest karane w funkcji straty. |
| **Uczenie kontrastowe** | \(\mathcal{L}_{\text{Margin}} = \max(0, \delta - \lvert g^E_{\text{mentor}} \rvert)\) | Dla układów referencyjnych (np. Ziemia, Wenus) wymaga się, aby \(\lvert g^E \rvert\) przekraczało margines \(\delta\) (w implementacji \(\delta = 5{,}0\)). |

**Uzasadnienie:** Adresowany jest problem braku danych pozaziemskich poprzez **Physics-Informed Loss**. Optymalizacja łączy uczenie kontrastowe (kompresja sygnału abiotycznego do zera, wypychanie znanych biosygnatur poza margines) z twardym ograniczeniem prawa zachowania masy.

---

## 4. Niepewność bayesowska (Monte Carlo Dropout)

Niepewność predykcji (np. pulsująca wstęga na wykresie SNR JWST) jest szacowana w ramach **estymacji bayesowskiej** z użyciem **Monte Carlo Dropout**: sieć jest wywoływana \(T\) razy z aktywnym Dropout (prawdopodobieństwo \(p\)).

**Średnia predykcji:**

$$
\mu = \frac{1}{T} \sum_{t=1}^{T} \hat{y}_t
$$

**Wariancja predykcji** (użyta jako margines błędu na wykresie):

$$
\sigma^2_{\text{MC}} = \frac{1}{T} \sum_{t=1}^{T} (\hat{y}_t - \mu)^2
$$

**Uzasadnienie:** Model nie jest traktowany jako deterministyczny. Aproksymacja bayesowska przez Monte Carlo Dropout w fazie wnioskowania pozwala oszacować **niepewność epistemiczną** \(\sigma^2_{\text{MC}}\). Wysoka wariancja przy wykrytej anomalii umożliwia jej odrzucenie jako szumu (np. flare gwiazdowy) zamiast biosygnatury.
