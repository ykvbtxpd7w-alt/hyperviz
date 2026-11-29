# hyperviz

Аналітичний Python-пакет для моделювання, структурного аналізу та візуалізації гіперграфів.

---

## 1. Швидкий старт (налаштування середовища)

Щоб розгорнути проєкт локально після прийняття запрошення в репозиторій:

```bash
# 1. Клонувати репозиторій
git clone [https://github.com/ykvbtxpd7w-alt/hyperviz.git](https://github.com/ykvbtxpd7w-alt/hyperviz.git)
cd hyperviz

# 2. Створити та активувати віртуальне середовище (Python >= 3.9)
python3 -m venv .venv
source .venv/bin/activate        # для macOS / Linux
# .venv\Scripts\activate         # для Windows (PowerShell / CMD)

# 3. Оновити pip та встановити пакет у режимі розробки разом із dev-інструментами
pip install --upgrade pip
pip install -e ".[dev]"

# 4. Перевірити, що все працює
python -m pytest
```

> **Примітка:** Прапорець `-e` (editable) прив'язує папку `src/hyperviz` напряму до Python. Усі зміни в коді одразу підхоплюються в тестах і ноутбуках без перевстановлення пакета.

---

## 2. Розподіл ролей та архітектура

Проєкт побудований за принципом одностороннього потоку даних: **`Core ➔ Analytics ➔ Visualization`**. Кожен учасник працює у власній директорії, щоб уникнути конфліктів у Git.

| Модуль | Відповідальний | Зона відповідальності | Ключові файли |
| :--- | :--- | :--- | :--- |
| **Core & I/O** | **Остап** | Структура класу `Hypergraph`, розріджена матриця інцидентності (`SciPy`), клікова та дводольна проєкції у звичайний граф, завантаження/збереження даних (CSV, JSON), базові датасети. | `src/hyperviz/core/`<br>`src/hyperviz/io/`<br>`tests/test_core.py`<br>`tests/test_io.py` |
| **Analytics** | **Олександр** | Метрики вершин і гіперребер (степені, розміри, щільність), показники центральності (Degree, Closeness, Eigenvector), компоненти зв'язності ($s$-зв'язність), пошук спільнот. | `src/hyperviz/analytics/`<br>`tests/test_analytics.py` |
| **Visualization** | **Божена** | Алгоритми розміщення вершин (`layouts`), статична візуалізація гіперребер з оболонками (`Matplotlib`), інтерактивні графіки (`Plotly`), демонстраційні Jupyter-ноутбуки. | `src/hyperviz/viz/`<br>`examples/`<br>`tests/test_viz.py` |

---

## 3. Контракти взаємодії між модулями (API)

Щоб усі троє могли писати код паралельно, ми фіксуємо інтерфейси на стиках модулів.

### 3.1. Що має надавати `Core` (для Остапа)

Модулі аналітики та візуалізації очікують, що об'єкт `hg = Hypergraph(...)` у `src/hyperviz/core/hypergraph.py` реалізує такі властивості й методи:

```python
from __future__ import annotations

from collections.abc import Hashable, Iterable
from scipy.sparse import csr_matrix

NodeId = Hashable
EdgeId = Hashable


class Hypergraph:
    def __init__(
        self,
        edges: dict[EdgeId, Iterable[NodeId]] | None = None,
        weights: dict[EdgeId, float] | None = None,
    ) -> None: ...

    @property
    def nodes(self) -> list[NodeId]:
        """Впорядкований список усіх унікальних вершин."""
        ...

    @property
    def edges(self) -> dict[EdgeId, set[NodeId]]:
        """Словник {edge_id: множина_вершин}."""
        ...

    @property
    def weights(self) -> dict[EdgeId, float]:
        """Ваги гіперребер (за замовчуванням 1.0 для кожного ребра)."""
        ...

    def incidence_matrix(self, weighted: bool = False) -> csr_matrix:
        """Розріджена матриця інцидентності розміру (len(nodes), len(edges))."""
        ...

    def neighbors(self, node: NodeId) -> set[NodeId]:
        """Множина вершин, які мають із node хоча б одне спільне гіперребро."""
        ...
```

*(Поки `Hypergraph` у розробці, у `tests/conftest.py` доступний `MockHypergraph` з ідентичним інтерфейсом).*

### 3.2. Що повертає `Analytics` (для Божени)

Усі функції з `hyperviz.analytics` приймають об'єкт `hg` і повертають стандартні структури даних Python, які можна напряму передавати в параметри розміру, кольору чи групування вершин на графіках:

* **Метрики та центральності** (`node_degrees`, `degree_centrality`, `closeness_centrality`, `eigenvector_centrality`) ➔ повертають `dict[NodeId, float]` (наприклад, `{"A": 0.75, "B": 0.5}`).
* **Розміри гіперребер** (`edge_sizes`) ➔ повертає `dict[EdgeId, int]`.
* **Пошук спільнот** (`detect_communities`) ➔ повертає `dict[NodeId, int]` (словник `{вершина: номер_кластера}` для розфарбовування груп).
* **Компоненти зв'язності** (`connected_components`, `s_connected_components`) ➔ повертають `list[set[NodeId]]`.

---

## 4. Правила роботи з Git та перевірка коду

Прямі коміти в гілку `main` заблоковані. Уся робота ведеться через окремі гілки та **Pull Request**:

1. **Онови `main` і створи власну гілку під задачу:**
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/назва-задачі   # наприклад: feat/core-hypergraph або feat/viz-static
   ```

2. **Напиши код і додай базові тести** у відповідний файл (`tests/test_core.py`, `tests/test_analytics.py` або `tests/test_viz.py`).

3. **Перед відправкою на GitHub обов'язково запусти перевірку форматування і тестів:**
   ```bash
   ruff format . && ruff check --fix . && python -m pytest
   ```

4. **Запуш гілку та створи Pull Request на GitHub:**
   ```bash
   git add .
   git commit -m "feat(module): короткий опис змін"
   git push -u origin feat/назва-задачі
   ```

5. На сторінці репозиторію відкрий **Pull Request** у гілку `main`, дочекайся зеленої перевірки від GitHub Actions (`CI`) та підтвердження (Approve) від одного з учасників команди, після чого натисни **Merge pull request**.
