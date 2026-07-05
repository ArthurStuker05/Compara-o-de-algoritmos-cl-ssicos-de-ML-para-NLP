# Semantis: Classificação de Chamados com NLP e Análise de Eficiência Computacional (Green AI)

O **Semantis** é um projeto focado no desenvolvimento de um pipeline de Processamento de Linguagem Natural (NLP) e Machine Learning para a categorização e roteamento automatizado de chamados de suporte de TI. A partir de um dataset robusto de quase 50 mil chamados reais, o projeto explora o balanço (*trade-off*) entre a máxima acurácia preditiva e a eficiência energética/computacional, alinhando-se às práticas emergentes de **Green AI**.

---

## 📊 O Problema e o Dataset

O objetivo principal é classificar de forma automatizada o grupo temático (`Topic_group`) de um chamado com base na sua descrição textual (`Document`). 

O conjunto de dados utilizado conta com **47.837 chamados válidos**, distribuídos de forma desequilibrada entre 8 categorias de negócios:

*   **Hardware:** 13.617 (28.47%)
*   **HR Support:** 10.915 (22.82%)
*   **Access:** 7.125 (14.89%)
*   **Miscellaneous:** 7.060 (14.76%)
*   **Storage:** 2.777 (5.81%)
*   **Purchase:** 2.464 (5.15%)
*   **Internal Project:** 2.119 (4.43%)
*   **Administrative rights:** 1.760 (3.68%)

---

## 🛠️ Pipeline Técnico e Metodologia

O desenvolvimento do projeto seguiu as etapas clássicas e rigorosas de um pipeline de Ciência de Dados:

1.  **Pré-processamento & Limpeza:** Remoção de dados nulos e divisão estratificada dos dados (80% treino / 20% teste) para garantir a mesma proporção de classes nos dois ambientes.
2.  **Vetorização (NLP):** Utilização do `TfidfVectorizer` extraindo unigramas e bigramas (`ngram_range=(1, 2)`) limitados às 5.000 propriedades mais frequentes.
3.  **Otimização de Hiperparâmetros:** Uso de `GridSearchCV` com validação cruzada (*3 folds*) para encontrar a melhor configuração de parâmetros para cada algoritmo.

---

## 🌿 Desempenho vs. Sustentabilidade (O Trade-off)

No cenário real de produção, a escolha de um modelo de Inteligência Artificial não deve se basear puramente no indicador de acurácia isolado. É preciso avaliar a pegada de carbono, o consumo de CPU e o custo financeiro de infraestrutura em nuvem. 

Este projeto colocou à prova dois algoritmos com abordagens matemáticas distintas: **Linear Support Vector Classifier (LinearSVC)** e **Multinomial Naive Bayes**.

### Comparativo de Resultados

| Métrica / Recurso | LinearSVC (SVM) | Multinomial Naive Bayes |
| :--- | :---: | :---: |
| **Acurácia Geral** | **86.02%** | 78.12% |
| **Melhores Parâmetros** | `{'C': 0.1, 'class_weight': 'balanced'}` | `{'alpha': 2.0, 'fit_prior': False}` |
| **Custo Computacional** | **Alto** (Ajuste de hiperplanos/margens) | **Extremamente Baixo** (Cálculo linear de probabilidades) |
| **Lidando com Desequilíbrio** | Excelente (F1-score de 0.77 na menor classe) | Moderado (F1-score de 0.60 na menor classe) |
| **Foco Arquitetural** | Performance Absoluta | Sustentabilidade e *Green AI* |

### Análise Crítica

*   **O Campeão em Performance (SVM):** Ao utilizar o peso de classe balanceado, o `LinearSVC` obteve um resultado excepcional de **86.02% de acurácia**, mostrando-se muito preciso inclusive nas classes minoritárias (como *Administrative rights*). Contudo, o algoritmo exige um espaço amostral e esforço computacional significativamente maior para processar a matriz de 47k amostras por 5k colunas.
*   **O Campeão em Eficiência (Naive Bayes):** O `MultinomialNB` alcançou **78.12% de acurácia**. Embora tenha sacrificado cerca de 7.9% de precisão geral e sofrido um pouco mais com as classes menores, ele realiza apenas uma passagem rápida pelos dados (frequência de termos). O consumo de energia, tempo de CPU e memória RAM para o treinamento e inferência do Naive Bayes é uma fração minúscula do SVM.

**Conclusão do Estudo:** Se o ecossistema do **Semantis** for implantado em um microsserviço de altíssimo volume com restrição de hardware, o Naive Bayes surge como uma arquitetura ecologicamente correta (*Green AI*) e economicamente escalável. Para cenários onde o erro de roteamento gera um custo operacional crítico, o investimento computacional do SVM é plenamente justificado.

---

## 🚀 Como Executar o Projeto

### Pré-requisitos
Certifique-se de ter o Python 3 instalado. Recomenda-se o uso de um ambiente virtual (`venv`).

```bash
# Clone o repositório
git clone [https://github.com/ArthurStuker05/Compara-o-de-algoritmos-cl-ssicos-de-ML-para-NLP.git](https://github.com/ArthurStuker05/Compara-o-de-algoritmos-cl-ssicos-de-ML-para-NLP.git)

# Acesse a pasta do projeto
cd Compara-o-de-algoritmos-cl-ssicos-de-ML-para-NLP

# Instale as dependências
pip install -r requirements.txt
