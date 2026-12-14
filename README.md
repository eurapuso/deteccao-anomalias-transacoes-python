🌎 [Read this documentation in English](README.en.md)

# Detecção de Anomalias em Transações Bancárias com Python

Projeto prático desenvolvido no **Bootcamp Bradesco – Agentes de IA do Zero à Prática (DIO)**, focado em construir e comparar um pipeline completo de Machine Learning para detecção de fraudes em transações financeiras com dados altamente desbalanceados.

## 🎯 O Problema
Na base de transações analisada (`creditcard.csv`), apenas **0,17%** das operações são fraudes (`Class = 1`), enquanto **99,83%** são transações normais (`Class = 0`). Por causa desse desbalanceamento extremo, a acurácia tradicional não serve como métrica principal — um modelo que respondesse "não é fraude" para tudo acertaria 99,8% e não protegeria o banco.

Por isso, o foco da avaliação foi direcionado para a **classe de fraude**, acompanhando:
- **Recall:** quantas fraudes reais o modelo conseguiu capturar.
- **Precision:** quantos dos alertas de fraude eram realmente fraudes (evitando bloquear clientes reais).
- **F1-score:** equilíbrio entre Precision e Recall.
- **Curva ROC e Curva Precision-Recall.**

## 🧹 Preparação dos dados (antes do treino): 
Transformação logarítmica no Amount com np.log1p, padronização com StandardScaler e separação treino/teste mantendo a proporção de fraudes com stratify.

## 🔄 O que eu mudei em relação à Expert (professora dra. Isadora Ferrão):
- Treinei e avaliei na prática o Undersampling (RandomUnderSampler) e o Oversampling (SMOTE) isolados apenas no treino;
- Apliquei o ajuste de limiar (0.3) recalculando as probabilidades reais do Pipeline e também do XGBoost;
- Rodei o GridSearchCV incluindo scale_pos_weight=10 e comparei otimização por recall vs. f1.

## 📊 Comparação dos Experimentos (Classe `1` – Fraude)

| Experimento / Modelo | Precision | Recall | F1-score | Observação Principal |
|---|---:|---:|---:|---|
| Regressão Logística (baseline, `max_iter=2500`) | 0.85 | 0.69 | 0.76 | Ponto de referência linear. Aumentar max_iter não foi suficiente. |
| Regressão Logística + Undersampling (`RandomUnderSampler`) | 0.06 | 0.88 | 0.11 | Alto recall, mas precisão inviável (muitos falsos alarmes) |
| Regressão Logística + Oversampling (`SMOTE`) | 0.14 | 0.85 | 0.24 | Melhor que undersampling, mas ainda com muitos falsos positivos |
| Pipeline (`StandardScaler` + Regressão Logística, limiar `0.5`) | 0.86 | 0.61 | 0.72 | Treino instantâneo e sem erro de convergência |
| Pipeline (`StandardScaler` + Regressão Logística, limiar `0.3`) | 0.79 | 0.66 | 0.72 | Baixar o limiar aumentou o recall em 5 p.p. |
| Random Forest (`class_weight="balanced"`) | 0.84 | 0.76 | 0.79 | Grande salto em relação aos modelos lineares |
| **XGBoost (`scale_pos_weight=10`, limiar `0.5`)** | **0.94** | **0.78** | **0.85** | **Melhor equilíbrio geral (maior F1-score)** |
| XGBoost (`scale_pos_weight=10`, limiar `0.3`) | 0.91 | 0.79 | 0.84 | +1 p.p. de recall com -3 p.p. de precisão |
| **XGBoost + GridSearchCV (`scoring="recall"`)** | **0.80** | **0.80** | **0.80** | **Maior captura de fraudes (`max_depth=3, n_estimators=50`)** |
| XGBoost + GridSearchCV (`scoring="f1"`) | 0.93 | 0.77 | 0.84 | Muito próximo do XGBoost campeão (`max_depth=5, n_estimators=100`) |

## 💡 Principais Aprendizados e Visão de Negócio
- **Por que Undersampling e SMOTE falharam na Regressão Logística:** forçar um treino artificial 50/50 somado à limitação de um modelo linear gerou excesso de falsos positivos, o que na prática bloquearia cartões de clientes reais.
- **Modelos de árvore com peso de classe:** `Random Forest` e `XGBoost` lidaram muito melhor com padrões não-lineares sem precisar destruir nem fabricar centenas de milhares de registros.
- **Trade-off de negócio (Limiar e Otimização):** entre o **XGBoost padrão (`F1 = 0.85`, precisão de 94%)** e o **XGBoost otimizado para recall (`Recall = 0.80`)**, a escolha depende da estratégia do banco: priorizar capturar mais fraudes ou reduzir o atrito com clientes reais.
- **Explicabilidade (Feature Importance & SHAP):** as análises mostraram que variáveis como `V14`, `V4`, `V12`, `V10` e `V17` exercem o maior peso nas decisões do modelo.

## 🛠️ Tecnologias Utilizadas
- **Python** (Google Colab)
- **Pandas & NumPy** (manipulação e transformação de dados)
- **Scikit-Learn** (Pipeline, `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, `GridSearchCV` e métricas)
- **Imbalanced-learn** (`RandomUnderSampler`, `SMOTE`)
- **XGBoost** (`XGBClassifier`)
- **Matplotlib & SHAP** (visualização e explicabilidade)
