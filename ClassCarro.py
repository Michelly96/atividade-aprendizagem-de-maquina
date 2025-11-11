# ----------------------------------------------------------------------
# 0. CONFIGURAÇÃO INICIAL E IMPORTAÇÕES
# ----------------------------------------------------------------------
# NOTA: Removido o '!' para execução em terminal.
# Certifique-se de que todas as bibliotecas estão instaladas via PowerShell:
# pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn

import pandas as pd
import numpy as np
import time

# Pré-processamento e Divisão
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder

# Modelos (Os 8 Classificadores)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Técnicas de Balanceamento
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Métricas
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, make_scorer

# Seleção de Atributos (SBS)
from sklearn.feature_selection import SequentialFeatureSelector 

# Configurações globais
RANDOM_SEED = 42
N_FOLDS_OUTER = 5 # K=5 para a validação externa e interna
N_FEATURES_TO_TEST = [21, 16, 11, 6] # N atributos a serem testados

# ----------------------------------------------------------------------
# 1. CARREGAMENTO E PRÉ-PROCESSAMENTO (Como no artigo)
# ----------------------------------------------------------------------

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
COLUMNS = ['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'class']

try:
    df = pd.read_csv(DATA_URL, names=COLUMNS)
except Exception as e:
    print(f"Erro ao carregar os dados da URL. Verifique sua conexão ou se o arquivo está na pasta local. Erro: {e}")
    # Se der erro, assuma que o arquivo 'car.data' está no mesmo diretório
    df = pd.read_csv('car.data', names=COLUMNS)
    
X = df.drop('class', axis=1)
y = df['class']

# One-Hot Encoding (cria os 21 atributos binários)
X_encoded = pd.get_dummies(X, drop_first=False)

# Label Encoding do Target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# >>> CORREÇÃO CRÍTICA AQUI <<<
# Garante que os dados de entrada para o SMOTE sejam numéricos (int), e não booleanos,
# prevenindo o 'TypeError: numpy boolean subtract'
X_final = X_encoded.values.astype(np.int8) 

y_final = y_encoded
FEATURE_NAMES = X_encoded.columns.tolist()

print(f"Dataset pronto: {X_final.shape[0]} instâncias, {X_final.shape[1]} atributos.")

# ----------------------------------------------------------------------
# 2. DEFINIÇÃO DE MODELOS E HIPERPARÂMETROS (Tabela 3)
# ----------------------------------------------------------------------

CLASSIFIERS = {
    'KNN': KNeighborsClassifier(),
    'RL': LogisticRegression(solver='saga', max_iter=2000, random_state=RANDOM_SEED, penalty='l2'),
    'BNB': BernoulliNB(),
    'DT': DecisionTreeClassifier(random_state=RANDOM_SEED),
    'PMC': MLPClassifier(random_state=RANDOM_SEED, max_iter=1000),
    'SVM': SVC(random_state=RANDOM_SEED, probability=True),
    'RF': RandomForestClassifier(random_state=RANDOM_SEED),
    'GB': GradientBoostingClassifier(random_state=RANDOM_SEED)
}

PARAM_GRIDS = {
    'KNN': {'n_neighbors': np.arange(5, 46, 5), 'weights': ['uniform', 'distance'], 'metric': ['manhattan', 'euclidean']},
    'RL': {'penalty': ['l1', 'l2'], 'C': [0.1, 1, 10]}, 
    'BNB': {'alpha': np.arange(0.05, 1.0, 0.1)},
    'DT': {'max_depth': np.arange(5, 46, 5), 'criterion': ['gini', 'entropy']},
    'PMC': {'hidden_layer_sizes': [(s,) for s in np.arange(5, 46, 5)], 'learning_rate_init': [0.001, 0.01, 0.05], 'activation': ['relu', 'tanh']},
    'SVM': {'C': [0.1, 1, 10], 'kernel': ['linear', 'poly', 'rbf']},
    'RF': {'n_estimators': [10, 100], 'max_depth': np.arange(5, 46, 5), 'criterion': ['gini', 'entropy']},
    'GB': {'n_estimators': [10, 100], 'max_depth': [2, 3, 5, 7, 10]}
}

# Definição das Técnicas de Balanceamento (Seção 4.1)
# O método Híbrido é uma combinação de Undersampling (Random) e Oversampling (SMOTE)
# A estratégia de amostragem no Híbrido deve ser ajustada para o número de instâncias de cada classe
# na divisão de treinamento, mas aqui usamos uma simplificação baseada no artigo.
BALANCING_TECHNIQUES = {
    'Sem': None,
    'Subamostragem': RandomUnderSampler(random_state=RANDOM_SEED),
    'Sobreamostragem': SMOTE(random_state=RANDOM_SEED),
    'Híbrido': ImbPipeline([
        ('undersample', RandomUnderSampler(sampling_strategy='not minority', random_state=RANDOM_SEED)), 
        ('oversample', SMOTE(random_state=RANDOM_SEED))
    ])
}

# ----------------------------------------------------------------------
# 3. FUNÇÃO PRINCIPAL: PIPELINE ANINHADO COM SBS
# ----------------------------------------------------------------------

def run_ml_pipeline_full(X, y, classifier_name, classifier, param_grid):
    results_list = []
    
    # 5-fold de Validação Cruzada Estratificada Externa
    kf_outer = StratifiedKFold(n_splits=N_FOLDS_OUTER, shuffle=True, random_state=RANDOM_SEED)
    
    for fold_idx, (train_index, test_index) in enumerate(kf_outer.split(X, y)):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # Loop 1: Técnicas de Balanceamento
        for balance_name, sampler in BALANCING_TECHNIQUES.items():
            
            X_train_bal, y_train_bal = X_train, y_train
            if sampler:
                # 3a. Balanceamento dos dados de treinamento
                if isinstance(sampler, ImbPipeline):
                    X_train_bal, y_train_bal = sampler.fit_resample(X_train, y_train)
                else:
                    X_train_bal, y_train_bal = sampler.fit_resample(X_train, y_train)
            
            
            # 3b. Seleção de Hiperparâmetros (Busca Exaustiva 5-fold Interna)
            # A acurácia é a métrica usada para seleção de hiperparâmetros (Seção 4.4)
            grid_search = GridSearchCV(
                estimator=classifier,
                param_grid=param_grid,
                scoring='accuracy',
                cv=StratifiedKFold(n_splits=N_FOLDS_OUTER, shuffle=True, random_state=RANDOM_SEED),
                n_jobs=-1
            )
            grid_search.fit(X_train_bal, y_train_bal)
            best_params = grid_search.best_params_
            best_estimator = grid_search.best_estimator_

            # -----------------------------------------------------------
            # 3c. Seleção de Atributos (SBS) - Lógica do Artigo
            # -----------------------------------------------------------
            
            # Loop 2: N atributos
            for N in N_FEATURES_TO_TEST:
                
                current_model = None
                X_test_eval = X_test
                
                if N == X_final.shape[1]: # N=21 (Todos)
                    current_model = best_estimator
                    
                else:
                    # Aplica o Sequential Backward Selection (SBS)
                    sbs = SequentialFeatureSelector(
                        best_estimator, # Usa o modelo com os melhores hiperparâmetros
                        n_features_to_select=N,
                        direction='backward', # Backward Selection (SBS)
                        scoring='accuracy', # SBS usa acurácia no artigo
                        cv=N_FOLDS_OUTER, 
                        n_jobs=-1
                    )
                    
                    # Treina o SBS com os dados balanceados
                    sbs.fit(X_train_bal, y_train_bal)
                    
                    # Treina o modelo final SÓ com os atributos selecionados
                    X_train_sbs = sbs.transform(X_train_bal)
                    current_model = best_estimator.fit(X_train_sbs, y_train_bal)
                    
                    # Aplica a transformação de SBS nos dados de teste
                    X_test_eval = sbs.transform(X_test)

                # -----------------------------------------------------------
                # 3d. Teste o modelo (Avaliação do desempenho)
                # -----------------------------------------------------------
                
                y_pred = current_model.predict(X_test_eval)
                y_proba = current_model.predict_proba(X_test_eval)
                
                # Cálculo das Métricas (F1-Score, Acurácia, ROC-AUC)
                acc = accuracy_score(y_test, y_pred)
                # Usamos average='macro' para ser robusto ao desbalanceamento (como no artigo)
                f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0) 
                try:
                    roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr')
                except ValueError:
                    roc_auc = np.nan
                
                # Armazenamento
                results_list.append({
                    'Modelo': classifier_name,
                    'Fold': fold_idx + 1,
                    'Balanceamento': balance_name,
                    'N_Atributos': N,
                    'Acuracia': acc,
                    'F1-Score': f1_macro,
                    'ROC-AUC': roc_auc,
                    'Hiperparametros': best_params
                })
                
                # Acompanhamento do progresso
                print(f"[{classifier_name} - F{fold_idx+1} | {balance_name} | N={N}] F1-Score: {f1_macro:.4f}")

    return pd.DataFrame(results_list)

# ----------------------------------------------------------------------
# 4. EXECUÇÃO DO EXPERIMENTO COMPLETO
# ----------------------------------------------------------------------

all_results_data = []

# Modelos a rodar. ATENÇÃO: A execução total é LENTA.
# Você pode rodar todos (CLASSIFIERS.keys()) ou apenas um subconjunto.
MODELS_TO_RUN = ['KNN', 'SVM', 'RL'] 

start_time = time.time()
for name in MODELS_TO_RUN:
    print(f"\n=======================================================")
    print(f"===== INICIANDO TREINAMENTO COMPLETO: {name} =====")
    print(f"=======================================================")
    
    results_df = run_ml_pipeline_full(
        X_final,
        y_final,
        name,
        CLASSIFIERS[name],
        PARAM_GRIDS[name]
    )
    all_results_data.append(results_df)

end_time = time.time()
print(f"\nTempo total de execução para {len(MODELS_TO_RUN)} modelos: {(end_time - start_time) / 60:.2f} minutos.")

# Tabela de Resultados (Média sobre os 5 Folds)
final_results_df = pd.concat(all_results_data, ignore_index=True)
mean_results = final_results_df.groupby(['Modelo', 'Balanceamento', 'N_Atributos'])[['Acuracia', 'F1-Score', 'ROC-AUC']].mean().reset_index()

print("\n--- Tabela Final de Resultados (Média) ---")
print(mean_results.sort_values(by=['Modelo', 'F1-Score'], ascending=[True, False]))

# Opcional: Salvar os resultados para análise
# mean_results.to_csv('resultados_reproducao_artigo.csv', index=False)
