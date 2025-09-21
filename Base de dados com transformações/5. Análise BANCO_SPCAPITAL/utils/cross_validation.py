import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import shap
import warnings

from pathlib import Path
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.inspection import permutation_importance


def cv(
    models, param_grids, X_train, X_test, y_train, y_test, cv_splits=5, n_iter=20, save_models=False, directory="", seed=42
):
    """
    Executa validação cruzada com RandomizedSearchCV para múltiplos modelos,
    usando 80% para treino e 20% para teste. Retorna métricas, previsões e modelos treinados.

    Saída
    -------
    df_results : DataFrame
        Resultados agregados para cada modelo.
    y_pred : dict
        Previsões no conjunto de teste para cada modelo.
    trained_models : dict
        Conjunto dos melhores modelos treinados após a execução da validação cruzada.
    """
    results = []
    y_pred = {}
    trained_models = {}

    if save_models:
        cv_path = "CV"
        model_path = f"models/cv_models"
        model_dir = f"{cv_path}/{directory}/{model_path}"
        Path(f"{model_dir}").mkdir(parents=True, exist_ok=True)

    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    print(f"Initializing cross-validation ({cv_splits} folds) + RandomizedSearchCV")
    print(f"  Train: {len(X_train)} | Test: {len(X_test)}")

    for model_name, model in models.items():
        print(f"\n===== Training model: {model_name} =====")

        param_dist = param_grids.get(model_name, {})

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grids[model_name],
            n_iter=n_iter,
            cv=kf,
            scoring="r2",
            refit="r2",
            random_state=seed,
            n_jobs=-1
        )

        # Treinar somente com dados de treino
        search.fit(X_train, y_train)

        # Melhor modelo encontrado
        best_model = search.best_estimator_
        trained_models[model_name] = best_model

        if save_models:
            joblib.dump(best_model, f"{model_dir}/{model_name}.joblib")
            print(f"   → Model saved: './{model_dir}/{model_name}.joblib'")

        # Avaliar no conjunto de teste
        y_pred_test = best_model.predict(X_test)
        y_pred[model_name] = y_pred_test

        # Calcular métricas no conjunto de teste
        r2 = r2_score(y_test, y_pred_test)
        rmse = root_mean_squared_error(y_test, y_pred_test)
        mae = mean_absolute_error(y_test, y_pred_test)

        # Log detalhado
        print(f"Model: {model_name}")
        print(f"   → R²: {r2:.3f}")
        print(f"   → RMSE: {rmse:.3f}")
        print(f"   → MAE: {mae:.3f}")
        print(f"   → Best params: {search.best_params_}")

        results.append({
            "Model": model_name,
            "R²": r2,
            "RMSE": rmse,
            "MAE": mae,
            "best_params": search.best_params_
        })

    df_results = pd.DataFrame(results)
    print("\n📊 Final results")
    print(df_results)

    return df_results, y_pred, trained_models
    

def train_final_models(
    models, param_grids, X, y, cv_splits=5, n_iter=20, save_models=False, directory="", seed=42
):
    """
    Executa validação cruzada com RandomizedSearchCV para múltiplos modelos,
    usando toda a base de dados para o treino. Retorna métricas e modelos treinados.

    Saída
    -------
    trained_models : dict
        Conjunto dos melhores modelos treinados após a execução da validação cruzada.
    """
    trained_models = {}

    if save_models:
        cv_path = "CV"
        model_path = f"models/final_models"
        model_dir = f"{cv_path}/{directory}/{model_path}"
        Path(f"{model_dir}").mkdir(parents=True, exist_ok=True)

    kf = KFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    for model_name, model in models.items():
        print(f"\n===== Training model: {model_name} =====")

        param_dist = param_grids.get(model_name, {})

        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grids[model_name],
            n_iter=n_iter,
            cv=kf,
            scoring="r2",
            refit="r2",
            random_state=seed,
            n_jobs=-1
        )

        # Treinar com toda a base
        search.fit(X, y)

        # Melhor modelo encontrado
        best_model = search.best_estimator_
        trained_models[model_name] = best_model

        if save_models:
            joblib.dump(best_model, f"{model_dir}/{model_name}.joblib")
            print(f"   → Model saved: './{model_dir}/{model_name}.joblib'")

        print(f"Model: {model_name}")
        print(f"   → Best params: {search.best_params_}")

    print(f"\n✅ Models saved: './{model_dir}/'")

    return trained_models
    

def plot_cv(trained_models, X_train, X_test, y_train, y_test, y_pred, path="", orig_cols=None):

    cv_path = "CV"
    plot_dir = "plots"
    directory = f"{cv_path}/{path}/{plot_dir}"
    subdirs = ["predictions", "residuals", "importance", "shap"]

    paths = {}
    for subdir in subdirs:
        paths[subdir] = Path(f"{directory}/{subdir}")
        paths[subdir].mkdir(parents=True, exist_ok=True)

    # 1. Scatterplot com distribuição de predições para cada modelo
    def plot_scatter_individual(y_test, y_test_pred, directory):
        for model_name, y_pred in y_test_pred.items():
            plt.figure(figsize=(6,6))
            sns.scatterplot(x=y_test, y=y_pred, alpha=0.6)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                     color="red", linestyle="--")
            plt.xlabel("Real Values")
            plt.ylabel("Predictions")
            plt.savefig(f"{directory}/predictions_{model_name}.png", dpi=300)
            plt.close()

    # 2. Scatterplot com distribuição de predições de todos os modelos
    def plot_scatter_all(y_test, y_test_pred, directory):
        plt.figure(figsize=(7,7))
        for model_name, y_pred in y_test_pred.items():
            sns.scatterplot(x=y_test, y=y_pred, label=model_name, alpha=0.7)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
                 color="red", linestyle="--", label="Ideal")
        plt.xlabel("Real Values")
        plt.ylabel("Predictions")
        plt.legend()
        plt.savefig(f"{directory}/all_predictions.png", dpi=300)
        plt.show()
        plt.close()

    # 3. Gráficos de resíduos (distribuição e comparação com predições) para cada modelo
    def plot_residuals_individual(y_test, y_test_pred, directory):
        for model_name, y_pred in y_test_pred.items():
            residuos = y_test - y_pred
    
            plt.figure(figsize=(12,5))
    
            # Distribuição dos resíduos
            plt.subplot(1,2,1)
            sns.histplot(residuos, kde=True, bins=30, color="purple")
            plt.xlabel("Residuals")
    
            # Resíduos vs Predições
            plt.subplot(1,2,2)
            plt.scatter(y_pred, residuos, alpha=0.6)
            plt.axhline(0, color="red", linestyle="--")
            plt.xlabel("Predictions")
            plt.ylabel("Residuals")
    
            plt.tight_layout()
            plt.savefig(f"{directory}/residuals_{model_name}.png", dpi=300)
            plt.close()

    # 4. Gráfico de Resíduos vs Predições com todos os modelos
    def plot_residuals_predictions_all(y_test, y_test_pred, directory):
        plt.figure(figsize=(10,6))
        for model_name, y_pred in y_test_pred.items():
            residuos = y_test - y_pred
            plt.scatter(y_pred, residuos, alpha=0.8, label=model_name)
        plt.axhline(0, color="red", linestyle="--")
        plt.xlabel("Predictions")
        plt.ylabel("Residuals")
        plt.legend()
        plt.savefig(f"{directory}/all_residuals_predictions.png", dpi=300)
        plt.show()
        plt.close()

    # 5. Subplot com todos os gráficos de Distribuição de Resíduos
    def plot_residuals_distribution(y_test, y_test_pred, directory, colors=None):
        n_models = len(y_test_pred)
        if colors is None:
            colors = sns.color_palette("Set2", n_models)
        
        plt.figure(figsize=(5*n_models, 4))
        
        for i, (model_name, y_pred) in enumerate(y_test_pred.items(), start=1):
            residuos = y_test - y_pred
            plt.subplot(1, n_models, i)
            sns.histplot(residuos, kde=True, bins=30, color=colors[i-1])
            plt.title(model_name)
            plt.xlabel("Residuals")
            plt.ylabel("Frequency")
        
        plt.tight_layout()
        plt.savefig(f"{directory}/all_subplot_residuals_distribution.png", dpi=300)
        plt.close()

    # 6. Subplot com todos os gráficos de Resíduos vs Predições
    def plot_residuals_scatter(y_test, y_test_pred, directory, colors=None):
        n_models = len(y_test_pred)
        if colors is None:
            colors = sns.color_palette("Set2", n_models)
        
        plt.figure(figsize=(5*n_models, 4))
        
        for i, (model_name, y_pred) in enumerate(y_test_pred.items(), start=1):
            residuos = y_test - y_pred
            plt.subplot(1, n_models, i)
            plt.scatter(y_pred, residuos, alpha=0.6, color=colors[i-1])
            plt.axhline(0, color="red", linestyle="--")
            plt.xlabel("Predictions")
            plt.ylabel("Residuals")
            plt.title(model_name)
        
        plt.tight_layout()
        plt.savefig(f"{directory}/all_subplot_residuals_predictions.png", dpi=300)
        plt.close()

    # 7. Subplot que reúne os dois gráficos anteriores em uma única figura, um em cada linha
    def plot_residuals_combined(y_test, y_test_pred, directory, colors=None):
        """
        Cria uma figura combinando:
        Linha 1: Distribuição dos resíduos para todos os modelos
        Linha 2: Resíduos vs Previsões para todos os modelos
        """
        n_models = len(y_test_pred)
        if colors is None:
            colors = sns.color_palette("Set2", n_models)
        
        fig, axes = plt.subplots(2, n_models, figsize=(5*n_models, 8))
        
        for i, (model_name, y_pred) in enumerate(y_test_pred.items()):
            residuos = y_test - y_pred
            
            # Distribuição dos resíduos
            ax_dist = axes[0, i] if n_models > 1 else axes[0]
            sns.histplot(residuos, kde=True, bins=30, color=colors[i], ax=ax_dist)
            ax_dist.set_title(model_name)
            ax_dist.set_xlabel("Residuals")
            ax_dist.set_ylabel("Frequency")
            
            # Resíduos vs Previsões
            ax_scatter = axes[1, i] if n_models > 1 else axes[1]
            ax_scatter.scatter(y_pred, residuos, alpha=0.6, color=colors[i])
            ax_scatter.axhline(0, color="red", linestyle="--")
            ax_scatter.set_xlabel("Predictions")
            ax_scatter.set_ylabel("Residuals")
            ax_scatter.set_title(model_name)
        
        plt.tight_layout()
        plt.savefig(f"{directory}/all_subplot_residuals.png", dpi=300)
        plt.show()
        plt.close()

    # 8. Gráfico de importância de atributos por permutação para os modelos treinados
    def plot_permutation_importance(models, X_test, y_test, top_n=10, directory="", orig_col_names=None):
        for model_name, model in models.items():
            
            r = permutation_importance(
                model, X_test, y_test, n_repeats=20, random_state=42, n_jobs=-1
            )
            
            sorted_idx = r.importances_mean.argsort()[::-1]
            top_idx = sorted_idx[:top_n]
            
            # Usa nomes originais se fornecidos
            if orig_col_names is not None:
                display_names = [orig_col_names[i] for i in top_idx]
            else:
                display_names = X_test.columns[top_idx]
    
            plt.figure(figsize=(11, 3))
            plt.barh(range(len(top_idx)), r.importances_mean[top_idx], align="center")
            plt.yticks(range(len(top_idx)), display_names)
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f"{directory}/importance_plot_{model_name}.png", dpi=300)
            plt.close()
    
            print(f"Top {top_n} most important features - permutation ({model_name})")
            print("-" * 60)
            for feat, imp in zip(display_names, r.importances_mean[top_idx]):
                print(f"  {feat:<30} -> {imp:.4f} ({imp*100:.2f}%)")
            print("-" * 60)

    # 9. Gráficos de SHAP values de predições para cada modelo 
    def plot_shap_summary(models, X_test, orig_col_names, directory):
        # Context manager (with) usado para ignorar warnings gerados por plt.tight_layout().
        #
        # Como o nome dos atributos é grande, esse warning sempre é gerado para cada
        # summary_plot do SHAP criado.
        # Esse warning não afeta a imagem salva e é apenas desativado para esta função.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            
            for model_name, model in models.items():
                explainer = shap.TreeExplainer(model, X_test)
                shap_values = explainer(X_test)
                shap.summary_plot(shap_values, X_test, feature_names=orig_col_names, max_display=10, show=False)
                plt.yticks(fontsize=11)
                plt.savefig(f"{directory}/shap_summary_plot_{model_name}.png", bbox_inches="tight", dpi=300)
                plt.close()
            print(f"\n✅ SHAP summary plots saved.")

    best_models = {m: model for m, model in trained_models.items()}

    plot_scatter_all(y_test, y_pred, paths["predictions"])
    plot_scatter_individual(y_test, y_pred, paths["predictions"])
    plot_residuals_individual(y_test, y_pred, paths["residuals"])
    plot_residuals_predictions_all(y_test, y_pred, paths["residuals"])
    plot_residuals_distribution(y_test, y_pred, paths["residuals"])
    plot_residuals_scatter(y_test, y_pred, paths["residuals"])
    plot_residuals_combined(y_test, y_pred, paths["residuals"])
    plot_permutation_importance(best_models, X_test, y_test, top_n=10, directory=paths["importance"], orig_col_names=orig_cols)
    plot_shap_summary(best_models, X_test, orig_cols, paths["shap"])
    

    print(f"\n📊 Plots saved: './{directory}/'")
