import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import r2_score, root_mean_squared_error, mean_absolute_error
from sklearn.model_selection import KFold, RandomizedSearchCV

def nested_cv(models, param_distributions, X, y, outer_splits=5, inner_splits=3, n_iter=25, path="", seed=42):
    """
    Executa validação cruzada aninhada para múltiplos modelos de regressão,
    salvando métricas por fold e logs detalhados.

    Saídas:
    -------
    - Log individual por modelo com métricas detalhadas + médias e desvios padrão.
    - Log final (report) com médias e desvios padrão.
    - Log com métricas de cada fold de todos os modelos (para gráficos).
    """

    nested_cv_path = "Nested_CV"
    log_dir = "logs"
    directory = f"{nested_cv_path}/{path}/{log_dir}"
    Path(directory).mkdir(parents=True, exist_ok=True)
    final_log_path = Path(directory) / "final_metrics.csv"
    folds_log_path = Path(directory) / "all_folds.csv"

    final_logs = []
    folds_logs = []

    outer_cv = KFold(n_splits=outer_splits, shuffle=True, random_state=seed)

    for model_name, model in models.items():
        print(f"\n===== Training model: {model_name} =====")

        param_dist = param_distributions.get(model_name, {})
        fold_results = []

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X), start=1):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            inner_cv = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_dist,
                n_iter=n_iter,
                scoring="r2",
                refit="r2",
                cv=inner_cv,
                n_jobs=-1,
                random_state=seed
            )
            search.fit(X_train, y_train)

            best_model = search.best_estimator_
            y_pred = best_model.predict(X_test)

            r2 = round(r2_score(y_test, y_pred), 3)
            rmse = round(root_mean_squared_error(y_test, y_pred), 3)
            mae = round(mean_absolute_error(y_test, y_pred), 3)

            fold_results.append({
                "Model": model_name,
                "Fold": fold_idx,
                "R²": r2,
                "RMSE": rmse,
                "MAE": mae,
                "best_params": search.best_params_
            })

            # Log para auxílio na criação de gráficos: apenas métricas por fold
            folds_logs.append({
                "Model": model_name,
                "Fold": fold_idx,
                "R²": r2,
                "RMSE": rmse,
                "MAE": mae
            })

            print(f"[{model_name}] Fold {fold_idx} -> R²={r2:.3f}, RMSE={rmse:.3f}, MAE={mae:.3f}")

        df_model = pd.DataFrame(fold_results)

        # Cálculo das estatísticas
        avg_r2, std_r2 = round(df_model["R²"].mean(), 3), round(df_model["R²"].std(), 3)
        avg_rmse, std_rmse = round(df_model["RMSE"].mean(), 3), round(df_model["RMSE"].std(), 3)
        avg_mae, std_mae = round(df_model["MAE"].mean(), 3), round(df_model["MAE"].std(), 3)

        resumo = {
            "Model": model_name,
            "R²_mean": avg_r2,
            "R²_std": std_r2,
            "RMSE_mean": avg_rmse,
            "RMSE_std": std_rmse,
            "MAE_mean": avg_mae,
            "MAE_std": std_mae
        }
        final_logs.append(resumo)

        df_model.loc[len(df_model)] = {
            "Model": model_name,
            "Fold": "Mean",
            "R²": avg_r2,
            "RMSE": avg_rmse,
            "MAE": avg_mae,
            "best_params": "-"
        }
        df_model.loc[len(df_model)] = {
            "Model": model_name,
            "Fold": "Std",
            "R²": std_r2,
            "RMSE": std_rmse,
            "MAE": std_mae,
            "best_params": "-"
        }

        print(
            f"\n{model_name} Report:\n"
            f"  Average R²: {avg_r2}, std: (±{std_r2})\n"
            f"  Average RMSE: {avg_rmse}, std: (±{std_rmse})\n"
            f"  Average MAE: {avg_mae}, std: (±{std_mae})\n"
        )

        # Salva log individual por modelo
        model_log_path = Path(directory) / f"{model_name}_log.csv"
        df_model.to_csv(model_log_path, index=False)
        print(f"📄 Model log saved: {model_log_path}")

    # Salva log geral
    df_geral = pd.DataFrame(final_logs)
    df_geral.to_csv(final_log_path, index=False)
    print(f"\n✅ Final report saved: {final_log_path}")

    # Salva log por fold de todos os modelos (para gráficos)
    df_folds = pd.DataFrame(folds_logs)
    df_folds.to_csv(folds_log_path, index=False)
    print(f"📊 Folds log saved: {folds_log_path}")

    return df_geral, df_folds
 
 
def plot_nested_cv(df_folds, df_final, path):

    nested_cv_path = "Nested_CV"
    plot_dir = "plots"
    directory = f"{nested_cv_path}/{path}/{plot_dir}"
    Path(directory).mkdir(parents=True, exist_ok=True)

    # 1. Boxplot por métrica
    def plot_boxplots(df, metric, model_order, directory):
        plt.figure(figsize=(10, 6))
        sns.boxplot(x="Model", y=metric, data=df, order=model_order, hue="Model", palette="Set2")
        sns.stripplot(x="Model", y=metric, data=df, order=model_order, color="black", alpha=0.5)
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(f"{directory}/boxplot_{metric}.png", dpi=300)
        plt.close()

    for metric in ["R²", "RMSE", "MAE"]:
        plot_boxplots(df_folds, metric, df_folds['Model'].unique().tolist(), directory)

    # 2. Subplot com todos os boxplot acima
    def plot_boxplot_subplot(df, directory):
        def plot_boxplot_ax(df, metric, model_order, ax):
            sns.boxplot(x="Model", y=metric, data=df, order=model_order, hue="Model",
                        palette="Set2", ax=ax)
            sns.stripplot(x="Model", y=metric, data=df, order=model_order,
                          color="black", alpha=0.5, ax=ax)
            ax.set_xlabel("Model")
            ax.set_ylabel(metric)
            ax.tick_params(axis='x', rotation=30)

        model_order = df['Model'].unique().tolist()  # ordem dos modelos
        
        # Criar figura com 1 linha x 3 colunas
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Plotar cada métrica em um eixo
        for i, metric in enumerate(["R²", "RMSE", "MAE"]):
            plot_boxplot_ax(df, metric, model_order, axes[i])
        
        # Ajustar layout e legenda
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1.1, 1))
        plt.tight_layout()
        plt.savefig(f"{directory}/boxplot.png", dpi=300)
        plt.show()
        plt.close()

    plot_boxplot_subplot(df_folds, directory)

    # 3. Scatterplots entre métricas
    def plot_scatter(df, x_metric, y_metric, directory):
        plt.figure(figsize=(7,6))
        sns.scatterplot(x=x_metric, y=y_metric, hue="Model", data=df)
        plt.axhline(y=df[y_metric].mean(), color="red", linestyle="--", alpha=0.5)
        plt.axvline(x=df[x_metric].mean(), color="blue", linestyle="--", alpha=0.5)
        plt.savefig(f"{directory}/scatter_{x_metric}_vs_{y_metric}.png", dpi=300)
        plt.close()

    plot_scatter(df_folds, "R²", "RMSE", directory)
    plot_scatter(df_folds, "R²", "MAE", directory)
    plot_scatter(df_folds, "RMSE", "MAE", directory)

    # 4. Subplot com os scatterplots acima
    def plot_scatter_subplot(df, directory):
        def plot_scatter_ax(df, x_metric, y_metric, ax):
            sns.scatterplot(x=x_metric, y=y_metric, hue="Model", data=df, ax=ax, s=60)
            ax.axhline(y=df[y_metric].mean(), color="red", linestyle="--", alpha=0.5)
            ax.axvline(x=df[x_metric].mean(), color="blue", linestyle="--", alpha=0.5)
            ax.set_xlabel(x_metric)
            ax.set_ylabel(y_metric)
        
        # Criar subplots 1 linha x 3 colunas
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Plotar cada gráfico no subplot correspondente
        plot_scatter_ax(df, "R²", "RMSE", axes[0])
        plot_scatter_ax(df, "R²", "MAE", axes[1])
        plot_scatter_ax(df, "RMSE", "MAE", axes[2])
        
        # Ajustar legenda para não se sobrepor
        axes[2].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig(f"{directory}/scatter.png", dpi=300)
        plt.show()
        plt.close()

    plot_scatter_subplot(df_folds, directory)

    # 4. Barplot comparando as métricas médias
    def plot_final_metrics(df, directory):
        df_plot = df.set_index("Model")[["R²_mean", "RMSE_mean", "MAE_mean"]]

        # Criar eixo principal
        fig, ax1 = plt.subplots(figsize=(8,5))
        
        # Barras para R²
        ax1.bar(df_plot.index, df_plot["R²_mean"], color="skyblue", width=0.4, label="R²")
        ax1.set_ylabel("R²", color="black")
        ax1.tick_params(axis='y', labelcolor="black")
        
        # Criar eixo secundário para RMSE e MAE
        ax2 = ax1.twinx()
        ax2.bar(df_plot.index, df_plot["RMSE_mean"], color="salmon", width=0.2, label="RMSE", align='edge')
        ax2.bar(df_plot.index, df_plot["MAE_mean"], color="lightgreen", width=0.2, label="MAE", align='edge')
        ax2.set_ylabel("RMSE / MAE", color="black")
        ax2.tick_params(axis='y', labelcolor="black")
        
        # Legenda combinada
        handles1, labels1 = ax1.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right", bbox_to_anchor=(1.25, 1))
        
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(f"{directory}/barplot.png", dpi=300)
        plt.show()
        plt.close()
        
    plot_final_metrics(df_final, directory)

    print(f"\n📊 Plots saved: './{directory}/'")
