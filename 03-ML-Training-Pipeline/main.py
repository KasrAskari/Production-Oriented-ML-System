from ml_training_pipeline.pipeline import run_training_pipeline


def main():
    """
    Run the machine learning training pipeline
    and display evaluation results.
    """

    print("Starting ML Training Pipeline...\n")

    model, scaler, metrics = run_training_pipeline()

    print("Training completed successfully!\n")
    print("Model Evaluation Results")
    print("-" * 35)

    for metric_name, value in metrics.items():
        if metric_name == "confusion_matrix":
            continue

        print(f"{metric_name}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(metrics["confusion_matrix"])

    print("\nML Training Pipeline completed successfully.")


if __name__ == "__main__":
    main()